"""Runs the subduction case with a memory probe at every remesh.

The case lives in `adaptive_subduction`; this module subclasses its simulation to
report, at each remesh, what the collection reclaimed, how many library objects are
alive, what the PETSc object table states, which retired meshes the run still holds and
through which reference, and the fields built on them. `write_memory_map` records the
libraries a core of the run holds, for `gdb` to read, and `write_segments` records the
files the process maps at every remesh, for a later diff to name what grew. The
parameters, the initialisation, and the physics are imported from the case module, so the
probe cannot drift from what it measures.

The two object counts state different worlds, and the difference is the point of taking
both. `object_census` walks the Python heap, so it sees the matrices and vectors
`petsc4py` wraps and not the objects PETSc builds inside its own assembly and
factorisation; `petsc_census` reads the table PETSc states for itself, which counts both
and is what `-log_view` reports at the end of a run. A footprint that grows while the
first stays flat therefore states a retention below the Python level.

The footprint is stated in four measures: the resident set of each rank, the heap its
process holds, the pages the kernel keeps for it by what backs them, and the files those
pages are the memory of. They answer different questions. A resident set that grows while
the bytes in use stay flat states an arena the allocator cannot shrink rather than
anything the application keeps; the footprint either side of the trim states how much of
that arena it can give back at all; the pages state what was never the allocator's to
hold; and the files state which mapping holds it, down to a segment of shared memory
that an unlinked file leaves behind.

The timeline states what the census cannot: one row per time step of the footprint the
ranks hold now, since the high-water mark a frame reports never falls and so states no
growth until a run passes its heaviest mesh. It is written unless `MEMORY_PROBE_STEPS=0`
says otherwise, and the job states the rest: `MEMORY_PROBE_IO=0` leaves out the
checkpoint, the output, and the figure, and `MEMORY_PROBE_TRIM=0` withholds the heap the
probe returns at the end of every step. A growth the `io` run states and the `noio` run
does not is the writing's, one both state is the solving's, and one `notrim` states and
`io` does not is a page the allocator kept.
"""

import ctypes
import gc
import os
import resource
import tempfile
import types
import weakref
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

from mpi4py import MPI
from petsc4py import PETSc

from gadopt import log

# isort: off
import parameters as prms
from adaptive_subduction import AdaptiveSubduction, build_simulation
from diagnostics import resident_memory
# isort: on


# What this run states, which the job that submits it sets
TIMELINE_ENABLED = os.environ.get("MEMORY_PROBE_STEPS", "1") == "1"
WRITES_ENABLED = os.environ.get("MEMORY_PROBE_IO", "1") == "1"
TRIM_ENABLED = os.environ.get("MEMORY_PROBE_TRIM", "1") == "1"
VARIANT = os.environ.get("MEMORY_PROBE_VARIANT", "run")

TIMELINE_COLUMNS = (
    "variant",
    "step",
    "time_Myr",
    "wall_s",
    "rss_lightest",
    "rss_mean",
    "rss_heaviest",
    "peak_heaviest",
    "root_heap_in_use",
    "root_heap_free",
    "root_pages_anonymous",
    "root_pages_tables",
    "root_pages_files",
    "root_vmas",
)
"""What a row states, in the order it writes it: the variant, the step count, the model
time in Myr, and the wall time of the step in seconds; then the resident set of the
lightest rank, the mean over the ranks, and the heaviest, with the high-water mark of
the heaviest; then what the writing rank reads for itself, which is its own figure
rather than the heaviest rank's: the heap in use and free, the pages by what backs
them, and the mappings the kernel holds for it. The figures are in GB but the count."""


class AdaptiveSubductionDebug(AdaptiveSubduction):
    """Reports what each remesh retires, and what survives it."""

    def after_remesh(self) -> None:
        """Probes what the mesh adaptation retired.

        `set_up` rebuilds every solver, and the matrices and factorisations those own
        are the bulk of what a remesh retires, so a footprint that grows by a fixed
        amount per remesh points at objects a reference keeps alive past their last use.
        The probe collects the garbage of every rank, logs the resident memory either
        side of the collection and what it reclaimed, and names the objects that grew
        since the previous remesh. The collection precedes the census, so the growth the
        census reports is what the collector cannot reclaim: the collection is itself
        the cure when a cycle holds the retired objects, and a drop in resident memory
        is the finding.

        The footprint is stated three times, before the collection, after it, and after
        the heap is trimmed, so that a page the allocator keeps reads as freed rather
        than as held. Each is the extremes and the mean over the ranks, since the peak a
        node charges and the cost of the job are different numbers. The heap is read at
        those same three points, as the bytes in use, the bytes free in the arena, and the
        bytes mapped outside it, so that a footprint growing while the bytes in use stay
        flat states an arena that cannot shrink rather than a retention. The pages are
        read there too, by what backs them, since a footprint that creeps while the heap
        stays flat is one of them, and the kernel states which.

        The pages are gathered a second time, over the ranks and after the trim, because
        the resident figure a footprint states is a mean while the pages of one rank are
        not, and a mean cannot be subtracted from anything else: the two are reduced over
        the same ranks, so what a rank holds adds up to what it was charged for.
        The files those pages are the memory of are then read on the root and diffed
        against the previous remesh, which names the mapping that grew rather than
        leaving it to a subtraction, and `write_segments` records the whole of them for a
        later look.

        The retired meshes are then counted on every rank and the census taken on the
        first two, since it costs a walk of every live object and the rank that
        serialises the adaptation is the one that might hold a generation the others
        never built. The PETSc object table is read by every rank alike, since the view is
        collective, while the table itself states process 0 alone, which the root
        reports. The extremes of the count tell a retention of the application's from one
        of a single rank's, and the root reports the two library counts, `log` writing
        there alone. `retention_chain` then names the reference that keeps a retired
        mesh, and `retained_fields` names the fields built on it.
        """
        before = footprint(self.comm)
        heap_before = heap()
        pages_before = pages()
        reclaimed = self.comm.allreduce(gc.collect(), MPI.MAX)
        collected = footprint(self.comm)
        heap_collected = heap()
        pages_collected = pages()
        trimmed = trim_heap()
        after = footprint(self.comm)
        heap_after = heap()
        pages_after = pages()
        samples = (before, collected, after)
        heaps = (heap_before, heap_collected, heap_after)
        page_samples = (pages_before, pages_collected, pages_after)
        # The pages are gathered where the resident set is, so that both are stated at the
        # same ranks: a figure of one rank subtracted from the mean over all of them
        # leaves a residual that names nothing, and every rank joins the reductions
        # either way
        page_spread = [
            _spread(self.comm, figure)
            for figure in (
                pages_after if pages_after is not None else Pages(0.0, 0.0, 0.0)
            )
        ]
        # A reduce takes a number, and the minimum states whether every rank read pages
        pages_stated = self.comm.allreduce(int(pages_after is not None), MPI.MIN)

        retired = getattr(self, "_retired_topologies", ())
        survived = [
            topology for reference in retired if (topology := reference()) is not None
        ]
        # Every rank knows how many of the meshes it retired survived the collection, so
        # the extremes tell a retention of the application's from one rank's alone
        lightest = self.comm.allreduce(len(survived), MPI.MIN)
        heaviest = self.comm.allreduce(len(survived), MPI.MAX)

        # The census walks every live object, so the first two ranks alone take it, while
        # every rank reads the PETSc table, which the root keeps: the view is collective,
        # and a rank that skipped it would leave the others waiting in it
        census = object_census() if self.comm.rank <= 1 else None
        objects = petsc_census(self.comm)

        # `log` writes on the root alone, so the second rank reports through it
        report = None
        if census is not None:
            growth = []
            if hasattr(self, "_remesh_census"):
                growth = sorted(
                    (
                        (count - self._remesh_census[name], name)
                        for name, count in census.items()
                        if count > self._remesh_census[name]
                    ),
                    reverse=True,
                )
            self._remesh_census = census
            grown_objects = []
            if objects is not None:
                if hasattr(self, "_petsc_census"):
                    grown_objects = sorted(
                        (
                            (count - self._petsc_census[name], name)
                            for name, count in objects.items()
                            if count > self._petsc_census[name]
                        ),
                        reverse=True,
                    )
                self._petsc_census = objects
            report = (
                sum(census.values()),
                [(name, delta) for delta, name in growth],
                None if objects is None else sum(objects.values()),
                [(name, delta) for delta, name in grown_objects],
            )
        reports = self.comm.gather(report, root=0)

        if self.comm.rank != 0:
            return

        log(
            f"Remesh footprint: resident {_states(samples, 2)} GB/rank at the heaviest, "
            f"{_states(samples, 1)} at the mean, {_states(samples, 0)} at the lightest"
        )
        log(
            f"  before the collection, after it, and after the trim "
            f"({'trim ran' if trimmed else 'trim unavailable'}), "
            f"up to {reclaimed} objects reclaimed"
        )
        if all(sample is not None for sample in heaps):
            figures = tuple(
                (sample.in_use, sample.free, sample.mapped) for sample in heaps
            )
            log(
                f"  heap ({heaps[0].reader}), at those three samples: in use "
                f"{_states(figures, 0)} GB, free {_states(figures, 1)} GB, "
                f"mapped {_states(figures, 2)} GB"
            )
        if all(sample is not None for sample in page_samples):
            log(
                f"  pages, at those three samples: anonymous "
                f"{_states(page_samples, 0)} GB, page tables "
                f"{_states(page_samples, 1, 3)} GB, held in files "
                f"{_states(page_samples, 2)} GB"
            )
        if pages_stated:
            log(f"  pages after the trim: anonymous {_ranks(page_spread[0])}")
            log(
                f"    page tables {_ranks(page_spread[1], 3)}, held in files "
                f"{_ranks(page_spread[2])}"
            )

        # The files the resident set is the memory of: a mapping the process added and
        # never released grows without the allocator, the census, or the collector
        # stating a byte, so the diff against the previous remesh names it instead
        memory = mapped_memory()
        grown = []
        if hasattr(self, "_mapped_memory"):
            grown = sorted(
                (
                    (held - self._mapped_memory.get(name, (0, 0.0))[1], name)
                    for name, (_, held) in memory.items()
                    if held > self._mapped_memory.get(name, (0, 0.0))[1]
                ),
                reverse=True,
            )[:_GROWN_SHOWN]
        self._mapped_memory = memory
        write_segments(str(self.step), memory)

        total = sum(memory_held for _, memory_held in memory.values())
        # A segment of shared memory lives under one of these paths, and the kernel counts
        # its pages as anonymous, which is why a process that maps one holds more files
        # than the share `pages` states in files accounts for
        shared = sum(
            memory_held
            for name, (_, memory_held) in memory.items()
            if name.startswith(("/dev/shm/", "/jobfs/", "/tmp/"))
        )
        log(
            f"  files: {total:.2f} GB/rank in {sum(count for count, _ in memory.values())} "
            f"mappings of {len(memory)} files, {shared:.2f} GB of them under /dev/shm, "
            f"jobfs, or tmp"
        )
        if grown:
            log(
                "    grew since the previous remesh: "
                + ", ".join(f"{name} +{delta * 1e3:.1f} MB" for delta, name in grown)
            )
        if retired:
            log(
                f"Retained meshes: {lightest} on the lightest rank to {heaviest} "
                f"on the heaviest, of {len(retired)} retired"
            )
        if survived:
            log("  " + " <- ".join(retention_chain(survived[0])))
            for line in retained_by(survived[0]):
                log(line)
            for line in retained_fields(survived):
                log(line)

        for rank, rank_report in enumerate(reports):
            if rank_report is None:
                continue
            count, grown, objects, grown_objects = rank_report
            log(f"Rank {rank}: {count} library objects alive{_growth(grown)}")
            if objects is not None:
                log(
                    f"Rank {rank}: {objects} PETSc objects alive"
                    f"{_growth(grown_objects)}"
                )

    def before_remesh(self) -> None:
        """Records the mesh the adaptation retires, to see whether it is ever freed.

        A weak reference to the topology of the outgoing mesh answers, in
        `after_remesh`, whether the generation `set_up` built on it survived the remesh,
        and `retention_chain` then names the reference that keeps it.
        """
        log(f"resident before remesh {resident_memory() / 1e6:.2f} GB/rank")
        if not hasattr(self, "_retired_topologies"):
            self._retired_topologies = []

        self._retired_topologies.append(weakref.ref(self.mesh.topology))

    def plot_diagnostics(self) -> None:
        """Draws the trench figure, unless this run states the `noio` variant."""
        if WRITES_ENABLED:
            super().plot_diagnostics()

    def record_measure(self) -> None:
        """Adds the step to the timeline, then returns the freed pages to the system.

        A row states the footprint the ranks hold now, which the frame cannot: the mark
        it reports never falls, so it states what a rank once held. The row is written
        before the trim, so each row states what its step left rather than what the trim
        that followed it returned, which is what the previous rows were read as.
        """
        if TIMELINE_ENABLED:
            self._write_row()

        super().record_measure()

        if TRIM_ENABLED:
            trim_heap()

    def _write_row(self) -> None:
        """Appends one row, the reductions of which every rank joins.

        The root alone writes it, so a job of a hundred ranks appends one line per step
        rather than a hundred of them.
        """
        now = perf_counter()
        wall = now - getattr(self, "_timeline_clock", now)
        self._timeline_clock = now
        resident = resident_memory()
        lightest, mean, heaviest = _spread(
            self.comm, 0.0 if resident is None else resident / 1e6
        )
        if resident is None:  # A platform that states no current footprint
            lightest = mean = heaviest = None
        peak = (
            self.comm.allreduce(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, MPI.MAX
            )
            / 1e6
        )
        held = heap()
        backed = pages()
        row = (
            VARIANT,
            str(self.step),
            f"{float(self.time) / prms.myr_to_seconds:.5f}",
            f"{wall:.3f}",
            _figure(lightest),
            _figure(mean),
            _figure(heaviest),
            f"{peak:.4f}",
            _figure(None if held is None else held.in_use),
            _figure(None if held is None else held.free),
            _figure(None if backed is None else backed.anonymous),
            _figure(None if backed is None else backed.page_tables),
            _figure(None if backed is None else backed.files),
            _figure(vma_count(), places=0),
        )
        if self.comm.rank == 0:
            write_row(row)

    def write_checkpoint(self, initial: bool = False) -> None:
        """Writes a checkpoint, unless this run states the `noio` variant."""
        if WRITES_ENABLED:
            super().write_checkpoint(initial)

    def write_output(self, initial: bool = False) -> None:
        """Writes the output, unless this run states the `noio` variant."""
        if WRITES_ENABLED:
            super().write_output(initial)


_GROWN_SHOWN = 4
"""What a report line names before it counts the rest, whether classes or files."""

# Classes whose retention outlives a remesh: a Function belongs to the mesh it was built
# on, so keeping one past a remesh keeps that mesh, and the matrices a solver factored,
# alive with it
WATCHED = frozenset(
    {
        "Function",
        "MeshGeometry",
        "MeshTopology",
        "WithGeometry",
        "Mat",
        "Vec",
        "KSP",
        "SNES",
        "PC",
    }
)


def _attribute_owners() -> dict[int, object]:
    """Maps the attribute mapping of every live instance to the instance that owns it.

    A walk that meets a mapping has met the `__dict__` of an instance, which the mapping
    alone does not name, so the walk would stop one reference short of the attribute
    holding the object it set out to explain. Recording the owner of every mapping once
    lets each step of the walk name the instance rather than the mapping.

    Returns:
      The identifier of each attribute mapping, and the instance whose attributes it
      holds
    """
    owners = {}
    for obj in gc.get_objects():
        try:
            owners[id(vars(obj))] = obj
        except TypeError:
            continue

    return owners


def _describe_key(key: object) -> str:
    """Names a mapping key that is the identifier of a live object.

    A registry keyed by `id` holds its entries under integers, which name nothing on
    their own, so the key is resolved back to the object that carries that identifier.
    An identifier no live object carries belongs to one that was collected, which is
    itself the finding: the registry outlives what it was keyed by.

    Args:
      key:
        The key a mapping holds an object under

    Returns:
      The key, naming the object whose identifier it is when it is one
    """
    if not isinstance(key, int):
        return repr(key)

    for candidate in gc.get_objects():
        if id(candidate) == key:
            return f"id({type(candidate).__name__})"

    return f"{key} (no live object carries this identifier)"


def _element_name(element: object) -> str:
    """Names a finite element compactly, for a log line.

    Args:
      element:
        The element of a function space

    Returns:
      The family and degree of the element, e.g. `Lagrange1`, or its type when it names
      neither
    """
    try:
        return f"{element.family()}{element.degree()}"
    except AttributeError:
        return type(element).__name__


def _growth(grown: list[tuple[str, int]]) -> str:
    """States the classes that grew since the previous remesh, for the report line.

    Both censuses state every class they saw grow, and the line names the largest
    `_GROWN_SHOWN` of them before counting the rest, so that a report stays one line
    wide without hiding a growth it did not name.

    Args:
      grown:
        The classes, each with the objects it gained, largest gain first

    Returns:
      The clause the report line appends, which is empty where nothing grew
    """
    if not grown:
        return ""

    shown = ", ".join(f"{name} {delta:+d}" for name, delta in grown[:_GROWN_SHOWN])
    counted = len(grown) - _GROWN_SHOWN
    if counted > 0:
        shown = f"{shown} and {counted} more"

    return f" (grew {shown})"


def _live_objects(text: str) -> Counter[str]:
    """Reads the object table of a PETSc log view as the objects alive, by class.

    The table states a row per class, its name then the creations and the destructions,
    between the header and the rule that closes it. The classes whose names hold spaces,
    `Star Forest Graph` and `IS L to G Mapping` among them, are what the row is joined
    back into. A run of one stage states one table, which is the run this probe reads.

    Args:
      text:
        The log view, as PETSc wrote it

    Returns:
      The live objects of each class the table names
    """
    live: Counter[str] = Counter()
    rows = False
    for line in text.splitlines():
        if "Object Type" in line:
            rows = True
            continue
        if not rows:
            continue
        if live and (line.startswith("=") or not line.strip()):
            break
        fields = line.split()
        if len(fields) < 3 or not all(field.isdigit() for field in fields[-2:]):
            continue
        created, destroyed = (int(field) for field in fields[-2:])
        live[" ".join(fields[:-2])] += created - destroyed

    return live


def _owned_objects(nodes: list[object], depth: int = 3) -> set[int]:
    """Identifies the objects the given ones hold, which the walk must not enter.

    A retired mesh refers to its own coordinates, their function space, and the
    functions built on it, so a walk that steps onto one of them wanders inside the
    object it set out to explain rather than towards the owner that keeps it alive.
    Their identifiers are collected here, and the walk skips them.
    """
    owned: set[int] = set()
    frontier = list(nodes)
    for _ in range(depth):
        following = []
        for node in frontier:
            if isinstance(node, dict):
                children = list(node.values())
            elif isinstance(node, (list, tuple)):
                children = list(node)
            elif hasattr(node, "__dict__"):
                children = list(vars(node).values())
                # The mapping holding the attributes is the node's own, not an owner
                owned.add(id(vars(node)))
            else:
                continue
            for child in children:
                if id(child) not in owned and not isinstance(child, (str, int, float)):
                    owned.add(id(child))
                    following.append(child)
        frontier = following

    return owned


def _reference_path(
    owner: object, target: object, *, describe_keys: bool = False
) -> str:
    """Names the way `owner` reaches `target`, as a type and an attribute path.

    Args:
      owner:
        The object that holds `target`
      target:
        The object held
      describe_keys:
        Whether a key of a mapping is resolved as the identifier of an object, which the
        registry of attribute owners needs and a mapping of names does not

    Returns:
      The type of `owner`, then the attribute, key, or index it holds `target` by
    """
    path = ""
    if isinstance(owner, dict):
        for key, value in owner.items():
            if value is target:
                path = f"[{_describe_key(key) if describe_keys else key!r}]"
                break
    elif isinstance(owner, (list, tuple)):
        for index, value in enumerate(owner):
            if value is target:
                path = f"[{index}]"
                break
    elif hasattr(owner, "__dict__"):
        for name, value in vars(owner).items():
            if value is target:
                path = f".{name}"
                break

    return f"{type(owner).__name__}{path}"


def _retention_walk(target: object, depth: int = 8) -> tuple[list[str], list[object]]:
    """Names the references that keep an object alive, and the objects they name.

    The walk follows `gc.get_referrers` one referrer per step, naming the attribute,
    key, or index each step holds the previous one by. An attribute beats a mapping,
    which beats a sequence, so the walk follows an owner rather than the list a cache
    happens to keep its entries in. A mapping that holds the attributes of an instance
    is named after that instance, so the chain reaches the attribute holding the object
    rather than stopping at the mapping. Frames, weak references, and the containers
    the walk itself allocates are skipped, and the walk stops after `depth` steps.

    Args:
      target:
        The object whose retention to explain
      depth:
        The number of references to follow

    Returns:
      The type of the target, followed by how each step holds the one before it
    """
    # The walk holds every object it names, so that the identifiers it records stay
    # valid for its duration
    held = [target]
    nodes = [target]
    chain = [type(target).__name__]
    written = {id(target), id(held), id(nodes), id(chain)}
    # A referrer that is the attribute mapping of an instance is that instance's own
    # reference, so the walk resolves it to the instance and names its attribute
    attribute_owners = _attribute_owners()
    # The mapping of attribute owners holds every instance alive for the walk, so it is a
    # referrer of everything the walk meets and must not be mistaken for the holder
    written.add(id(attribute_owners))
    node = target
    for _ in range(depth):
        referrers = gc.get_referrers(node)
        written.add(id(referrers))
        held.append(referrers)
        interior = _owned_objects(nodes)
        candidates = [
            referrer
            for referrer in referrers
            if id(referrer) not in written
            and id(referrer) not in interior
            and not isinstance(referrer, (types.FrameType, weakref.ReferenceType))
        ]
        written.add(id(candidates))
        if not candidates:
            break

        ranking = []
        for referrer in candidates:
            owner = None
            if isinstance(referrer, dict):
                owner = attribute_owners.get(id(referrer))
            ranking.append((referrer, referrer if owner is None else owner))
        referrer, holder = min(
            ranking,
            key=lambda entry: (
                2
                if isinstance(entry[0], (list, tuple))
                else (1 if isinstance(entry[0], dict) else 0)
            ),
        )
        chain.append(_reference_path(holder, node))
        written.update({id(referrer), id(holder)})
        held.extend((referrer, holder))
        nodes.append(holder)
        node = holder
        # A module is where the walk arrives: the namespace holding it belongs to the
        # interpreter, and the global it named is the answer
        if isinstance(holder, types.ModuleType):
            break

    return chain, nodes


def _states(samples: Sequence[Sequence[float]], index: int, places: int = 2) -> str:
    """States one figure of each of a chain of samples, as the arrow joins them.

    Args:
      samples:
        The samples, each stating its figures in the order the message names them
      index:
        Which figure to state
      places:
        The decimals to state, since the page tables of a process are megabytes and
        would read as the same figure at two of them

    Returns:
      Those figures, joined as a chain
    """
    return " -> ".join(f"{sample[index]:.{places}f}" for sample in samples)


def _spread(comm: MPI.Comm, local: float) -> tuple[float, float, float]:
    """Gathers a figure of every rank into the extremes it ranges over.

    Args:
      comm:
        The communicator the ranks report over
      local:
        The figure of this rank

    Returns:
      The lightest rank's figure, the mean over the ranks, and the heaviest
    """
    return (
        comm.allreduce(local, MPI.MIN),
        comm.allreduce(local, MPI.SUM) / comm.size,
        comm.allreduce(local, MPI.MAX),
    )


def _ranks(spread: tuple[float, float, float], places: int = 2) -> str:
    """States a figure of the ranks, as the resident set of the footprint is stated.

    Args:
      spread:
        The figure at the lightest rank, the mean over the ranks, and at the heaviest
      places:
        The decimals to state

    Returns:
      The figure at the heaviest, at the mean, and at the lightest
    """
    lightest, mean, heaviest = spread

    return (
        f"{heaviest:.{places}f} GB/rank at the heaviest, {mean:.{places}f} at the mean, "
        f"{lightest:.{places}f} at the lightest"
    )


def footprint(comm: MPI.Comm) -> tuple[float, float, float]:
    """States the resident memory of the ranks, in GB, at their lightest, mean, heaviest.

    The ranks hold different shares of the mesh, so the lightest and the heaviest state
    how far the adaptation distributes the load while the mean states what the job costs.
    A footprint that grows on every rank is a retention of the application's, while one
    that grows on the rank serialising the adaptation is that rank's alone.

    Args:
      comm:
        The communicator the ranks report over

    Returns:
      The lightest rank's resident memory, the mean over the ranks, and the heaviest
    """
    lightest, mean, heaviest = _spread(comm, resident_memory())

    return lightest / 1e6, mean / 1e6, heaviest / 1e6


def object_census() -> Counter[str]:
    """Counts the live objects whose retention outlives a remesh.

    Counting them after each remesh names what accumulates across the adaptivity cycle.
    """
    census: Counter[str] = Counter()
    for obj in gc.get_objects():
        cls = type(obj)
        if not isinstance(obj, type) and cls.__name__ in WATCHED:
            census[cls.__name__] += 1

    return census


def petsc_census(comm: MPI.Comm) -> Counter[str] | None:
    """Counts the PETSc objects alive, by class, as the object table of the log states.

    PETSc creates the matrices, vectors, index sets, and neighbourhood graphs of an
    assembly or a factorisation itself, without a Python wrapper, so `object_census`
    never sees them. The table states what each class created and destroyed since logging
    began, so the difference is what is alive now. The viewer the probe reads through is
    destroyed here, so its own row cancels.

    The view is collective, so every rank calls it and a rank that skipped it would leave
    the others waiting in it. The table itself states process 0 alone, so the other ranks
    state theirs to the null device.

    Args:
      comm:
        The communicator the ranks report over

    Returns:
      The live objects of each class on process 0, or `None` where PETSc logging is not
      active or the rank states no table
    """
    if not PETSc.Log().isActive():
        return None

    shown = comm.rank == 0
    if shown:
        handle, path = tempfile.mkstemp(suffix=".txt", prefix="petsc_log_")
        os.close(handle)
    else:
        path = os.devnull
    try:
        viewer = PETSc.Viewer().createASCII(path)
        PETSc.Log().view(viewer)
        viewer.destroy()
        text = Path(path).read_text() if shown else None
    finally:
        if shown:
            Path(path).unlink(missing_ok=True)

    return None if text is None else _live_objects(text)


def _libc() -> ctypes.CDLL | None:
    """Opens the C library of this process, which glibc names `libc.so.6`.

    Returns:
      The library, or `None` where this process runs on one that names it otherwise
    """
    try:
        return ctypes.CDLL("libc.so.6")
    except OSError:
        return None


# The layout of `struct mallinfo2`, which glibc states in bytes, and of the deprecated
# `struct mallinfo`, whose fields are ints and which glibc states alone before 2.33
_HEAP_FIELDS = (
    "arena",
    "ordblks",
    "smblks",
    "hblks",
    "hblkhd",
    "usmblks",
    "fsmblks",
    "uordblks",
    "fordblks",
    "keepcost",
)


class _MallInfo2(ctypes.Structure):
    """`struct mallinfo2`, whose fields are the bytes glibc accounts."""

    _fields_ = [(name, ctypes.c_size_t) for name in _HEAP_FIELDS]


class _MallInfo(ctypes.Structure):
    """`struct mallinfo`, whose int fields overflow past two gigabytes."""

    _fields_ = [(name, ctypes.c_int) for name in _HEAP_FIELDS]


class Heap(NamedTuple):
    """The heap of a process as its C library states it, in GB, and the reader."""

    reader: str
    in_use: float
    free: float
    mapped: float


def heap() -> Heap | None:
    """States the heap of this process, in GB, as in use, free, and mapped.

    The resident set states what a process holds, not what of it the program asked for:
    the arena keeps the pages a transient peak occupied after the peak passes, and only
    the bytes in use tell that apart from a retention. The mapped bytes are what the
    allocator placed outside the arena, which a large allocation does of its own accord.

    The reader states which function answered, since the deprecated `mallinfo` is the one
    a glibc before 2.33 holds and it accounts for the main arena alone, so a figure that
    comes from there leaves the other arenas unstated.

    Returns:
      The reader, then the bytes in use, the bytes free within the arena, and the bytes
      mapped outside it, or `None` where the C library states neither function, or states
      only the deprecated one with fields that have overflowed
    """
    library = _libc()
    if library is None:
        return None

    for name, structure in (("mallinfo2", _MallInfo2), ("mallinfo", _MallInfo)):
        try:
            reader = getattr(library, name)
        except AttributeError:
            continue
        reader.restype = structure
        stats = reader()
        if any(getattr(stats, field) < 0 for field in _HEAP_FIELDS):
            continue

        return Heap(
            name,
            stats.uordblks / 1e9,
            stats.fordblks / 1e9,
            stats.hblkhd / 1e9,
        )

    return None


class Pages(NamedTuple):
    """The pages the kernel keeps for a process, in GB, by what backs them."""

    anonymous: float
    page_tables: float
    files: float


def pages() -> Pages | None:
    """States the pages of this process, in GB, by what backs them.

    The resident set is not all heap: the stacks the threads run on and the mappings a
    library makes for itself sit outside what the allocator accounts, and the kernel
    keeps a table for every mapping either way, which a process that maps and unmaps
    memory grows without asking the allocator for a byte. A resident set that creeps
    while the heap stays flat therefore reads as one of these, and the kernel states
    which. `smaps_rollup` states the pages no file backs and the whole of the resident
    set, so the pages a file does back follow by subtraction, and the page tables come
    from the status of the process.

    The pages of a file on `/dev/shm` or on `jobfs` count as anonymous: the kernel holds
    them in memory the way it holds a page the program asked for, and states them with
    the heap rather than with the libraries, so a segment of shared memory that grows
    reads in the anonymous share and not in this one.

    The share a file backs follows from the same read as the anonymous share, rather than
    from the per-file census of `mapped_memory`, so that the two figures this states add
    up to the resident set of one reading of the process, which is what the footprint
    charges the node for.

    Returns:
      The anonymous resident memory, the page tables, and the memory the kernel counts
      as held in files, or `None` where the kernel states no rollup of the mappings
    """
    figures = {}
    try:
        with open("/proc/self/smaps_rollup") as rollup:
            for line in rollup:
                if line.startswith("Rss:"):
                    figures["Rss"] = int(line.split()[1])
                elif line.startswith("Anonymous:"):
                    figures["Anonymous"] = int(line.split()[1])
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmPTE:"):
                    figures["VmPTE"] = int(line.split()[1])
    except (OSError, ValueError):
        return None

    if len(figures) < 3:
        return None

    return Pages(
        figures["Anonymous"] / 1e6,
        figures["VmPTE"] / 1e6,
        (figures["Rss"] - figures["Anonymous"]) / 1e6,
    )


def mapped_memory() -> dict[str, tuple[int, float]]:
    """States the memory this process holds through files, keyed by the file.

    What `pages` states in total, this splits by name, because a process that maps a file
    and never unmaps it grows without the allocator, the census, or the collector stating
    a byte, and no subtraction names it. A region with no file behind it, e.g. the heap or
    a stack, is left out: `pages` states the whole of it already.

    A file the process made and unlinked keeps the name it had, which the kernel marks
    `(deleted)`, so a segment of shared memory still reads as the one that created it.
    The pages of such a segment are the anonymous share of `pages` rather than the share
    held in files, which is why the two figures differ by what sits on `/dev/shm`.

    Returns:
      The mappings of each file, and the memory they hold in GB
    """
    memory = {}
    name = None
    try:
        with open("/proc/self/smaps") as mappings:
            for line in mappings:
                if line.startswith("Rss:"):
                    if name is not None:
                        count, held = memory.get(name, (0, 0.0))
                        memory[name] = (count + 1, held + int(line.split()[1]) / 1e6)
                    continue

                # Only a header states a name, the fields of the mapping following it, so
                # the name stands until the next header replaces it
                fields = line.split()
                if len(fields[0].split("-")) != 2:
                    continue

                # A header states the address range, the access, and then the file the
                # mapping comes from. The heap, the stacks, and the regions the kernel
                # names between brackets state no file, and their pages are the
                # anonymous share that `pages` states already
                name = (
                    fields[5]
                    if len(fields) > 5 and not fields[5].startswith("[")
                    else None
                )
    except (OSError, ValueError):
        return {}

    return memory


def _figure(value: float | None, places: int = 4) -> str:
    """States a figure of a timeline row, or states nothing where none was read.

    Args:
      value:
        The figure, or None where the platform states no such thing
      places:
        The decimals to state

    Returns:
      The figure at those decimals, or an empty field
    """
    return "" if value is None else f"{value:.{places}f}"


def vma_count() -> int | None:
    """Counts the mappings the kernel holds for this process.

    Page tables grow with the address space a process touches rather than with the bytes
    it holds, so the count of mappings, beside them, states whether a footprint that
    grows arrived as new mappings or as pages inside the ones it already held.

    Returns:
      The number of mappings, or None where the kernel states none
    """
    try:
        with open("/proc/self/maps") as mappings:
            return sum(1 for _ in mappings)
    except OSError:
        return None


def write_row(row: Sequence[str]) -> None:
    """Appends one row to the timeline, which the root rank alone writes.

    The rows of a run are one file, named with the columns its header states, so that a
    reader takes the timeline of a variant as a table without the log beside it.

    Args:
      row:
        The figures of the step, already stated at their precision, in the order
        `TIMELINE_COLUMNS` names them
    """
    Path("steps").mkdir(exist_ok=True)
    path = Path("steps/timeline.csv")
    if not path.exists():
        path.write_text(",".join(TIMELINE_COLUMNS) + "\n")

    with path.open("a") as timeline:
        timeline.write(",".join(row) + "\n")


def write_segments(label: str, memory: dict[str, tuple[int, float]]) -> None:
    """Records the files this process maps, for a later look at what grew.

    A growth spread over many files that each stay below the few a log line names would
    otherwise leave nothing to compare, and the file states every mapping of the run for
    the diff of two remeshes to read afterwards.

    Args:
      label:
        What the run is at, which names the file, i.e. its step
      memory:
        The files `mapped_memory` states, with the mappings and the memory of each
    """
    Path("segments").mkdir(exist_ok=True)
    Path(f"segments/segments.{label}.txt").write_text(
        "".join(
            f"{held:.4f} {count} {name}\n"
            for name, (count, held) in sorted(
                memory.items(), key=lambda entry: entry[1][1], reverse=True
            )
        )
    )


def trim_heap() -> bool:
    """Returns the freed pages of the heap to the system.

    The allocator keeps the pages a released object occupied for the next allocation of
    its size, so a resident set that survives a collection need not be one that still
    references anything. Trimming the heap states the difference: a footprint that falls
    here was freed and held in the arena rather than retained.

    Returns:
      Whether the trim ran, which needs a glibc `malloc_trim`
    """
    library = _libc()
    if library is None:
        return False

    try:
        trim = library.malloc_trim
    except AttributeError:
        return False

    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    trim(0)

    return True


def retained_by(target: object, depth: int = 8, shown: int = 8) -> list[str]:
    """Names every reference that holds what `retention_chain` stops on.

    The chain follows one referrer per step and stops where it runs out of depth or of
    referrers, which leaves the outermost holder unnamed whenever the walk arrived
    through containers. This reports the referrers of that last object instead, each
    named by the attribute, key, or index it holds the object by, with a key that is an
    identifier resolved to the object that carries it. An attribute beats a mapping,
    which beats a tuple, so the object rather than the collection it was found in comes
    first.

    Args:
      target:
        The object whose retention to explain
      depth:
        The number of references `retention_chain` follows
      shown:
        The number of referrers to report

    Returns:
      The referrers of the object the chain ends on, most likely holder first
    """
    chain, nodes = _retention_walk(target, depth)
    owners = _attribute_owners()
    node = nodes[-1]
    seen = {id(entry) for entry in nodes} | {id(nodes)}

    ranked = []
    for referrer in gc.get_referrers(node):
        if id(referrer) in seen or isinstance(
            referrer, (types.FrameType, weakref.ReferenceType)
        ):
            continue
        owner = owners.get(id(referrer), referrer)
        if isinstance(owner, dict):
            rank = 1
        elif isinstance(owner, tuple):
            rank = 2
        elif isinstance(owner, list):
            rank = 3
        else:
            rank = 0
        sized = len(referrer) if hasattr(referrer, "__len__") else 0
        ranked.append((rank, sized, _reference_path(owner, node, describe_keys=True)))

    if not ranked:
        return [f"  {chain[-1]} has no referrer left"]

    return [
        f"  {chain[-1]} <- {path}  ({size} {'entry' if size == 1 else 'entries'})"
        for _, size, path in sorted(ranked)[:shown]
    ]


def retained_fields(topologies: list[object], shown: int = 12) -> list[str]:
    """Names the fields still built on the retired meshes.

    A `Function` belongs to the mesh it was built on, so the functions a retired
    generation still holds say which of the simulation's fields pin it. They are counted
    by name and element, since a generation holds many of them, and the spaces they live
    in are counted apart, a space outliving its functions only when something else holds
    it.

    Args:
      topologies:
        The retired mesh topologies that survived the collection
      shown:
        The number of distinct fields to name

    Returns:
      A line naming the fields, and a line counting the function spaces
    """
    retired = {id(topology) for topology in topologies}
    fields: Counter[str] = Counter()
    spaces = set()
    for obj in gc.get_objects():
        if type(obj).__name__ != "Function":
            continue
        try:
            space = obj.function_space()
            topological = getattr(space, "topological", space)
            if id(topological.mesh()) not in retired:
                continue
        except (AttributeError, TypeError, ValueError):
            continue
        spaces.add(id(space))
        name = obj.name() or "unnamed"
        fields[f"{name} ({_element_name(space.ufl_element())})"] += 1

    named = ", ".join(f"{name} x{count}" for name, count in fields.most_common(shown))
    return [
        f"  Retained fields: {named if named else 'none'}",
        f"  Retained spaces: {len(spaces)}",
    ]


def retention_chain(target: object, depth: int = 8) -> list[str]:
    """Names the references that keep an object alive, innermost first.

    Args:
      target:
        The object whose retention to explain
      depth:
        The number of references to follow

    Returns:
      The type of the target, followed by how each step holds the one before it
    """
    return _retention_walk(target, depth)[0]


def write_memory_map() -> None:
    """Records the memory map of this process, for reading a core dump.

    A core holds the bytes of each mapping, but the kernel leaves out the name of the
    file a mapping comes from, so `gdb` cannot tell which library a frame of a crashed
    run belongs to. The map names every file, and the addresses it holds stay fixed for
    the lifetime of the process, so one file per rank resolves a core however late the
    run wrote it. The file is named after the process, whose identifier the core written
    for it carries too, as `core.<executable>.<host>.<pid>`.

    Libraries loaded after this call, e.g. kernels compiled on demand, are missing from
    the file.
    """
    maps = Path("/proc/self/maps").read_text()
    Path("maps").mkdir(exist_ok=True)
    Path(f"maps/maps.{os.getpid()}.txt").write_text(maps)


if __name__ == "__main__":
    write_memory_map()  # Name the libraries a core of this run holds
    log(
        f"Memory probe: variant {VARIANT}, timeline {TIMELINE_ENABLED}, "
        f"writes {WRITES_ENABLED}, trim {TRIM_ENABLED}"
    )
    if not PETSc.Log().isActive():
        # The object table the probe reads states what logging records, so a run that
        # was not asked for `-log_view` states it from here instead
        PETSc.Log().begin()
    build_simulation(AdaptiveSubductionDebug).run(time_end=prms.time_end)
