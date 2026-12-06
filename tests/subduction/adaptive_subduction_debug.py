"""Runs the subduction case with a memory probe at every remesh.

The case lives in `adaptive_subduction`; this module subclasses its simulation to
report, at each remesh, what the collection reclaimed, how many library objects are
alive, which retired meshes the run still holds and through which reference, and the
fields built on them. `write_memory_map` records the libraries a core of the run holds,
for `gdb` to read. The parameters, the initialisation, and the physics are imported
from the case module, so the probe cannot drift from what it measures.
"""

import gc
import os
import types
import weakref
from collections import Counter
from pathlib import Path

from mpi4py import MPI

from gadopt import log

# isort: off
import parameters as prms
from adaptive_subduction import AdaptiveSubduction, build_simulation
# isort: on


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

        The retired meshes are then counted on every rank and the census taken on the
        first two, since it costs a walk of every live object and the rank that
        serialises the adaptation is the one that might hold a generation the others
        never built. The extremes of the count tell a retention of the application's
        from one of a single rank's, and the root reports both ranks, `log` writing
        there alone. `retention_chain` then names the reference that keeps a retired
        mesh, and `retained_fields` names the fields built on it.
        """
        memory_before = self.comm.allreduce(resident_memory(), MPI.MAX)
        reclaimed = self.comm.allreduce(gc.collect(), MPI.MAX)
        memory_after = self.comm.allreduce(resident_memory(), MPI.MAX)

        retired = getattr(self, "_retired_topologies", ())
        survived = [
            topology for reference in retired if (topology := reference()) is not None
        ]
        # Every rank knows how many of the meshes it retired survived the collection, so
        # the extremes tell a retention of the application's from one rank's alone
        lightest = self.comm.allreduce(len(survived), MPI.MIN)
        heaviest = self.comm.allreduce(len(survived), MPI.MAX)

        # The census walks every live object, so the first two ranks alone take it
        census = object_census() if self.comm.rank <= 1 else None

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
                )[:4]
            self._remesh_census = census
            report = (sum(census.values()), [(name, delta) for delta, name in growth])
        reports = self.comm.gather(report, root=0)

        if self.comm.rank != 0:
            return

        log(
            f"Remesh footprint: resident {memory_before / 1e6:.2f} -> "
            f"{memory_after / 1e6:.2f} GB/rank, {reclaimed} objects reclaimed"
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
            count, grown = rank_report
            detail = (
                " (grew "
                + ", ".join(f"{name} {delta:+d}" for name, delta in grown)
                + ")"
                if grown
                else ""
            )
            log(f"Rank {rank}: {count} library objects alive{detail}")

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


def _holder_path(owner: object, node: object) -> str:
    """Names how `owner` holds `node`, resolving an identifier key.

    Args:
      owner:
        The object that holds `node`
      node:
        The object held

    Returns:
      The attribute, key, or index `owner` holds `node` by
    """
    if isinstance(owner, dict):
        for key, value in owner.items():
            if value is node:
                return f"dict[{_describe_key(key)}]"

    return _reference_path(owner, node)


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


def _reference_path(owner: object, target: object) -> str:
    """Names the way `owner` reaches `target`, as a type and an attribute path."""
    path = ""
    if isinstance(owner, dict):
        for key, value in owner.items():
            if value is target:
                path = f"[{key!r}]"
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


def resident_memory() -> int:
    """Evaluates the resident memory of this process, in kilobytes.

    `resource.getrusage` reports the high-water mark of a process, which never falls, so
    it cannot show a collection handing memory back. The kernel reports the current
    footprint in `/proc`, which can.
    """
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])

    raise RuntimeError("The kernel reports no resident memory for this process.")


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
        ranked.append(
            (rank, sized, f"{type(owner).__name__}: {_holder_path(owner, node)}")
        )

    if not ranked:
        return [f"  {chain[-1]} has no referrer left"]

    return [
        f"  {chain[-1]} <- {path}  ({size} entries)"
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
    return [f"  Retained fields: {named}", f"  Retained spaces: {len(spaces)}"]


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
    build_simulation(AdaptiveSubductionDebug).run(time_end=prms.time_end)
