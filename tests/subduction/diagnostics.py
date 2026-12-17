"""Reports the state of the subduction case and draws the trench figure.

`SubductionDiagnostics` holds what the case reports at every frame and what the figure
tracks: the material indicators, the top-boundary sampler, the positions the two
estimators of `trench` state, the records those feed, and the references the retreat
and the drift are measured from. The case builds one of these in `set_up`, and calls
`record` from its `diagnostics` and `plot` from its `plot_diagnostics`, so that neither
the physics of the case nor the arithmetic of the frame sits in the same method.

The object survives a remesh, because the records and the figure do, while the samplers
and the indicators hold functions on the mesh they were built on and `rebuild` makes
them once more. `set_up` runs again after every adaptation, so the case calls `rebuild`
there.

The first rank alone draws the figure and writes it. Matplotlib is imported inside
`plot`, once the rank and the records have settled that this rank draws, so a rank that
never draws never builds its font cache: the warnings a job prints when its ranks race
for the lock of that cache then cannot arise.
"""

import resource
from time import perf_counter
from types import ModuleType

import firedrake as fd
import numpy as np
from mpi4py import MPI
from ufl.core.expr import Expr

from gadopt import GeodynamicalDiagnostics
from gadopt.templates import AdaptiveSimulation

# isort: off
import parameters as prms
from trench import convergence_peak, level_set_outcrop
# isort: on

_SURFACE_FLOW_SHARE = 0.2
"""Share of the peak speed the spread of the top boundary's velocity must reach before
the boundary states a flow."""

_TRENCH_REFERENCES = {
    "_reference_level_set": "trench_reference_level_set",
    "_reference_velocity": "trench_reference_velocity",
}
"""The attribute holding each trench reference, and the name it is stated under."""

_VOLUME_REFERENCE = "volume_reference_"
"""Prefix of the name a material's volume reference is stated under."""


def resident_memory() -> int | None:
    """States the resident memory of this process, as the kernel counts it.

    `resource.getrusage` reports the high-water mark of a process, which never falls, so
    it states what a rank once held rather than what it holds. The kernel states the
    current footprint in `/proc`, in kilobytes, and a platform that keeps no such file
    states no figure rather than the wrong one.

    Returns:
      The resident set of this process, in kilobytes, or None where the kernel states it
      nowhere this reads
    """
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return None

    return None


class SubductionDiagnostics:
    """Records what each frame of the case reports and draws the trench figure."""

    def __init__(
        self,
        simulation: AdaptiveSimulation,
        parameters: ModuleType | None = None,
        started: float | None = None,
    ) -> None:
        """Wraps a simulation, ready to report its frames.

        Args:
          simulation:
            The simulation whose fields the frames read, once its `set_up` has built
            them
          parameters:
            The module holding the case's parameters, `parameters` by default
          started:
            The wall clock the first frame reports the setup from, which the case sets
            before it builds the solvers, or `None` to start one here
        """
        self.simulation = simulation
        self.prms = parameters if parameters is not None else prms
        self._wall_clock = perf_counter() if started is None else started
        # The trench each estimator states at every frame, in Myr and kilometres, for
        # `plot`: the records share their times, and a frame an estimator states none
        # for records `None`
        self.times = []
        self.level_set_positions = []
        self.velocity_positions = []
        # The figure and its lines, which the first rank builds at its first frame and
        # then fills, and the output it last drew
        self._figure = None
        self._axes = None
        self._lines = {}
        self._plotted_output_counter = None
        self._reference_volumes = None
        self._reference_level_set = None
        self._reference_velocity = None

    def _profile(self, expression: Expr | fd.Function) -> list[tuple[float, float]]:
        """Samples an expression at the vertices of the top boundary.

        The expression is written into the vertex field, which each rank holds for
        itself, and the profiles gathered from every rank then cover the boundary once.

        Args:
          expression:
            The expression to sample, read into `vertices` at those vertices

        Returns:
          Pairs of the horizontal coordinate and the value, sorted by the coordinate
        """
        self.vertices.interpolate(expression)
        profile = sorted(
            zip(
                self.x.dat.data_ro[self.top_nodes].tolist(),
                self.vertices.dat.data_ro[self.top_nodes].tolist(),
            )
        )

        return sorted(
            pair for rank in self.simulation.comm.allgather(profile) for pair in rank
        )

    def checkpoint_state(self) -> dict[str, float]:
        """States the positions the retreat and the volume drift are measured from.

        The first frame of a chain that holds a position records the references, and a
        restart that reads them back states the retreat and the drift of the chain it
        continues rather than of the span it covers itself.

        Returns:
          Each reference that is held, keyed by the name it is written under
        """
        state = {}
        for attribute, name in _TRENCH_REFERENCES.items():
            reference = getattr(self, attribute)
            if reference is not None:
                state[name] = float(reference)
        for material, reference in (self._reference_volumes or {}).items():
            state[f"{_VOLUME_REFERENCE}{material}"] = float(reference)

        return state

    def plot(self, path: str = "trench.png") -> None:
        """Draws the trench position and its retreat against time.

        `record` states two estimates of the trench at every frame, in Myr and
        kilometres, and this method draws both as a position and a retreat from the
        start of the chain, positive oceanward: the outcrop of the weak layer, which the
        level set states, and the convergence of the surface velocity, which the flow
        states. The retreat reads from the same reference the log reports from, so a
        restart that continued a chain draws its retreat from where that chain began
        rather than from the frame it resumed at. The records are drawn as they stand,
        since the point of the two is the difference between them: the outcrop steps by
        the spacing of the boundary vertices whenever the grazing tongue is buried and
        returns, while the convergence moves with the flow, and averaging either would
        hide what the other states.

        The lines follow the records every step, while the figure is written only when
        the simulation writes an output: rendering it takes as long as a few frames of
        diagnostics, and the file then sits beside `output.pvd` rather than being
        rewritten at every step.

        Only the first rank draws and writes anything: the profiles are gathered on
        every rank, in `_profile`, so every rank records the same positions, while the
        figure belongs to the first rank alone.

        Args:
          path:
            The file the figure is written to, beside the output of the run
        """
        simulation = self.simulation
        if simulation.comm.rank != 0:
            return

        if not self.times:
            return

        # Imported once the guards have settled that this rank draws, so a rank that
        # never draws never builds the font cache
        import matplotlib.pyplot as plt

        series = (
            (
                "level-set outcrop",
                self.level_set_positions,
                "C0",
                "_reference_level_set",
            ),
            (
                "surface convergence",
                self.velocity_positions,
                "C2",
                "_reference_velocity",
            ),
        )
        if self._axes is None:
            figure, axes = plt.subplots(
                2, 1, sharex=True, figsize=(5, 4), layout="constrained"
            )
            self._lines = {
                name: (
                    axes[0].plot([], [], color=colour, linewidth=1.4, label=name)[0],
                    axes[1].plot([], [], color=colour, linewidth=1.4)[0],
                )
                for name, _, colour, _ in series
            }
            axes[0].set_ylabel("Trench position (km)")
            axes[0].legend(frameon=False, fontsize=8)
            # The retreat reads from the first frame of the chain, which the label
            # states on a second line: the axis is shorter than the phrase is wide, so
            # one line would reach past the axis and over the label of the one above it
            axes[1].set_ylabel("Retreat (km)\nfrom the chain's start")
            axes[1].set_xlabel("Time (Myr)")
            self._figure, self._axes = figure, axes

        kilometres = self.prms.distance_scale / 1e3
        for name, positions, _, attribute in series:
            # The retreat reads from the reference the log reports from, which `record`
            # states at the first frame that holds a position and a checkpoint restores:
            # a frame an estimator states none for is a gap, not a zero
            reference = getattr(self, attribute)
            if reference is None:
                continue
            reference *= kilometres
            recorded = [
                np.nan if position is None else position for position in positions
            ]
            self._lines[name][0].set_data(self.times, recorded)
            self._lines[name][1].set_data(
                self.times, [reference - position for position in recorded]
            )

        if simulation.output_counter == self._plotted_output_counter:
            return

        self._plotted_output_counter = simulation.output_counter
        for axis in self._axes:
            axis.relim()
            axis.autoscale_view()
        self._figure.savefig(path, dpi=100)

    def rebuild(self, space: fd.functionspaceimpl.WithGeometry) -> None:
        """Rebuilds, on the mesh the simulation now runs on, the objects that read it.

        `set_up` of the case runs again after every adaptation, and the samplers and
        indicators below hold functions on the mesh they were built on, so each remesh
        builds them once more while the records and the figure survive it.

        Args:
          space:
            The continuous space the boundary profiles are sampled in
        """
        simulation, parameters = self.simulation, self.prms
        # The framework's geodynamical object owns the reductions and the boundary
        # measures, and the expressions below are built once, so that the cache it keeps
        # per step sees the same objects every time
        self.geodynamical = GeodynamicalDiagnostics(
            simulation.stokes, simulation.T, top_id=simulation.boundary.top
        )
        self.geodynamical.register_functions(
            viscosity=simulation.fields["Viscosity"]["field"],
            **{f"level_set_{index}": psi for index, psi in enumerate(simulation.psi)},
        )
        # An expression from `split` carries the whole mixed function as its terminal,
        # which the diagnostics do not hold, hence the registered subfunction
        self.speed = fd.sqrt(fd.inner(self.geodynamical.u, self.geodynamical.u))
        # The top boundary is read through this vertex field, which samples the level
        # set and the velocity in turn, while `x` is the coordinate the profiles are
        # ordered by: the vertices themselves are the nodes of a boundary condition on
        # that field
        self.vertices = fd.Function(space, name="Top boundary (vertex)")
        self.x = fd.Function(space, name="x")
        self.x.interpolate(fd.SpatialCoordinate(simulation.mesh)[0])
        # The nodes of a boundary condition on the top boundary are its vertices, and
        # the local size of the space excludes the ghosts among them
        self.top_nodes = [
            node
            for node in fd.DirichletBC(space, 0.0, simulation.boundary.top).nodes
            if node < space.dof_dset.size
        ]
        # The material indicators nest the level sets: the last phase claims its region
        # first, each earlier phase claims what the later ones leave, and the background
        # phase is what none of them claims. `material_field` states the weights another
        # way, `material_phase_weights` giving every phase its own level set and the
        # background what the weights leave
        self.indicators = {}
        unclaimed = 1.0
        for material, psi in reversed(
            list(zip(parameters.materials[1:], simulation.psi))
        ):
            inside = fd.conditional(psi > 0.5, 1.0, 0.0)
            self.indicators[material] = inside * unclaimed
            unclaimed = unclaimed * (1.0 - inside)
        self.indicators[parameters.materials[0]] = unclaimed

    def record(self, initial: bool = False) -> tuple[str, str]:
        """States the state of the simulation as the two lines a frame logs.

        The first line reports, in the order it prints them:
        - The model time, in Myr.
        - The wall time of the step, marked `setup` for the frame that closes the setup
          and the initial Stokes solve, which share it.
        - The time step, in kyr, with the fraction of the ceiling the adaptor imposes,
          so that whether the CFL condition or that ceiling sets the pace reads at a
          glance.
        - The peak and root-mean-square velocities, in m/yr.
        - The viscosity range in Pa s, and the temperature range in the units the energy
          solver integrates.
        - The free-surface range in m, when the run carries a free surface.
        - The trench position in km with its retreat from the first frame of the chain,
          positive oceanward, from the outcrop of the weak layer and from the
          convergence of the surface velocity, for whichever the run states.
        - The drift of the phase volumes from the ones the chain started from, which
          states whether the level sets conserve them.
        - The cell count; the resident memory one rank holds now, at the mean and at
          the heaviest; then the high-water mark of one rank and of the job, in GB.

        The second line gives the volume fraction of each material phase, then its mean
        velocity in m/yr.

        A phase is the integral of its indicator at the quadrature of the diagnostics,
        so a phase thinner than a cell is carried by that quadrature rather than
        resolved. The two trench estimators resolve it to different lengths, which
        `trench` states for each: their difference is the offset between the interface
        and the flow it drives. The resident memory is what the ranks hold at the moment
        of the frame, while the high-water mark is what they once held: it never falls,
        so it rises with the largest mesh a run reaches and stays there, and a scheduler
        charging the job for the sum over its ranks reports more than the job holds. The
        reductions are those of `GeodynamicalDiagnostics`, which caches them until the
        fields they read change.

        Args:
          initial:
            Whether these are the initial diagnostics, which the wall time states as
            `setup` rather than as `step`. The references the retreat and the drift are
            measured from are recorded whenever none is held, whatever this says, since
            a restored checkpoint supplies them where no frame states them

        Returns:
          The two lines the frame logs, the state first and the phases second
        """
        simulation, parameters = self.simulation, self.prms
        now = perf_counter()
        wall_time = now - self._wall_clock
        self._wall_clock = now

        # The adaptor limits its step to the output frequency when that is a duration,
        # so the ratio states whether the CFL condition or that ceiling sets the pace
        time_step = float(simulation.time_step) / parameters.myr_to_seconds * 1e3
        if isinstance(simulation.output_frequency, float):
            pace = (
                f"dt={time_step:.1f} kyr "
                f"({float(simulation.time_step) / simulation.output_frequency:.2f} "
                f"of cap)"
            )
        else:
            pace = f"dt={time_step:.1f} kyr"
        pace = f"{'setup' if initial else 'step'} {wall_time:.1f} s | {pace}"

        simulation.update_field("Viscosity")
        viscosity = simulation.fields["Viscosity"]
        temperature_min = self.geodynamical.T_min()
        temperature_max = self.geodynamical.T_max()
        viscosity_min = self.geodynamical.min(viscosity["field"])
        viscosity_max = self.geodynamical.max(viscosity["field"])

        if parameters.free_surface:
            # The free surface is solved on the top boundary alone, and the interior of
            # its field keeps the zero it started from, so the range is the boundary's
            surface_min, surface_max = (
                self.geodynamical.eta_min(),
                self.geodynamical.eta_max(),
            )
            surface_scale = parameters.scales["Free surface"]
            surface = (
                f" | free surface=[{surface_min * surface_scale:.1f}, "
                f"{surface_max * surface_scale:.1f}] m"
            )
        else:
            surface = ""

        volumes, mean_speeds = {}, {}
        for material, indicator in self.indicators.items():
            volumes[material] = self.geodynamical.integral(indicator)
            carried = self.geodynamical.integral(indicator * self.speed)
            mean_speeds[material] = (
                carried / volumes[material] if volumes[material] else 0
            )

        # The indicators partition the domain, so their sum is its measure. The
        # reference is recorded once, so a restart that restored one states the drift
        # of the whole chain rather than of its own span
        domain = sum(volumes.values())
        if self._reference_volumes is None:
            self._reference_volumes = volumes
            drift = 0.0
        else:
            drift = max(
                abs(volumes[material] - reference) / domain
                for material, reference in self._reference_volumes.items()
            )

        # Two estimators of the same boundary, reported side by side: the outcrop of
        # the weak layer, which the level set states to the spacing of the boundary
        # vertices, and the convergence of the surface velocity, which the flow states
        # over the span its fall is measured over
        time = float(simulation.time) / simulation.time_normalisation
        kilometres = parameters.distance_scale / 1e3
        level_set_trench = self.trench_level_set()
        velocity_trench = self.trench_velocity()
        trench_text = ""
        if level_set_trench is not None or velocity_trench is not None:
            self.times.append(time)
            self.level_set_positions.append(
                None if level_set_trench is None else level_set_trench * kilometres
            )
            self.velocity_positions.append(
                None if velocity_trench is None else velocity_trench * kilometres
            )
        for name, position, reference in (
            ("level set", level_set_trench, "_reference_level_set"),
            ("velocity", velocity_trench, "_reference_velocity"),
        ):
            if position is None:
                continue
            if getattr(self, reference) is None:
                setattr(self, reference, position)
            trench_text += (
                f" | trench ({name})={position * kilometres:.0f} km "
                f"(retreat "
                f"{(getattr(self, reference) - position) * kilometres:+.1f} km)"
            )

        metres_per_year = parameters.distance_scale * parameters.myr_to_seconds / 1e6

        # `ru_maxrss` is the resident high-water mark of one process, in kilobytes,
        # which never falls, so it states what a rank once held rather than what it
        # holds, and the scheduler accounts the job for the sum over its ranks, which
        # lifts for good at every remesh that redistributes the work. The kernel states
        # the footprint the ranks hold now, which is what the job costs
        memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rank_memory = simulation.comm.allreduce(memory, MPI.MAX) / 1e6
        job_memory = simulation.comm.allreduce(memory, MPI.SUM) / 1e6
        resident = resident_memory()
        footprint = f"peak RSS {rank_memory:.1f} GB/rank, {job_memory:.1f} GB/job"
        if resident is not None:  # A platform that states no footprint keeps the mark
            mean_memory = (
                simulation.comm.allreduce(resident, MPI.SUM)
                / simulation.comm.size
                / 1e6
            )
            heavy_memory = simulation.comm.allreduce(resident, MPI.MAX) / 1e6
            footprint = (
                f"RSS {mean_memory:.2f} GB/rank at the mean, {heavy_memory:.2f} at the "
                f"heaviest | {footprint}"
            )
        cells = simulation.comm.allreduce(simulation.mesh.cell_set.size, MPI.SUM)

        state = (
            f"t={time:.2f} Myr | "
            f"{pace} | "
            f"u_max={self.geodynamical.max(self.speed) * metres_per_year:.2e} m/yr | "
            f"u_rms={self.geodynamical.u_rms() * metres_per_year:.2e} m/yr | "
            f"eta=[{viscosity_min * parameters.viscosity_scale:.2e}, "
            f"{viscosity_max * parameters.viscosity_scale:.2e}] Pa s | "
            f"T=[{temperature_min:.3f}, {temperature_max:.3f}]"
            f"{surface}{trench_text} | volumes drift={drift:.1e} | "
            f"cells={cells} | {footprint}"
        )
        phases = " | ".join(
            f"{material}: {volumes[material] / domain:.3f} vol, "
            f"{mean_speeds[material] * metres_per_year:.2e} m/yr"
            for material in parameters.materials
        )

        return state, phases

    def restore_state(self, state: dict[str, float]) -> None:
        """Takes the references a checkpoint carries, which `record` then keeps.

        Args:
          state:
            The entries the file held, the clock and the other objects' entries among
            them
        """
        for attribute, name in _TRENCH_REFERENCES.items():
            if name in state:
                setattr(self, attribute, float(state[name]))

        volumes = {
            name.removeprefix(_VOLUME_REFERENCE): float(value)
            for name, value in state.items()
            if name.startswith(_VOLUME_REFERENCE)
        }
        if volumes:
            self._reference_volumes = volumes

    def trench_level_set(self) -> float | None:
        """Locates the outcrop of the plate interface on the top boundary.

        Returns:
          The horizontal coordinate of the trench, in the units of `domain_dims`, or
          `None` when the run carries no weak layer, or the phase never leaves the top
          boundary
        """
        if "weak layer" not in self.prms.materials:
            return None

        index = self.prms.materials[1:].index("weak layer")

        return level_set_outcrop(self._profile(self.simulation.psi[index]))

    def trench_velocity(self) -> float | None:
        """Locates the plate boundary from the convergence of the surface velocity.

        The fall is measured over `parameters.trench_span` of the boundary, which
        `trench.convergence_peak` states the reason for.

        A boundary that is barely moving states the elements rather than a flow, and the
        steepest fall of what it states is wherever their wobble peaks. The first frame
        of a run is the one that reads so: the initial solve starts from rest, and the
        surface it leaves carries a small fraction of the peak speed of the domain. The
        estimate therefore waits for the spread of the boundary's horizontal velocity to
        reach `_SURFACE_FLOW_SHARE` of that peak, which the frames of a flow that has
        started exceed several times over.

        Returns:
          The horizontal coordinate of the plate boundary, in the units of
          `domain_dims`, or `None` when the surface shows no convergence away from its
          own boundaries, or carries too little of the flow for its decline to state
          anything
        """
        profile = self._profile(self.simulation.stokes.subfunctions[0][0])
        spread = np.ptp([value for _, value in profile])
        if spread < _SURFACE_FLOW_SHARE * self.geodynamical.max(self.speed):
            return None

        return convergence_peak(profile, self.prms.trench_span)
