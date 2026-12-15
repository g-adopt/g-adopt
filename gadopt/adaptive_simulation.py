"""This module provides the base class for simulations with adaptive meshes.

The class drives the mesh-adaptivity cycle of Animate: fields flagged for adaptation are
turned into a metric, the mesh is regenerated from the metric, and the simulation
objects are rebuilt on the new mesh by the subclass, which provides the physics.
"""

import abc
from collections import deque
from collections.abc import Callable
from pathlib import Path
from shutil import rmtree
from sys import float_info
from typing import Protocol, runtime_checkable

import firedrake as fd
from animate.adapt import adapt
from animate.metric import RiemannianMetric
from mpi4py import MPI
from ufl.core.expr import Expr
from ufl.indexed import Indexed

from .utility import function_name, log

__all__ = ["AdaptiveSimulation", "CheckpointState"]

_CHECKPOINT_STATE = "gadopt_state"
"""Prefix of the attributes recording the state a restart resumes from."""


@runtime_checkable
class CheckpointState(Protocol):
    """What an object a simulation holds adds to a checkpoint.

    A simulation carries more across a restart than the clock and the step, and the
    object that owns that state is what states it. `AdaptiveSimulation` reads and writes
    the entries of every attribute of the instance that conforms to this protocol, so a
    case states them once, where they live, rather than once on itself for each object
    it holds. `restore_state` receives the whole of what the file held, the clock and
    the other owners' entries among it, so an object reads the keys it stated and
    leaves the rest.
    """

    def checkpoint_state(self) -> dict[str, float | int]:
        """States what the object carries across a restart, keyed by its file name."""
        ...

    def restore_state(self, state: dict[str, float | int]) -> None:
        """Reads those entries back, once the clock and the step are restored."""
        ...


class AdaptiveSimulation(abc.ABC):
    """Base class for a time-stepped simulation on an adaptively refined mesh.

    Subclasses provide the physics through the abstract methods `initialise` and
    `set_up`, registering their fields with `add_field` and optionally overriding
    `time_loop`, `diagnostics`, and `plot_diagnostics`. This class provides everything
    else: the mesh-adaptivity cycle, the interpolation of fields onto adapted meshes,
    and the checkpointing, restart, and output of the simulation state. Near a steady
    state, mesh adaptation is disabled once remeshes perturb the solution more than it
    changes per time step (`remesh_jump_limit`).

    The lifecycle of a simulation is:

        __init__: `initialise` on the initial mesh, followed by the initial
            mesh-adaptivity loops with `initialise` re-run between loops, and the
            initial checkpoint and output
        run: [`time_loop`, `adapt_mesh`, `set_up`] until the end condition is met

    A simulation started from a checkpoint takes its mesh from the file and calls
    `restore` from `initialise`, instead of initialising its fields, which resumes the
    state the checkpoint holds along with its clock, time step, and iteration count.
    What a subclass carries beyond the solutions belongs on an object it holds that
    conforms to `CheckpointState`: `checkpoint_state` states those entries along with
    the clock, and `restore` hands them back, so the subclass states neither method
    itself.

    A typical subclass defines no `__init__`, passing the mesh and the simulation
    parameters to this constructor. A subclass that does define its own `__init__` must
    set everything `initialise` requires before delegating to this constructor, since
    `initialise` runs within it.
    """

    def __init__(
        self,
        mesh: fd.MeshGeometry | None,
        metric_fields: dict[str, dict[str, bool | float | list[bool | float]]],
        metric_parameters: dict[str, int | float],
        time_step: float,
        *,
        adapt_calls: int = 3,
        initial_adapt_loops: int = 3,
        iterations: int = 16,
        remesh_jump_limit: float | None = 2.0,
        checkpoint_dir: str | Path = "checkpoints",
        checkpoint_frequency: int | float = 1,  # noqa: PYI041
        output_file: str | Path = "output.pvd",
        output_frequency: int | float = 1,  # noqa: PYI041
        time_normalisation: float = 1.0,
        comm: MPI.Comm = MPI.COMM_WORLD,
        restart: str | None = None,
    ) -> None:
        """Stores the simulation setup and performs the initial solve.

        Args:
          mesh:
            Firedrake mesh on which the simulation starts, or None when `restart` gives
            the checkpoint to load it from.
          metric_fields:
            Fields driving the mesh adaptation, keyed by field name, with the per-field
            metric modifiers `scale` and `log` documented under `add_field` as values;
            components of vector fields provide lists thereof.
          metric_parameters:
            Parameters passed to Animate's RiemannianMetric, as documented under
            `set_parameters` in `animate/metric.py`. The target complexity and the
            minimum and maximum metric magnitudes must be specified.
          time_step:
            Initial time step, also the time-step `Constant` handed to the subclass's
            solvers through the `time_step` attribute.
          adapt_calls:
            Number of times the mesh is adapted, with fields interpolated between calls,
            whenever `adapt_mesh` is invoked.
          initial_adapt_loops:
            Number of mesh-adaptivity loops performed on the initial fields, with
            `initialise` re-run between loops.
          iterations:
            Number of time steps between mesh adaptations, i.e. the iteration budget of
            `time_loop`, which a restart shortens for the block it opens.
          remesh_jump_limit:
            Jump in the measure returned by `diagnostics` across a remesh beyond which
            mesh adaptation is disabled, once exceeded by two consecutive remeshes; None
            disables the freezing. The default of 2.0 freezes adaptation once a remesh
            perturbs the solution by more than it changes per time step.
          checkpoint_dir:
            Directory holding the checkpoints, which the initial checkpoint recreates,
            so a restart cannot start from a checkpoint inside it; defaults to
            `checkpoints`.
          checkpoint_frequency:
            Frequency of checkpointing: an int counts time steps and a float spans
            simulation time, the exact runtime type picking the semantics.
          output_file:
            VTK file holding the output time series; defaults to `output.pvd`.
          output_frequency:
            Frequency of output: an int counts time steps and a float spans simulation
            time, the exact runtime type picking the semantics.
          time_normalisation:
            Divisor applied to the simulation time when writing output, e.g. the number
            of time units per million years.
          comm:
            Communicator the simulation runs on, over which the metric maxima and the
            checkpoint and output writes are collective; defaults to `MPI.COMM_WORLD`.
          restart:
            Path to a checkpoint to resume from, or None to start from the initial
            condition. The checkpoint supplies the mesh and, through `restore`, the
            state it holds, so `initial_adapt_loops` is zero and the initial mesh
            adaptivity loops are skipped. It is stored as the `restart_file` attribute,
            which `initialise` reads to decide whether to call `restore`.

        Raises:
          ValueError: neither a mesh nor a checkpoint is given
          ValueError: the checkpoint sits in the directory a run recreates

        Notes:
          `initialise` is invoked within this constructor; a subclass defining its own
          `__init__` must set everything `initialise` requires before delegating here.

        """
        checkpoint_path = Path(checkpoint_dir)
        if restart is not None:
            if Path(restart).resolve().parent == checkpoint_path.resolve():
                raise ValueError(
                    f"the restart checkpoint {restart} sits in {checkpoint_dir}, which "
                    "a run recreates: copy it elsewhere first, e.g. "
                    f"`mkdir -p restart && cp {restart} restart/`, and restart from "
                    "that copy"
                )

            with fd.CheckpointFile(restart, "r") as checkpoint:
                mesh = checkpoint.load_mesh()

            # The checkpoint holds the state the initial loops converged to, and a
            # restart resumes from it rather than from the initial fields
            initial_adapt_loops = 0
        elif mesh is None:
            raise ValueError("a simulation starts from a mesh or a restart checkpoint")

        self.mesh = mesh
        self.restart_file = restart
        self.comm = comm
        # The fields the subclass registers through `add_field`, keyed by field name
        self.fields: dict[str, dict] = {}
        self._checkpoint_dir = checkpoint_path
        self._output_path = Path(output_file)
        self.metric_fields = metric_fields
        self.metric_parameters = metric_parameters
        self.adapt_calls = adapt_calls
        self.initial_adapt_loops = initial_adapt_loops
        self.iterations = iterations
        # The block length, which a restart shortens for the block it opens
        self._configured_iterations = iterations
        self.remesh_jump_limit = remesh_jump_limit
        self.checkpoint_frequency = checkpoint_frequency
        self.output_frequency = output_frequency
        self.time_normalisation = time_normalisation

        # Time-stepping objects
        self.time = fd.Constant(0.0)  # Initial time
        self.time_step = fd.Constant(time_step)  # Initial time step
        self.step = 0  # A counter to keep track of the simulation time-loop iterations
        self.checkpoint_counter = 0  # A counter to keep track of checkpoint files
        self.output_counter = 0  # A counter to keep track of output files

        # Steady-state tracking: the measure of the solution's change returned by
        # `diagnostics`, the measure just before the most recent remesh, the jump
        # factors of the two most recent remeshes, and whether a remesh just occurred
        self._measure = None
        self._measure_pre_remesh = None
        self._remesh_jumps = deque(maxlen=2)
        self._just_remeshed = False
        # Whether mesh adaptation has been disabled near a steady state, which a
        # subclass may set to freeze the mesh it runs on
        self.remesh_frozen = False

        self.initialise()  # Initialise solutions on the initial mesh

        for iteration in range(self.initial_adapt_loops):
            # Adapt original mesh based on initial fields
            log(f"Initial adapt iteration #{iteration}")
            self.adapt_mesh(initial=True)

            self.initialise()  # Initialise solutions on the adapted mesh

        # Write initial checkpoint and output
        self.write_checkpoint(initial=True)
        self.write_output(initial=True)

        # Calculate initial simulation diagnostics
        self._measure = self.diagnostics(initial=True)

    def _checkpoint_owners(self) -> list[CheckpointState]:
        """Lists the attributes of the simulation that state what they carry.

        The attributes are scanned rather than named, so a case hands its objects to the
        simulation and states nothing itself.

        Returns:
          Those that conform to `CheckpointState`, in the order they were set
        """
        return [
            owner for owner in vars(self).values() if isinstance(owner, CheckpointState)
        ]

    def _require_positive_metric(self, name: str, field_specs: dict) -> None:
        """Raises where a field whose metric is taken in logarithm is not positive.

        A logarithm of a field that reaches zero or below states no metric: the Hessian
        assembles a NaN, and the solve that builds the metric of it then fails as a
        divergence that names neither the field nor the reason. Reading the field here
        states both, before that solve runs.

        Args:
          name:
            Name of the field, as `add_field` registered it
          field_specs:
            The entry `add_field` stored, whose `metric_mods` state whether the metric of
            the field, or of each component of it, is taken in logarithm

        Raises:
          ValueError: the field, or a component of it taken in logarithm, reaches zero or
            below
        """
        logged = field_specs["metric_mods"]["log"]
        per_component = isinstance(logged, list)
        figures = logged if per_component else [logged]
        values = field_specs["field"].dat.data_ro
        for index, use_log in enumerate(figures):
            if not use_log:
                continue

            column = values[:, index] if per_component else values
            lowest = self.comm.allreduce(column.min(), MPI.MIN)
            if lowest <= 0:
                raise ValueError(
                    f"the metric of {name} is taken in logarithm, and the field reaches "
                    f"{lowest:g} at its lowest, of a maximum of "
                    f"{self.comm.allreduce(column.max(), MPI.MAX):g}: a field whose "
                    "metric is taken in logarithm must stay positive, so the expression "
                    "it is interpolated from must not reach zero"
                )

    def adapt_mesh(self, initial: bool = False) -> None:
        """Adapts the mesh to the fields flagged for adaptation.

        For each adapt call, a Hessian-based metric is computed per flagged field,
        component-wise for vector fields, and the metrics are combined into an overall
        metric from which the mesh is regenerated. Flagged fields are interpolated onto
        each new mesh before the next call; fields excluded from the metric are left to
        `set_up`, which recomputes them.

        Args:
          initial:
            Whether the adaptation is part of the initial loops, in which case only the
            first adapt call is performed and no fields are interpolated, since
            `initialise` re-runs afterwards.

        Raises:
          ValueError: `metric_fields` names a field no `add_field` registered, which
            would otherwise drop the field from the metric without a word
          ValueError: no field is flagged for adaptation

        """
        missing = set(self.metric_fields) - set(self.fields)
        if missing:
            raise ValueError(
                f"`metric_fields` names {sorted(missing)}, which `add_field` has not "
                "registered: a field drives the adaptation through the name it is "
                "registered with"
            )

        def add_metric(
            field: fd.Function | Indexed, scale: float = 1.0, use_log: bool = False
        ) -> None:
            """Computes the Hessian-based metric of a scalar field and appends it to
            `metrics`.

            The Hessian is that of the base-10 logarithm of the field if `use_log` is
            set, and the metric is scaled by `scale` and by the maximum value of its
            Frobenius norm across the mesh.
            """
            # Firedrake function for a metric over the mesh where the field lives
            metric = RiemannianMetric(M, name=f"Metric ({function_name(field)})")
            metric.set_parameters(self.metric_parameters)  # Set metric parameters
            # Field Hessian
            metric.compute_hessian(fd.ln(field) / fd.ln(10.0) if use_log else field)
            metric.enforce_spd()  # Ensure boundedness (symmetric positive-definite)

            # Frobenius norm
            metric_magnitude.interpolate(fd.sqrt(fd.inner(metric, metric)))
            metric_magnitude_max = self.comm.allreduce(
                metric_magnitude.dat.data_ro.max(), MPI.MAX
            )
            # Scale metric by the maximum value of its Frobenius norm across the mesh,
            # floored at the machine epsilon to guard against a vanishing Hessian, e.g.
            # for a constant field, which would otherwise divide by zero
            metric.assign(
                scale * metric / max(metric_magnitude_max, float_info.epsilon)
            )

            metrics.append(metric)

        for name, field_specs in self.fields.items():
            if field_specs["include_in_metric"]:
                self.update_field(name)
                self._require_positive_metric(name, field_specs)

        for call_count in range(self.adapt_calls):
            log(f"Adapt call #{call_count}")

            M = fd.TensorFunctionSpace(self.mesh, "CG", 1)
            N = fd.FunctionSpace(self.mesh, "CG", 1)
            metric_magnitude = fd.Function(N)

            metrics = []
            for field_specs in self.fields.values():
                if not field_specs["include_in_metric"]:
                    continue

                if isinstance(field_specs["field"].ufl_element(), fd.VectorElement):
                    # Components of vector fields are passed separately, with the
                    # modifiers provided per component
                    for dim in range(field_specs["field"].ufl_shape[0]):
                        add_metric(
                            field_specs["field"][dim],
                            field_specs["metric_mods"]["scale"][dim],
                            field_specs["metric_mods"]["log"][dim],
                        )
                else:
                    add_metric(
                        field_specs["field"],
                        field_specs["metric_mods"]["scale"],
                        field_specs["metric_mods"]["log"],
                    )

            if not metrics:
                raise ValueError("No fields are flagged for mesh adaptation.")

            overall_metric = metrics[0].copy(deepcopy=True)  # Overall metric
            overall_metric.rename("Metric (overall)")
            # Minimum in all directions across all metrics
            overall_metric.intersect(*metrics[1:])
            # Ensure boundedness (symmetric positive-definite)
            overall_metric.enforce_spd()
            # Rescale metric to achieve the desired target complexity
            overall_metric.normalise()

            # Adapting the mesh can generate new nodes outside of the original mesh
            # Increase tolerance to ensure point location does not fail
            self.mesh.tolerance = 0.1
            # Generate new mesh based on overall metric
            self.mesh = adapt(self.mesh, overall_metric, serialise=True)

            if initial:
                break

            self.interpolate_fields()

    def add_field(
        self,
        name: str,
        field: fd.Function,
        expr: Expr | None = None,
        scale: float | Callable = 1.0,
    ) -> None:
        """Registers a field for mesh adaptation, interpolation, and output.

        A field drives the mesh adaptation when `metric_fields` names it, which supplies
        the `scale` and `log` modifiers of its metric: `scale` multiplies the Hessian,
        and `log` switches it to the base-10 logarithm of the field. `write_output`
        writes the field scaled by the `scale` argument, interpolating it into an output
        Function that spans the space of the field.

        Args:
          name:
            Name of the field, which keys `fields` and names its output
          field:
            Function holding the field on the current mesh
          expr:
            UFL expression the field is interpolated from, when it is a derived
            diagnostic rather than a solution
          scale:
            Scalar or callable applied to the field for output
        """
        metric_mods = self.metric_fields.get(name)
        self.fields[name] = {
            "field": field,
            "output": fd.Function(field.function_space(), name=name),
            "include_in_metric": metric_mods is not None,
            "metric_mods": metric_mods,
            "scale": scale,
        }
        if expr is not None:
            self.fields[name]["expr"] = expr

    def after_remesh(self) -> None:
        """Records what the mesh adaptation produced, once `set_up` has rebuilt it.

        Optional method doing nothing by default; subclasses are free to override it,
        e.g. to reset a time step the new mesh no longer resolves.
        """

    def before_remesh(self) -> None:
        """Captures what the mesh adaptation discards, just before it runs.

        Optional method doing nothing by default; subclasses are free to override it,
        e.g. to keep a quantity the interpolation smooths and the next measure compares
        against.
        """

    def checkpoint_state(self) -> dict[str, float | int]:
        """States what a restart reads back beyond the solutions themselves.

        The clock, the time step, and the step are what every restart needs, and each
        attribute of the instance that conforms to `CheckpointState` adds what it owns,
        so a case writes no hook of its own. The write and the read both go through this
        method, so a file states exactly the keys the instance states, each as an
        attribute of the file under `gadopt_state_`, which carries the type of its value.

        Returns:
          The state, keyed by the name it is written under

        Raises:
          ValueError:
            An owner states a key that the simulation or an earlier owner already
            states, which would otherwise overwrite it unseen
        """
        state = {
            "time": float(self.time),
            "time_step": float(self.time_step),
            "step": int(self.step),
        }
        for owner in self._checkpoint_owners():
            stated = owner.checkpoint_state()
            clash = stated.keys() & state.keys()
            if clash:
                raise ValueError(
                    f"{type(owner).__name__} states {sorted(clash)}, already stated by "
                    "the simulation or an earlier owner"
                )
            state.update(stated)

        return state

    def diagnostics(self, initial: bool = False) -> float | None:
        """Computes simulation diagnostics.

        Optional method doing nothing by default; subclasses are free to override it,
        e.g. to compute and log integral diagnostics, such as G-ADOPT's geodynamical
        diagnostics, or to track a convergence measure for `steady_state`.

        The method may return a scalar measure of the solution's change over the last
        time step, e.g. the change of a solution field, which the base class tracks
        across remeshes: once the measure jumps across two consecutive remeshes by more
        than `remesh_jump_limit`, mesh adaptation is disabled, since remeshing then
        perturbs the solution by more than it changes per time step.

        The method is invoked with `initial` set, once the simulation is initialised,
        i.e. after the initial mesh-adaptivity loops and the initial checkpoint and
        output, and after every time step, immediately before `plot_diagnostics`.

        Args:
          initial:
            Whether the diagnostics are the initial ones, in which case the simulation
            is at its initial state, e.g. for creating a log file.

        Returns:
          A measure of the solution's change over the last time step, or None.

        """

    @abc.abstractmethod
    def initialise(self) -> None:
        """Initialises the simulation on the current mesh.

        This method must call `set_up` with `initial=True`, initialise the solution
        fields, and, for a transient simulation, drive the solvers to compute a
        consistent initial state. It is invoked on the initial mesh and again after
        every initial mesh-adaptivity loop.

        A simulation restarted from a checkpoint calls `restore` here, once `set_up` has
        run, instead of initialising its fields and driving its initial solve, so that
        the state the checkpoint holds resumes the run it continues.
        """

    def interpolate_fields(self) -> None:
        """Interpolates the simulation fields onto the current mesh.

        All fields flagged for adaptation are interpolated, as are fields without an
        expression; the remaining fields, e.g. derived diagnostics, are left to
        `set_up`, which recomputes them from their expressions.
        """
        for field_specs in self.fields.values():
            if not field_specs["include_in_metric"] and "expr" in field_specs:
                continue

            field = field_specs["field"]
            space = fd.FunctionSpace(self.mesh, field.ufl_element())
            new_field = fd.Function(space, name=field.name())
            new_field.interpolate(field)
            field_specs["field"] = new_field

    def plot_diagnostics(self) -> None:
        """Produces graphs of simulation diagnostics.

        Optional method doing nothing by default; subclasses are free to override it,
        e.g. to plot time series of the values computed by `diagnostics`.

        The method is invoked by `time_loop` after every time step, following
        `diagnostics`. Unlike the latter, it is not invoked upon initialisation, since
        time series are empty at that point.

        """

    def record_measure(self) -> None:
        """Records the measure `diagnostics` returns and the jump across a remesh.

        `time_loop` invokes it after every time step, and an override of the latter must
        call it likewise, or the steady-state tracking of `run` never sees the jumps
        across remeshes that freeze mesh adaptation.
        """
        self._measure = self.diagnostics()
        if self._just_remeshed:  # The measure follows a remesh
            self._just_remeshed = False
            # Record the jump the measure suffers across the remesh
            if self._measure is not None and self._measure_pre_remesh:
                self._remesh_jumps.append(self._measure / self._measure_pre_remesh)

    def restore(self) -> None:
        """Restores the state a restart checkpoint holds.

        The solutions are assigned into the functions `set_up` built, so that the
        solvers and the diagnostics of the subclass keep reading the objects they were
        given, while the state `write_checkpoint` records in the attributes of the file
        restores the clock, the time step, and the step, and then reaches
        `restore_state` of the objects it holds for whatever else they own. The counters
        naming the checkpoint and output files follow from them. The first block of a
        restart is shortened, so that its remesh lands on the step the run being
        continued remeshed at, which keeps a replay faithful, and `run` restores the
        block length afterwards.

        A subclass calls this from `initialise`, once `set_up` has run, instead of
        initialising its fields and driving its initial solve.

        """
        with fd.CheckpointFile(self.restart_file, "r") as checkpoint:
            for solution in self.solutions:
                solution.assign(checkpoint.load_function(self.mesh, solution.name()))

            # The file states the keys it holds, so a checkpoint written before an
            # owner stated one resumes without it rather than failing on it
            prefix = f"{_CHECKPOINT_STATE}_"
            state = {
                key.removeprefix(prefix): value
                for key, value in checkpoint.h5pyfile.attrs.items()
                if key.startswith(prefix)
            }

        self.time.assign(state["time"])
        self.time_step.assign(state["time_step"])
        self.step = int(state["step"])
        # A counter already due would write a file at every step, and a counter of
        # `floor` is what a run starting at time zero opens with, which the initial
        # writes that follow this restore, in `__init__`, advance to the first pending
        for event in ("checkpoint", "output"):
            frequency = getattr(self, f"{event}_frequency")
            counter = (
                int(float(self.time) // frequency)
                if isinstance(frequency, float)
                else self.step // frequency
            )
            setattr(self, f"{event}_counter", counter)

        self.iterations = -self.step % self.iterations or self.iterations
        log(
            f"Restart from {self.restart_file} at "
            f"t={float(self.time) / self.time_normalisation:.3f}, step {self.step}, "
            f"dt={float(self.time_step) / self.time_normalisation:.6g}"
        )

        # After the clock, so that an owner reading it here states the resumed time
        for owner in self._checkpoint_owners():
            owner.restore_state(state)

    def run(
        self,
        steady_state: Callable[[], bool] | None = None,
        time_end: float | None = None,
    ) -> None:
        """Runs the simulation to completion, adapting the mesh en route.

        The simulation proceeds in blocks of `iterations` time steps, with the mesh
        adapted to the current fields and the simulation objects rebuilt on the new mesh
        by `set_up` between blocks. It completes either once the simulation time reaches
        `time_end` or once the `steady_state` callable returns True, with both
        conditions checked after each time step. The `before_remesh` and `after_remesh`
        hooks bound the mesh adaptation and the `set_up` that follows it, for subclasses
        to track.

        Near a steady state, mesh adaptation is disabled: once the measure returned by
        `diagnostics` jumps across two consecutive remeshes by more than
        `remesh_jump_limit`, the mesh is frozen, i.e. `remesh_frozen` is set, and only
        `time_loop` is repeated, since remeshing then perturbs the solution by more than
        it changes per time step. A subclass may set `remesh_frozen` to freeze the mesh
        itself, e.g. once a run has reached the state it was meant to reach.

        Note that the simulation terminates on the `exit_status` attribute alone, which
        the base `time_loop` sets once the end condition is met: a subclass overriding
        `time_loop` must likewise set `exit_status` to True once the end condition,
        `exit_loop`, is met, or the simulation will not terminate.

        Args:
          steady_state:
            Callable invoked after each time step; the simulation completes once it
            returns True, i.e. once a steady state is reached.
          time_end:
            Simulation end time; takes precedence over `steady_state`.

        Raises:
          ValueError: neither `steady_state` nor `time_end` is provided.

        """
        if time_end is not None:  # The simulation stops after reaching a certain time

            def exit_loop() -> bool:
                return float(self.time) >= time_end

            self.exit_loop = exit_loop
        elif steady_state is not None:  # The simulation stops if a condition is met
            self.exit_loop = steady_state
        else:
            raise ValueError("One of `steady_state` or `time_end` must be provided.")

        self.exit_status = False
        while True:  # Mesh adaptivity loop
            self.time_loop()  # Run the time loop
            # A restart opens with a shortened block, to line its remeshes up with the
            # run it continues, and the blocks after it are the length the constructor
            self.iterations = self._configured_iterations

            if self.exit_status:  # Exit loop once simulation completes
                break

            # Disable mesh adaptation once the measure jumps across two consecutive
            # remeshes by more than the limit, since remeshing then undoes more
            # convergence than it buys
            if (
                not self.remesh_frozen
                and self.remesh_jump_limit is not None
                and len(self._remesh_jumps) == 2
                and all(jump >= self.remesh_jump_limit for jump in self._remesh_jumps)
            ):
                self.remesh_frozen = True
                log("Near steady state: mesh adaptation disabled")

            if self.remesh_frozen:  # Continue on the current mesh, without adapting it
                continue

            self._measure_pre_remesh = self._measure  # Measure at the block's end
            self.before_remesh()  # Capture what the interpolation smooths away
            self.adapt_mesh()  # Adapt mesh based on current fields
            self._just_remeshed = True  # The next measure follows a remesh
            self.set_up()  # Set simulation objects on the new mesh
            self.after_remesh()  # Adjust what the new mesh changed

    @abc.abstractmethod
    def set_up(self, initial: bool = False) -> None:
        """Sets up the simulation objects on the current mesh.

        This method must define the `solutions` instance attribute, a list of Functions
        holding the solution fields, which are checkpointed under their names;
        subclasses choose the granularity, e.g. a mixed function is checkpointed as a
        single entry.

        It registers its fields with `add_field`, which fills the `fields` dictionary
        the constructor creates, and it defines `solvers`, the list `time_loop` invokes
        per time step, in order. It may also define `tstep_adapt`, an object updating
        the time step, which `time_loop` invokes when present.

        When called with `initial=False`, i.e. after mesh adaptation, this method must
        read the current state from `fields`, whose entries hold the fields interpolated
        onto the new mesh, before clearing the dictionary and registering them anew:
        `transfer_state` performs that read for the functions it is given, and
        `update_field` fills a derived field from the expression it was registered with.

        Objects that cache their per-step results, e.g. `GeodynamicalDiagnostics`, hold
        the fields the cached results were read from, so this method must build them anew
        rather than keep the instances the previous mesh was read with.
        """

    def time_loop(self) -> None:
        r"""Advances the simulation in time over a number of time steps.

        The method is invoked repeatedly by `run` and must return once the end condition
        set by the latter, `exit_loop`, is met or the iteration budget (`iterations`) is
        exhausted; between invocations, the mesh is adapted and `set_up` re-run, unless
        mesh adaptation has been disabled near a steady state.

        Subclasses relying on this implementation must define the `solvers` instance
        attribute, holding the solvers invoked per time step, in order. They may also
        define `tstep_adapt`, an object updating the time step, e.g. G-ADOPT's
        TimestepAdaptor, which is invoked when present.

        Checkpoints and output are written at the frequencies given to the constructor.

        An override must call `record_measure` after every time step to keep the
        near-steady-state freeze of `run` alive, unless `remesh_jump_limit` is None;
        without it, the tracking never learns of the jumps across remeshes.

        """

        def due(event: str) -> bool:
            # Whether a checkpoint or output is due, based on the step count or the
            # simulation time, for int and float frequencies, respectively
            frequency = getattr(self, f"{event}_frequency")
            if isinstance(frequency, int):
                return self.step % frequency == 0
            elif isinstance(frequency, float):
                return float(self.time) >= getattr(self, f"{event}_counter") * frequency
            else:
                raise TypeError(f"'{event}_frequency' must be an int or a float")

        for _ in range(self.iterations):  # Time loop
            log(f"Time loop iteration #{self.step}")

            if hasattr(self, "tstep_adapt"):
                self.tstep_adapt.update_timestep()  # Update time step

            for solver in self.solvers:  # Perform solves
                solver.solve()

            # Increment iteration count and time
            self.step += 1
            self.time.assign(self.time + self.time_step)

            # Write checkpoint and output
            due_events = [event for event in ("checkpoint", "output") if due(event)]
            for event in due_events:
                getattr(self, f"write_{event}")()

            self.record_measure()  # Compute and record the diagnostics
            self.plot_diagnostics()

            if self.exit_loop():  # Exit loop once simulation completes
                self.exit_status = True
                log("Simulation complete")

                # Write checkpoint and output, unless already written this time step
                for event in ("checkpoint", "output"):
                    if event not in due_events:
                        getattr(self, f"write_{event}")()

                break

    def transfer_state(self, *functions: fd.Function) -> None:
        """Assigns the state the mesh adaptation carried into rebuilt functions.

        `set_up` rebuilds the Functions a mesh adaptation retired, so each of them
        starts empty, while `fields` holds the state the adaptation interpolated under
        the name the function carries. This method assigns that state, which the caller
        follows with `fields.clear` before registering the fields anew.

        Args:
          *functions:
            The rebuilt functions, each named after the field it replaces
        """
        for function in functions:
            function.assign(self.fields[function.name()]["field"])

    def update_field(self, name: str) -> None:
        """Fills a derived field from the expression it was registered with.

        A field `add_field` registers with an expression is a diagnostic derived from
        the solution rather than a state the simulation carries, so `set_up` rebuilds it
        empty and this method states its values again, as the metric, the diagnostics,
        and the output each need before reading it. A field registered without an
        expression already holds its own values and is left as it is.

        Args:
          name:
            Name of the field, as registered with `add_field`
        """
        field_specs = self.fields[name]
        if "expr" in field_specs:
            field_specs["field"].interpolate(field_specs["expr"])

    def write_checkpoint(self, initial: bool = False) -> None:
        """Checkpoints the mesh and all solution fields to an HDF5 file.

        Each entry of `solutions` is stored under its name. Subclasses choose the
        granularity: a mixed function is checkpointed as a single entry, and scalar
        fields as individual ones. The state `checkpoint_state` returns goes in
        attributes of the file, prefixed `gadopt_state_`, since a restart needs it and
        the mesh and the solutions do not carry it: the base states the clock, the time
        step, and the step, and the objects it holds that conform to `CheckpointState`
        add whatever else they own. The file is named after `checkpoint_counter`, which
        the method increments.

        Args:
          initial:
            Whether the checkpoint is the initial one, in which case the checkpoint
            directory is recreated.

        """
        if initial and self.comm.rank == 0:
            if self._checkpoint_dir.is_dir():
                rmtree(self._checkpoint_dir)
            self._checkpoint_dir.mkdir(parents=True)

        if initial:
            self.comm.barrier()

        filename = self._checkpoint_dir / f"checkpoint_{self.checkpoint_counter}.h5"
        with fd.CheckpointFile(str(filename), "w") as checkpoint:
            checkpoint.save_mesh(self.mesh)
            for solution in self.solutions:
                checkpoint.save_function(solution, name=solution.name())

            # An attribute is written by every rank, as the entries of the file are, and
            # carries the type of its value, so the step stays an integer
            for name, value in self.checkpoint_state().items():
                checkpoint.set_attr("/", f"{_CHECKPOINT_STATE}_{name}", value)

        self.checkpoint_counter += 1

    def write_output(self, initial: bool = False) -> None:
        """Writes all fields to the VTK time series `output_file` names.

        Each field is scaled, with scalars multiplying the field and callables applied
        to it, and interpolated into its output Function. The simulation time is divided
        by the time normalisation, and `output_counter` counts the writes.

        Args:
          initial:
            Whether the output is the initial one, in which case the VTK file is
            created.

        """
        if initial:
            self._output_file = fd.VTKFile(str(self._output_path), adaptive=True)

        output_fields = []
        for field_specs in self.fields.values():
            scale = field_specs.get("scale", 1.0)
            field_data = field_specs.get("expr", field_specs["field"])

            if callable(scale):
                field_specs["output"].interpolate(scale(field_data))
            else:
                field_specs["output"].interpolate(scale * field_data)

            output_fields.append(field_specs["output"])

        self._output_file.write(
            *output_fields, time=float(self.time) / self.time_normalisation
        )

        self.output_counter += 1
