import resource
from copy import copy
from itertools import pairwise
from time import perf_counter

import matplotlib.pyplot as plt
from mpi4py import MPI

from gadopt import *

# isort: off
import parameters as prms
from field_initialisation import initial_level_sets, initial_temperature
from material_properties import material_heat_production, material_viscosity
from utility import generate_mesh
# isort: on


class AdaptiveSubduction(AdaptiveSimulation):
    def _picard_solve(self) -> None:
        """Warms the initial Stokes solve up with lagged Picard iterations.

        The initial solve starts from a velocity of zero, where every node sits at the
        floor of the strain rate and the creep laws hold the viscosity at its cap, so
        the residual the Newton solve opens with says nothing about where the flow
        concentrates, and the line search spends its iterations finding out. A Picard
        iteration instead solves the Stokes system at the viscosity the previous iterate
        implies, which leaves the system linear in the iterate and globalises from any
        state, and the Newton solve that follows starts from the field the iterations
        leave.

        The first solve takes the reference viscosity: a velocity of zero implies a
        uniform strain rate, so the cap states a uniform viscosity as well, and a solve
        there moves the flow far less than one at the reference does, which leaves the
        iteration with little to carry into the next solve.

        The iterations stop once the velocity moves less than
        `parameters.picard_tolerance` relative to itself, or after
        `parameters.picard_iterations` of them.
        """
        lagged = self.stokes.copy(deepcopy=True)
        lagged.rename("Stokes (Picard)")
        velocity = self.stokes.subfunctions[0]
        lagged_velocity = lagged.subfunctions[0]

        # The viscosity of the lagged iterate replaces that of the solution being solved
        # for, and the switch holds the reference viscosity in place for the first solve
        approximation = copy(self.stokes_solver.approximation)
        rheology = replace(approximation.mu, {self.stokes: lagged})
        switch = Constant(0.0)
        reference = prms.reference_viscosity / prms.viscosity_scale
        approximation.mu = switch * rheology + (1.0 - switch) * reference

        # The lagged viscosity leaves the system linear in the iterate, which one Krylov
        # solve settles, so the solver skips the Newton iteration the preset would drive
        solver = StokesSolver(
            self.stokes,
            approximation,
            self.T,
            dt=self.time_step,
            bcs=self._stokes_bcs,
            solver_parameters="direct",
            solver_parameters_extra={**prms.mumps_options, "snes_type": "ksponly"},
            **self._stokes_nullspace_args,
        )

        solver.solve()  # At the reference viscosity
        switch.assign(1.0)
        lagged.assign(self.stokes)
        for iteration in range(prms.picard_iterations):
            solver.solve()
            change = norm(velocity - lagged_velocity) / norm(velocity)
            log(f"Picard iteration #{iteration}: velocity change {change:.2e}")
            lagged.assign(self.stokes)
            if change < prms.picard_tolerance:
                break

    def _top_boundary_level_set(self) -> list[tuple[float, float]]:
        """Samples the weak-layer level set where it meets the top boundary.

        The level set is read at the vertices of the top boundary, which each rank holds
        for itself, and the profiles gathered from every rank then cover the boundary
        once.

        Returns:
          Pairs of the horizontal coordinate and the level set, sorted by the coordinate
        """
        self._level_set_vertices.interpolate(
            self.psi[prms.materials[1:].index("weak layer")]
        )
        profile = sorted(
            zip(
                self._x.dat.data_ro[self._top_nodes].tolist(),
                self._level_set_vertices.dat.data_ro[self._top_nodes].tolist(),
            )
        )

        return sorted(pair for rank in self.comm.allgather(profile) for pair in rank)

    def _trench(self) -> float | None:
        """Locates the outcrop of the plate interface on the top boundary.

        The interface outcrops where the level set of the weak layer falls through 0.5
        on the top boundary, which it does at several places: the phase covers the
        incoming plate, so it also crosses in the far field, and close to the trench the
        free surface dips below the band the interface bounds, burying it for tens of
        kilometres before it returns as a narrow tongue. The trench is the crossing that
        ends the longest stretch of the boundary the phase holds, which tells it apart
        from the others at any time of a run.

        The level set is sampled at the vertices of the top boundary, so the crossing
        sits the fraction of the way between two of them that their values put it.

        Returns:
          The horizontal coordinate of the trench, in the units of `domain_dims`, or
          `None` when the run carries no weak layer, or the phase never leaves the top
          boundary
        """
        if "weak layer" not in prms.materials:
            return None

        # The stretch the phase holds, then the crossing that ends it: the longest of
        # them ends at the trench, a window in the far field ending a shorter one
        profile = self._top_boundary_level_set()
        run_start = profile[0][0]
        longest, crossing = 0.0, None
        for (x_left, value_left), (x_right, value_right) in pairwise(profile):
            if value_left > 0.5 >= value_right:
                fraction = (0.5 - value_left) / (value_right - value_left)
                ended = x_left + fraction * (x_right - x_left)
                if ended - run_start > longest:
                    longest, crossing = ended - run_start, ended
            elif value_left <= 0.5 < value_right:
                run_start = x_right

        return crossing

    def diagnostics(self, initial: bool = False) -> None:
        """Logs the state of the simulation.

        The frame writes two lines. The first reports, in the order it prints them:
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
        - The trench position in km with its retreat from the first frame, positive
          oceanward, when the run carries a weak layer.
        - The drift of the phase volumes from the ones the run started from, which
          states whether the level sets conserve them.
        - The cell count, then the peak memory of one rank and of the job, in GB.

        The second line gives the volume fraction of each material phase, then its mean
        velocity in m/yr.

        A phase is the integral of its indicator at the quadrature of the diagnostics,
        so a phase thinner than a cell is carried by that quadrature rather than
        resolved, and the trench is resolved to the spacing of the boundary vertices.
        The peak memory is the resident set of the heaviest rank, a high-water mark that
        never falls, so a scheduler charging the job for the sum over its ranks reports
        more. The reductions are those of `GeodynamicalDiagnostics`, which caches them
        until the fields they read change. Nothing is returned, so the base class tracks
        no measure of the change and never freezes adaptation near a steady state.

        Args:
          initial:
            Whether these are the initial diagnostics, in which case the reference
            material volumes and trench position are recorded rather than compared
            against
        """
        now = perf_counter()
        wall_time = now - getattr(self, "_wall_clock", now)
        self._wall_clock = now

        # The adaptor limits its step to the output frequency when that is a duration,
        # so the ratio states whether the CFL condition or that ceiling sets the pace
        time_step = float(self.time_step) / prms.myr_to_seconds * 1e3
        if isinstance(self.output_frequency, float):
            pace = (
                f"dt={time_step:.1f} kyr "
                f"({float(self.time_step) / self.output_frequency:.2f} of cap)"
            )
        else:
            pace = f"dt={time_step:.1f} kyr"
        pace = f"{'setup' if initial else 'step'} {wall_time:.1f} s | {pace}"

        self.update_field("Viscosity")
        viscosity = self.fields["Viscosity"]
        temperature_min, temperature_max = self.diag.T_min(), self.diag.T_max()
        viscosity_min = self.diag.min(viscosity["field"])
        viscosity_max = self.diag.max(viscosity["field"])

        if prms.free_surface:
            # The free surface is solved on the top boundary alone, and the interior of
            # its field keeps the zero it started from, so the range is the
            # boundary's
            surface_min, surface_max = self.diag.eta_min(), self.diag.eta_max()
            surface_scale = prms.scales["Free surface"]
            surface = (
                f" | free surface=[{surface_min * surface_scale:.1f}, "
                f"{surface_max * surface_scale:.1f}] m"
            )
        else:
            surface = ""

        volumes, mean_speeds = {}, {}
        for material, indicator in self._indicators.items():
            volumes[material] = self.diag.integral(indicator)
            carried = self.diag.integral(indicator * self._speed)
            mean_speeds[material] = (
                carried / volumes[material] if volumes[material] else 0
            )

        # The indicators partition the domain, so their sum is its measure
        domain = sum(volumes.values())
        if initial:
            self._reference_volumes = volumes
            drift = 0.0
        else:
            drift = max(
                abs(volumes[material] - reference) / domain
                for material, reference in self._reference_volumes.items()
            )

        trench = self._trench()
        if trench is None:
            trench_text = ""
        else:
            if initial or not hasattr(self, "_reference_trench"):
                self._reference_trench = trench
            kilometres = prms.distance_scale / 1e3
            trench_position = trench * kilometres
            self._trench_times.append(float(self.time) / self.time_normalisation)
            self._trench_positions.append(trench_position)
            trench_text = (
                f" | trench={trench_position:.0f} km "
                f"(retreat "
                f"{(self._reference_trench * kilometres - trench_position):+.1f} km)"
            )

        metres_per_year = prms.distance_scale * prms.myr_to_seconds / 1e6

        # `ru_maxrss` is the resident high-water mark of one process, in kilobytes,
        # while a scheduler accounts the job for the sum over its ranks
        memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rank_memory = self.comm.allreduce(memory, MPI.MAX) / 1e6
        job_memory = self.comm.allreduce(memory, MPI.SUM) / 1e6
        cells = self.comm.allreduce(self.mesh.cell_set.size, MPI.SUM)

        log(
            f"t={float(self.time) / self.time_normalisation:.2f} Myr | {pace} | "
            f"u_max={self.diag.max(self._speed) * metres_per_year:.2e} m/yr | "
            f"u_rms={self.diag.u_rms() * metres_per_year:.2e} m/yr | "
            f"eta=[{viscosity_min * prms.viscosity_scale:.2e}, "
            f"{viscosity_max * prms.viscosity_scale:.2e}] Pa s | "
            f"T=[{temperature_min:.3f}, {temperature_max:.3f}]"
            f"{surface}{trench_text} | volumes drift={drift:.1e} | "
            f"cells={cells} | peak RSS {rank_memory:.1f} GB/rank, "
            f"{job_memory:.1f} GB/job"
        )
        log(
            " | ".join(
                f"{material}: {volumes[material] / domain:.3f} vol, "
                f"{mean_speeds[material] * metres_per_year:.2e} m/yr"
                for material in prms.materials
            )
        )

    def initialise(self) -> None:
        # The first frame reports the setup and the initial solve as one span of wall
        # time, so the clock starts before the solvers are built
        self._wall_clock = perf_counter()
        # The trench that `diagnostics` records at each frame, in Myr and kilometres,
        # for `plot_diagnostics`
        self._trench_times, self._trench_positions = [], []

        # Set up solvers
        self.set_up(initial=True)
        if self.restart_file is not None:
            # The checkpoint holds every field, so there is nothing to initialise and no
            # initial solve to run: the first step warms up from the state it carries
            self.restore()

            return

        # Initialise transported fields (temperature and level set)
        initial_temperature(
            self.T,
            overriding_plate=prms.overriding_plate,
            smoothing_params={
                "wavelength": prms.smoothing_wavelength,
                "bcs": self._temp_bcs,
            },
        )
        initial_level_sets(self.psi)
        # Initialise Stokes fields (velocity, pressure, and free-surface height), the
        # lagged iterations placing the flow the Newton solve starts from
        log("Initial Stokes solve")
        if prms.picard_iterations:
            self._picard_solve()

        self.stokes_solver.solve()

    def plot_diagnostics(self) -> None:
        """Plots the trench position and its retreat against time.

        `diagnostics` records the trench at every frame, in Myr and kilometres, and this
        method draws those records as a position and a retreat from the first frame. The
        lines follow the records every step, while the figure is written only when the
        simulation writes an output: rendering it costs a few diagnostics frames, and
        the file then sits beside `output.pvd` rather than being rewritten at every
        step.

        Only the first rank draws and writes anything: the records the figure draws are
        gathered on every rank, in `diagnostics`, while the figure belongs to the first
        rank alone. Matplotlib builds its font cache as it is imported, which firedrake
        does on every rank before this method runs, so the warnings the ranks print when
        they race for the lock of that cache are cured by the job script rather than
        here: importing matplotlib once before `mpiexec` leaves every rank a cache to
        read, and none to write.
        """
        if self.comm.rank != 0:
            return

        if not self._trench_positions:
            return

        retreats = [
            position - self._trench_positions[0] for position in self._trench_positions
        ]
        if not hasattr(self, "_trench_axes"):
            figure, axes = plt.subplots(
                2, 1, sharex=True, figsize=(5, 4), layout="constrained"
            )
            (self._trench_line,) = axes[0].plot([], [], color="C0")
            (self._retreat_line,) = axes[1].plot([], [], color="C1")
            axes[0].set_ylabel("Trench position (km)")
            # The retreat reads from the first frame, which the label states on a
            # second line: the axis is shorter than the phrase is wide, so one line
            # would reach past the axis and over the label of the one above it
            axes[1].set_ylabel("Retreat (km)\nfrom the first frame")
            axes[1].set_xlabel("Time (Myr)")
            self._trench_figure, self._trench_axes = figure, axes

        self._trench_line.set_data(self._trench_times, self._trench_positions)
        self._retreat_line.set_data(self._trench_times, retreats)

        if self.output_counter == getattr(self, "_plotted_output_counter", None):
            return

        self._plotted_output_counter = self.output_counter
        for axis in self._trench_axes:
            axis.relim()
            axis.autoscale_view()
        self._trench_figure.savefig("trench.png", dpi=100)

    def set_up(self, initial: bool = False) -> None:
        # Mesh
        self.mesh.cartesian = True
        self.boundary = get_boundary_ids(self.mesh)

        # Function spaces
        V = VectorFunctionSpace(self.mesh, "CG", 2)
        W = FunctionSpace(self.mesh, "CG", 1)
        if prms.free_surface:
            Z = MixedFunctionSpace([V, W, W])
        else:
            Z = MixedFunctionSpace([V, W])
        Q = FunctionSpace(self.mesh, "DG", 2)
        K = FunctionSpace(self.mesh, "DG", 2)

        # Functions
        self.stokes = Function(Z, name="Stokes")
        self.stokes.subfunctions[0].rename("Velocity")
        self.stokes.subfunctions[1].rename("Pressure")
        if prms.free_surface:
            self.stokes.subfunctions[2].rename("Free surface")
        u = split(self.stokes)[0]
        self.T = Function(Q, name="Temperature")
        self.psi = [
            Function(K, name=f"Level set ({material})")
            for material in prms.materials[1:]
        ]

        # The Stokes function is checkpointed as a single mixed entry
        self.solutions = [self.stokes, self.T, *self.psi]
        # The state carried across mesh adaptation and written as output
        state_fields = [*self.stokes.subfunctions, self.T, *self.psi]

        if not initial:
            self.transfer_state(*state_fields)
            self.fields.clear()

        for field in state_fields:
            self.add_field(field.name(), field, scale=prms.scales[field.name()])

        # Material fields: the rheological diagnostics of each phase, then its
        # radiogenic heating, which the crust carries over the length `d` from `rho_H0`
        # at the surface while the lithosphere and the mantle carry none of it. Every
        # stage takes `parameters.partition`, the Picard warm-up of the initial solve
        # being what covers the velocity of zero it starts from, where every node sits
        # at the floor of the strain rate and globalises less easily
        formulation = prms.partition
        log(f"Viscosity partition: {formulation}")
        mu_material, rheol_expr = material_viscosity(
            u, self.T, self.psi, formulation=formulation
        )
        for field_name, expr in rheol_expr.items():
            field = Function(W, name=field_name)
            self.add_field(field_name, field, expr, prms.scales[field_name])

        radiogenic_heating_name = "Radiogenic heating"
        radiogenic_heating = material_heat_production(self.mesh, self.psi)
        self.add_field(
            radiogenic_heating_name,
            Function(W, name=radiogenic_heating_name),
            radiogenic_heating,
            prms.scales[radiogenic_heating_name],
        )

        # Boundary conditions
        self._temp_bcs = {
            self.boundary.bottom: {"T": prms.temperature_scaling(prms.T_pot)},
            self.boundary.top: {"T": prms.temperature_scaling(prms.T_surf)},
        }
        stokes_bcs = {
            self.boundary.bottom: {"uy": 0.0},
            self.boundary.left: {"ux": 0.0},
            self.boundary.right: {"ux": 0.0},
        }

        if prms.dimensionless:
            RaB_material = material_field(
                self.psi,
                [prms.Ra * prms.B[material] for material in prms.materials],
                interface="arithmetic",
            )
            RaB_name = "Rayleigh number (compositional)"
            self.add_field(
                RaB_name,
                Function(W, name=RaB_name),
                RaB_material,
                prms.scales[RaB_name],
            )

            approximation_params = {
                "alpha": 1.0,
                "g": 1.0,
                "H": radiogenic_heating,
                "kappa": 1.0,
                "mu": mu_material,
                "Ra": prms.Ra,
                "RaB": RaB_material,
                "rho": 1.0,
                "delta_rho": 1.0,
                "T0": 0.0,
            }

            if prms.free_surface:
                RaFS = prms.Ra * prms.BFS
                stokes_bcs[self.boundary.top] = {
                    "free_surface": {
                        "RaFS": RaFS,
                        "exact_normal": True,
                        "auto_volume_multiplier": True,
                    }
                }
            else:
                stokes_bcs[self.boundary.top] = {"uy": 0.0}
        else:
            delta_rho_material = material_field(
                self.psi,
                [prms.delta_rho[material] for material in prms.materials],
                interface="arithmetic",
            )
            rho_material = (prms.rho["mantle"] + delta_rho_material) * (
                1.0 - prms.alpha * (self.T - prms.T_surf)
            )
            rho_name = "Density"
            self.add_field(
                rho_name,
                Function(W, name=rho_name),
                rho_material,
                prms.scales[rho_name],
            )

            approximation_params = {
                "alpha": prms.alpha,
                "g": prms.g,
                # `BoussinesqApproximation` solves the kinematic energy equation, its
                # `rhocp()` being 1, and multiplies the source by its `rho`, so the
                # volumetric production is divided by `rho * cp` and again by `rho`
                "H": radiogenic_heating / prms.rho["mantle"] ** 2 / prms.cp,
                "kappa": prms.kappa,
                "mu": mu_material,
                "Ra": 1.0,
                "RaB": 1.0,
                "rho": prms.rho["mantle"],
                "delta_rho": delta_rho_material,
                "T0": prms.T_surf,
            }

            if prms.free_surface:
                stokes_bcs[self.boundary.top] = {
                    "free_surface": {
                        "delta_rho_fs": prms.rho["mantle"] - prms.rho_water,
                        "exact_normal": True,
                        "auto_volume_multiplier": True,
                    }
                }
            else:
                stokes_bcs[self.boundary.top] = {"uy": 0.0}

        if prms.free_surface:
            nullspace_args = {}
        else:
            stokes_nullspace = create_stokes_nullspace(Z)
            nullspace_args = {
                "nullspace": stokes_nullspace,
                "transpose_nullspace": stokes_nullspace,
            }

        # The Picard stage of the initial solve builds a Stokes solver of its own
        self._stokes_bcs = stokes_bcs
        self._stokes_nullspace_args = nullspace_args

        # Adaptive time stepping
        self.tstep_adapt = TimestepAdaptor(
            self.time_step,
            u,
            V,
            target_cfl=0.6 * prms.subcycles,
            maximum_timestep=self.output_frequency,
        )

        # Solvers
        approximation = BoussinesqApproximation(**approximation_params)

        self.stokes_solver = StokesSolver(
            self.stokes,
            approximation,
            self.T,
            dt=self.time_step,
            bcs=stokes_bcs,
            solver_parameters="direct",
            solver_parameters_extra={
                **prms.mumps_options,
                "snes_linesearch_type": "bisection",
                "snes_max_it": 300,
                "snes_rtol": 1e-5,
            },
            **nullspace_args,
        )

        self.energy_solver = EnergySolver(
            self.T,
            u,
            approximation,
            self.time_step,
            ImplicitMidpoint,
            bcs=self._temp_bcs,
            solver_parameters_extra=prms.mumps_options,
        )

        epsilon = interface_thickness(K, min_cell_edge_length=True)
        adv_kwargs = {"u": u, "timestep": self.time_step, "subcycles": prms.subcycles}
        reini_kwargs = {"epsilon": epsilon, "frequency": 3}
        self.level_set_solvers = [
            LevelSetSolver(
                psi,
                adv_kwargs=adv_kwargs,
                reini_kwargs=reini_kwargs,
                solver_parameters_extra={"grad": prms.mumps_options},
            )
            for psi in self.psi
        ]

        self.solvers = [*self.level_set_solvers, self.energy_solver, self.stokes_solver]

        # Diagnostics: the framework's geodynamical object owns the reductions and the
        # boundary measures, and the expressions below are built once, so that the cache
        # it keeps per step sees the same objects every time
        self.diag = GeodynamicalDiagnostics(
            self.stokes, self.T, top_id=self.boundary.top
        )
        self.diag.register_functions(
            viscosity=self.fields["Viscosity"]["field"],
            **{f"level_set_{index}": psi for index, psi in enumerate(self.psi)},
        )
        # An expression from `split` carries the whole mixed function as its terminal,
        # which the diagnostics do not hold, hence the registered subfunction
        self._speed = sqrt(inner(self.diag.u, self.diag.u))
        # The level set reaches the top boundary through this vertex field, `x` is the
        # coordinate the trench position is read at, and the vertices themselves are the
        # nodes of a boundary condition on that field
        self._level_set_vertices = Function(W, name="Level set (vertex)")
        self._x = Function(W, name="x")
        self._x.interpolate(SpatialCoordinate(self.mesh)[0])
        # The nodes of a boundary condition on the top boundary are its vertices, and
        # the local size of the space excludes the ghosts among them
        self._top_nodes = [
            node
            for node in DirichletBC(W, 0.0, self.boundary.top).nodes
            if node < W.dof_dset.size
        ]
        # The material indicators nest the level sets the way `material_field` nests
        # them: the last phase claims its region first, each earlier phase claims what
        # the later ones leave, and the background phase is what none of them claims
        self._indicators = {}
        unclaimed = 1.0
        for material, psi in reversed(list(zip(prms.materials[1:], self.psi))):
            inside = conditional(psi > 0.5, 1.0, 0.0)
            self._indicators[material] = inside * unclaimed
            unclaimed = unclaimed * (1.0 - inside)
        self._indicators[prms.materials[0]] = unclaimed


def build_simulation(
    simulation: type[AdaptiveSimulation] = AdaptiveSubduction,
) -> AdaptiveSimulation:
    """Builds the mesh the parameters describe and the simulation on it.

    The debug module of the case subclasses `AdaptiveSubduction` and passes its class
    here, so that the mesh generation and the constructor arguments are stated once.

    Args:
      simulation:
        The simulation class to instantiate, the case's own by default

    Returns:
      The simulation, ready to run
    """
    mesh = None  # A restart reads the mesh from its checkpoint instead
    if prms.restart is None:
        match prms.mesh_generation:  # Mesh generation
            case "firedrake":
                mesh = RectangleMesh(
                    *prms.mesh_elements, *prms.domain_dims, quadrilateral=False
                )
            case "gmsh":
                if MPI.COMM_WORLD.rank == 0:
                    generate_mesh(prms.domain_dims, prms.mesh_layers)

                MPI.COMM_WORLD.barrier()

                mesh = Mesh("mesh.msh")

    return simulation(
        mesh=mesh,
        metric_fields=prms.metric_fields,
        metric_parameters=prms.metric_parameters,
        time_step=prms.time_step,
        adapt_calls=prms.adapt_calls,
        initial_adapt_loops=prms.initial_adapt_loops,
        iterations=prms.iterations,
        checkpoint_frequency=prms.checkpoint_frequency,
        output_frequency=prms.output_frequency,
        time_normalisation=prms.myr_to_seconds,
        restart=prms.restart,
    )


if __name__ == "__main__":
    build_simulation().run(time_end=prms.time_end)
