from copy import copy
from time import perf_counter

from mpi4py import MPI

from gadopt import *
from gadopt.templates import AdaptiveSimulation

# isort: off
import parameters as prms
from diagnostics import SubductionDiagnostics
from field_initialisation import initial_level_sets, initial_temperature
from material_properties import material_heat_production, material_viscosity
from rheology import report_partition
from utility import generate_mesh
# isort: on


class AdaptiveSubduction(AdaptiveSimulation):
    """Runs the subduction case on the mesh the metric adapts to its fields.

    The case states its physics in `set_up`, which the framework runs again on every
    mesh, and reports its frames through `diagnostics.SubductionDiagnostics`, which
    survives the adaptations that rebuild the fields it reads.
    """

    # The records and the figure survive the adaptations, and the clock the frames
    # report against starts before the first `set_up` builds the solvers
    _diagnostics = None
    _setup_started = None
    _partitions = None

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

        The first solve takes the reference viscosity rather than the cap. A velocity of
        zero implies a uniform strain rate, so the creep laws state a uniform viscosity
        there, the uniform cap of every phase, and a solve at that viscosity moves the
        flow far less than one at the reference does, which would leave the iteration
        with little to carry into the next solve.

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

    def diagnostics(self, initial: bool = False) -> None:
        """Logs the state of the simulation.

        The frame, and what each of its two lines reports, is stated by
        `diagnostics.SubductionDiagnostics.record`, which this method hands the rank's
        logger, and the partition of the strain rate warns of the nodes it left
        unsettled through `rheology.report_partition`. Nothing is returned, so the base
        class tracks no measure of the change and never freezes adaptation near a steady
        state.

        Args:
          initial:
            Whether these are the initial diagnostics, which the frame states as `setup`
            rather than as `step`; the references the retreat and the drift are measured
            from are recorded whenever none is held
        """
        for line in self._diagnostics.record(initial=initial):
            log(line)

        report_partition(self._partitions)

    def initialise(self) -> None:
        # The first frame reports the setup and the initial solve as one span of wall
        # time, so the clock starts before the solvers are built
        self._setup_started = perf_counter()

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
        """Writes the trench figure, which the first rank alone draws.

        `diagnostics.SubductionDiagnostics.plot` states what the figure carries, and why
        it is written only on a step that writes an output.
        """
        self._diagnostics.plot()

    def set_up(self, initial: bool = False) -> None:
        # Mesh
        self.mesh.cartesian = True
        self.boundary = get_boundary_ids(self.mesh)

        # Function spaces
        V = VectorFunctionSpace(self.mesh, "CG", 2)
        W = FunctionSpace(self.mesh, "CG", 1)
        W_DG0 = FunctionSpace(self.mesh, "DG", 0)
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
        # at the surface while the lithosphere and the mantle carry none of it. The
        # partition of the strain rate is the Newton solve of the stress the mechanisms
        # of a phase share, and the Picard warm-up of the initial solve is what covers
        # the velocity of zero it starts from, where every node sits at the floor of the
        # strain rate and globalises less easily
        # The mask of every partition, which `report_partition` measures once the step
        # that used it states it
        self._partitions = {}
        mu_material, rheol_expr = material_viscosity(
            u, self.T, self.psi, settled=self._partitions
        )
        for field_name, expr in rheol_expr.items():
            space = W_DG0 if field_name in prms.discrete_fields else W
            field = Function(space, name=field_name)
            # A tag is a category, and an average of one names no mechanism, so a
            # discrete field states the tag of a cell. The continuous rheology is
            # interpolated instead: the average a projection takes of the cells around a
            # point undershoots below their range, which a viscosity cannot be and which
            # a logarithm cannot take
            self.add_field(field_name, field, expr, prms.scales[field_name])

        # The viscosity the cell holds, beside the mechanism it holds it for, since the
        # tag is a category and a cell states one. The continuous field reads the
        # expression at the nodes it shares with its neighbours, so a cell the bounds
        # leave inside their range reads their bound where it meets a cell they clip,
        # and no tag of that cell names the bound
        cell_viscosity_name = "Viscosity (cell)"
        self.add_field(
            cell_viscosity_name,
            Function(W_DG0, name=cell_viscosity_name),
            rheol_expr["Viscosity"],
            prms.scales["Viscosity"],
        )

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
            # The medium above the surface enters the free-surface condition as the
            # buoyancy of its density contrast in dimensionless units, and as the
            # contrast itself in dimensional ones. The phase that reaches the surface
            # states that medium, so the ocean loads the plates it covers while the
            # continent stands in air, which makes the buoyancy a field along the
            # surface rather than one exterior density. A prescribed normal velocity
            # states no nullspace, the surface being held in place
            surface_buoyancy = (
                [prms.Ra * prms.BFS[material] for material in prms.materials]
                if prms.dimensionless
                else [prms.delta_rho_fs[material] for material in prms.materials]
            )
            surface_buoyancy_name = "RaFS" if prms.dimensionless else "delta_rho_fs"
            stokes_bcs[self.boundary.top] = {
                "free_surface": {
                    surface_buoyancy_name: material_field(
                        self.psi, surface_buoyancy, interface="arithmetic"
                    ),
                    "exact_normal": True,
                    "auto_volume_multiplier": True,
                }
            }
            nullspace_args = {}
        else:
            stokes_bcs[self.boundary.top] = {"uy": 0.0}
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
        reini_kwargs = {"epsilon": epsilon, **prms.reinitialisation}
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

        # Diagnostics: the geodynamical object, the boundary sampler, and the
        # material indicators hold functions on this mesh, so each adaptation builds
        # them again, while the records and the figure survive it
        if self._diagnostics is None:
            self._diagnostics = SubductionDiagnostics(self, started=self._setup_started)
        self._diagnostics.rebuild(W)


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
        match prms.mesh_generation:
            case "firedrake":
                mesh = RectangleMesh(
                    *prms.mesh_elements, *prms.domain_dims, quadrilateral=False
                )
            case "gmsh":
                # Gmsh writes the mesh on the root, which `Mesh` then reads on every
                # rank, so the ranks wait for the file to be complete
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
