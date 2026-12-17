# Subduction case: status and open questions

An oceanic plate with a weak layer at its surface subducts beneath an overriding plate
that states a continent, `parameters.overriding_plate` at 20 Myr, with
temperature-dependent creep, plasticity, phase level sets, and an adaptively refined
mesh. The continental geotherm passes to the ocean of `age_overriding` over
`overriding_plate_taper_width` at the edge of the crustal and lithospheric phases, which
`overriding_plate_margin` places; the run states a margin of zero, so those boxes still
span the trench to the right boundary, which Open states. `adaptive_subduction.py` is the
case, `adaptive_subduction_debug.py` adds a memory probe to it, and the remaining modules
hold its parameters, initial fields, rheology, mesh, frame report, and trench estimators.
It is a research example rather than a regression test.

`production_new/` completed 50.03 Myr in 19 h 04 m and 3 968 SU on Gadi, at 126 to 164
thousand cells and 181.7 GB, with no non-finite value in any frame;
`production_new_restart/` resumed its checkpoint 25 and reached 60.01 Myr in 1 h 26 m
and 298 SU.

## Configuration

- Domain 8 x 2.9 Mm from a gmsh mesh of three vertical layers, dimensionless by default;
  the plates are 100 and 20 Myr old.
- Five phases: mantle, weak layer (6 km), upper crust (25 km), lower crust (40 km),
  lithosphere (150 km).
- Creep: diffusion, dislocation, and Peierls per phase, partitioned by a Newton solve of
  the stress they share; geometric yield at 0.25 in the mantle, 0.15 in the lithosphere,
  0.10 in both crusts, and 0.015 in the weak layer; viscosity bounded to 1e18 - 1e25
  Pa s, one pair for every phase; mechanism tags on a discontinuous space of degree zero.
- The lower mantle states one set of creep laws for every phase, keyed by mechanism,
  which the run evaluates once and the level sets do not enter.
- Initial solve at the reference viscosity, then up to twenty Picard iterations at 1e-2
  relative velocity change, then Newton.
- Stokes `direct` with a `bisection` line search, 300 iterations and `rtol` 1e-5; energy
  through Irksome at `ImplicitMidpoint`; level-set advection every step and
  reinitialisation every third, on `parameswaran` with a projected gradient; CFL 0.6
  under a 0.4 Myr ceiling.
- Adaptation every 16 steps at a `target_complexity` of 200 000, driven by the level
  sets, the strain rate in log, the temperature, the velocity, and the viscosity;
  checkpoint every 2 Myr and output every 0.4 Myr.

## How to run

`production_new/` carries the modules and the `job.sh` that starts a 24 h job of 104
cores from `parameters.restart`. Each job must copy the newest checkpoint out of
`checkpoints/`, which a run recreates, into `restart/`, and point `parameters.restart`
at the copy. Set `ulimit -c 0`, since a crash at 2.6 GB/rank writes about 270 GB of
core. Output runs at 0.55 GB per Myr, so 50 Myr is about 28 GB of frames beside 3 GB of
checkpoints, `output_frequency` being the knob.

## In progress

- Solver at the production size — still `solver_parameters="direct"`. The factorisation
  used 161 to 166 GB at 218k cells and 181.7 GB over the 50 Myr run, so memory is not
  the gate on Gadi, while the local 24 GB confines development to about 15k cells. An
  iterative solver with a preconditioner built for the viscosity contrast buys both back.
- Memory, the figure a frame reports — the sum of the per-rank `ru_maxrss` high-water
  marks, which cannot fall, so each remesh that redistributes the work lifts it for good,
  and which runs above the footprint the ranks hold at once: 201.7 GB against the 162.4
  PBS reports over the 21.6 Myr of `continent/`, and 209 against the 116 GB the ranks hold
  at the last remesh of `memory/io`. Neither states a step that raised the heaviest rank
  above what it already held: `memory/` climbs from 1.67 to 2.01 GB/rank as the count
  rises to 205k cells and stays at 2.01 where the count falls back to 172k, and
  `continent/` climbs from 2.0 to 2.9 GB/rank as the count rises to 210k and then holds
  2.9 as it falls back to 156k.

## Open

- Continent not reaching the boundary — `overriding_plate_margin` ends the crustal and
  lithospheric boxes short of the right boundary, and the geotherm reaches the ocean over
  `overriding_plate_taper_width` at that edge, but the run states a margin of zero, so
  the boxes still span the trench to the right boundary.
- Subduction starting angle — the slab leaves the trench flat and reaches
  `slab_tip_angle` only at its tip, because `ann_centre` sits `ann_outer_radius` below
  the top boundary and the slab is tangent to it there. That tangency also lets the weak
  layer graze the surface for tens of kilometres landward of the trench. Starting the
  slab at a dip removes both.
- Friction coefficient — 0.25, 0.20, 0.15, and 0.10 measured at 0.107, 0.108, 0.119, and
  0.295 m/yr of `u_max`, with yielding rising from 3.0 to 4.3 %. The case now states
  0.25, 0.15, 0.10, 0.10, and 0.015 across the mantle, lithosphere, upper crust, lower
  crust, and weak layer, so the sweep is worth repeating against those.
- Weak-layer rheology — `act_nrg` and `surf_strength` are the mantle's and only
  `friction_coeff` differs; the cap no longer binds, so weakening it is measurable.
- Plate age — 100 Myr is the single age; a sweep over 20 to 100 Myr tests that the setup
  subducts across the range.
- Pressure in the rheology — `lith_pres` uses the mantle density in every phase.
- Anelastic liquid approximation — with Boussinesq the adiabat the rheology sees is
  inconsistent with the equations.
- `crustal_phases` without crustal materials — the geotherm carries crustal heating the
  energy equation does not see when the crust is trimmed.
- NaN at the annulus centre — `acos((ann_outer_radius - depth) / dist_ann_centre)` is 0/0
  where the distance vanishes, masked only by the trench.
- Dimensional branch — `dimensionless = False` has never been run, and `H` relies on the
  scales collapsing to 1.0.
- Regression tests — the geotherm, `H` against its analytic profile, level-set coverage,
  viscosity bounds, mechanism tags, the immutability of `smoothing_params`, and the
  gradient solver's parameters were verified in throwaway scripts and belong in a test.
- Weak layer against the mesh — at 6 km it is thinner than any cell, 20 km at the
  production size, so its volume is a quadrature artefact: 4.8e-4 from the degree-4
  measure against 0 from the default one. The drift the log reports for that phase
  measures the interface's sub-cell position, not conservation.
- Environment — `animate` stays on `release` and its Cython extension must be rebuilt
  whenever PETSc is rebuilt.

## Reinitialisation

Two formulations share `LevelSetSolver`. `parameswaran` integrates Eq. 17 of
Parameswaran and Mandal (2023) as a reaction, `0.02` of pseudo-time in one step, on any
mesh. `scls_dg` integrates Eqs 19 and 21 of Shervani-Tabar and Vasilyev (2018) as one
conservation law across the faces of a discontinuous space on simplex cells, with `sip`
diffusion at any degree or `ddg` from two, and one of four compressive fluxes. The first
holds a profile through the strain that flattens the second, at the cost of the area it
drifts; the second conserves to rounding and needs the interface resolved by more than a
cell.

| Case | Reaction | Flux form |
| --- | --- | --- |
| Circle, 48 by 48, `epsilon = h` | 41.17 % of L1 | 47.8 to 49.2 % |
| Square, 48 by 48, `epsilon = h` | 28.42 % | 16.5 to 18.6 % |
| Vortex, one period, adapted | 15.00 % | 75.5 to 84.3 % |
| Disk, one period, adapted | 1.079 % | unmeasured |
| Rayleigh-Taylor, adapted | stable to t 400 | stable to t 120 |

The reaction form loses 1.24 % of the circle and gains 2.21 % of the square, 1.15 % of
the vortex and 0.036 % of the disk; the flux forms hold the uniform shapes to rounding
and the vortex to -0.2 to -0.6 %, which is the transport's share.

`production_new/` states the net drift of a run, the shares of the reinitialisation, the
transport, and the remeshing being inseparable: over frames 0 to 101, that is 40.4 Myr,
the weak layer gains 6.7 % of its area, 0.00314 to 0.00335 of the domain, where the upper
crust loses 1.5 %, the lower crust 1.1 %, and the lithosphere 0.4 %; the four fields
leave [0, 1], from -0.57 to 1.58.

Three defects closed on the way, each superseding numbers recorded before it. The facet
averages read `avg(dot(flux, n))` over an unrestricted `FacetNormal`, so a smooth flux
cancels and the interior penalty was penalty-only; `_average_along_normal` states the
average with one normal, in seven places. The pseudo-step followed the thickness alone,
so an adapted mesh took a step past what the explicit diffusion admits; it is now
`min(0.05 epsilon, h^2 / (8 kappa epsilon))` and restated from the mesh whenever
`set_up_solvers` runs. The compressive direction was stated once per call; it now
follows the field each step starts from.

The limiter binds the level set alone, where the transport and every pseudo-step leave
it. It buys the meaning of the shares `material_field` reads: a node at -0.57 hands that
share to the background and one at 1.58 compresses every share by 1/1.58. It cannot
bound the temperature, which it never reads, nor remove drift that has reached a cell
mean. Its cost is nothing where the transport resolves the interface and 8.8 points of
L1 on the vortex, where it does not.

The ratio of the thickness to the cell governs what the flux form costs.
`interface_thickness` states `0.35 h` to keep materials immiscible, and both benches
favour the flux form there. The vortex prefers the thinner at the cell, 14.86 % against
32.65 %, where `2 h` states 61.96 %. Lowering `h_min` cannot raise the ratio while the
thickness follows the mesh; `scale` states it directly. Sweeps follow
`14.4 (epsilon / h)^2` at degree one and the advection steps the inverse of the cell, so
a ratio of four costs about sixty-four times one of ratio one: the vortex states
twenty-five steps in thirteen minutes at two, seven hours for a period.

The flux form was unstable, and the pseudo-step was why. It read `mesh.cell_sizes`, the
diameter of a cell, where the inverse inequality reads its width, which the diameter
overstates by the square root of two on the right triangles of a structured mesh and the
squared length by four. A band of `epsilon = h` therefore overflowed within ten calls of
a reinitialisation, while `0.35 h` held, and the instability survived every compressive
flux and the removal of the compression, so what diverged was the diffusion and the
interior penalty. The step is now stated from the width, and `kappa` is six times
`(k + 1)(k + 2)`, twice the value the module carried. The cost follows the bound:
`28.8 (epsilon / h)^2` sweeps per call at degree two, so `0.35 h` costs two where it cost
one and a thickness at the cell costs fifteen.

| Case, thickness | Reaction | Flux form | Best flux form |
| --- | --- | --- | --- |
| Vortex, `0.35 h` | 18.22 % | 14.86 % | 14.86 % |
| Vortex, `h` | 29.68 % | 32.65 % | 32.65 % |
| Disk, `0.35 h` | 8.37 % | 7.35 % | 7.35 % |
| Disk, `h` | 3.45 % | 7.32 % | 3.00 % |

The bench is a uniform 64 by 64 mesh, a level set of degree one, a Courant number of 0.5,
a reinitialisation at every step, and the relative L1 over one period. The flux form
holds the area to rounding in all four rows, where the reaction form drifts from 0.61 to
1.47 %. At `epsilon = h` it leads on the disk, 3.00 to 3.32 % against 3.45 %, and trails
on the vortex, where the area the reaction form gains, not the sharpening it applies,
buys the difference.

What is left, in the order worth taking it. Decide the target, now that both benches
favour the flux form at the thickness the case runs: the drift `parameswaran` states
there, 6.7 % of the weak layer over 40.4 Myr, is what a replacement has to beat, and
re-running the case on `scls_dg` is the measurement that decides it. The vortex at
`epsilon = h` is the one bench that still favours the reaction form, curvature being the
reason to expect it, and restoring the filtered `m` of Shervani-Tabar and Vasilyev is the
one change worth trying there, now that the step no longer overflows. Beyond that, the
diffusion treated implicitly removes the `h^-2` in the sweeps and the `h^-1` in the steps
together, and the limiter is the cheap experiment beside that decision. Then the
Rayleigh-Taylor case to t 1000, two to four hours of a core. Two facts about the
harness: the diagnostics measure only on multiples of the cadence, so a run whose step
count misses one states no final error, and the transport needs the step the smallest
cell admits. Runs go concurrently, one core each.

## Resolved

The mechanism behind each of these lives in the code and its docstrings now, so the
entries below keep only what decides whether a finding can be reopened.

- **Restart** — `AdaptiveSimulation.restore` assigns every solution into the functions
  `set_up` built and resumes the clock, the step, and the counters from the
  `gadopt_state_*` attributes, shortening the first block so its remesh lands where the
  continued run remeshed. `production_new_restart/` states it: from t=50.026, step 2218,
  dt=0.044605, a frame that repeats the last of `production_new/` field for field, `u_max`
  2.26e-02 m/yr, free surface [-3763.9, 2148.7] m, trenches 3332 and 3352 km, and
  153 283 cells, before reaching 60.01 Myr. The references the retreat and the volume
  drift are measured from travel in the file too, so a chain states both from the first
  frame of the run it continues. What reopens it is the file format, since a
  checkpoint written before the `gadopt_state_*` attributes resumes nothing.
- **Picard warm-up** — the loop spends its whole budget because the tolerance is never
  met: `production_new/` stated 1.87, 0.357, 0.183, 0.246, 0.250, 0.202, 0.166, and 0.142
  over the eight iterations it was given at 5e-2, not monotonically. The case now asks
  for twenty at 1e-2. That is what it is for: it globalises a Newton solve that
  starts from a velocity of zero, which then settles in five or six iterations where the
  startup of the previous arrangement cost 425 SNES evaluations. What reopens it is a run
  in which the warm-up makes that solve worse, which `picard_iterations = 0` states.
- **Jacobian test** — `-snes_test_jacobian` assembles one finite-difference column per
  unknown through `SNESComputeJacobianDefault`, so at roughly 990k unknowns it is hours
  per iteration, and it never finished. It is not needed: what it would have settled is
  whether the two formulations differ in the UFL the Jacobian assembles, and one is left.
- **Cost per step** — at 218k cells a step is 26.2 s: 16 ms per SNES function evaluation
  at 19.6 evaluations per Newton iteration, 39 ms per Jacobian, 319 ms per MUMPS
  factorisation, and 32 ms per Krylov solve at 1.18 factorisations and 2.3 solves per
  iteration. The bisection search and the factorisation cost the same, 0.31 s against
  0.38 s per iteration, and the searches it was weighed against lost: `bt` never lets the
  residual rise above the 7.80e4 it starts from while `bisection` climbs 20-fold to 1.56e6
  and converges in 49 iterations, and the trust region does not descend at all.
- **Realised resolution** — `target_complexity` is 200 000 and the run carries 125 879 to
  163 680 cells, so the metric never reaches its target, which is headroom: `h_min` 2 km
  and `h_max` 500 km bound it, and the features it is for are resolved. What reopens it
  is a feature that stops being resolved, which the level-set thickness against the cell
  would state first.
- **Default formulation** — `newton` alone. The two agreed to 2.4e-6 median and 1.9 %
  worst in viscosity on a 1 000-state sample, so cost and convergence separated them: the
  1.7-fold gain per iteration is six unrolled steps against ten sweeps, at the same cell
  count within 1.4 % and 26 SNES iterations against 29. `production_symbolic/` reached
  5.66 Myr in 12 h before its walltime at 138 640 cells against 50.03 Myr in 19 h 04 m,
  that is 2.1 against 0.38 hours per Myr. `parameters.partition`, `partition_sweeps`, and
  the sweeps are gone, leaving `partition_iterations` and `partition_tolerance`; the
  directory stays as the record.
- **Trust-region Newton** — `snes_type="newtontr"` fails at the initial solve of
  `production_newtontr/`: after Picard #7 the residual sits at 8.585e9 and states
  8.58541e9 at the 300-iteration cap, a 2.4e-5 relative move. The radius the proposal
  named is the one that ran, PETSc defaulting `snes_tr_delta0` to 0.2, and a trust region
  that shrinks over 300 iterations points at the Newton direction rather than at the
  radius. The job costs 2 m 29 s, so another radius is cheap to test.
- **Free-surface deflection** — `production_new_restart/` reads [-3853.6, 2220.6] m at
  60.01 Myr, that is -3.85 km at the trench and +2.22 km at the ridges, a little over
  6 km of relief. `auto_volume_multiplier` holds the volume the equation is solved
  against, so the deflection is a shape rather than a drift. What reopens it is a
  deflection the multiplier cannot absorb.
- **Outside density** — `parameters.outside_density` states the medium above the free
  surface per phase, water over the plates and air over the continent, and the case
  states that field as `RaFS` or `delta_rho_fs` rather than one number for the whole
  surface, which the approximation already reads as a coefficient of the boundary
  integrals (`demos/multi_material/free_surface` does the same). The contrast is
  therefore `Ra * BFS` along the boundary, 9.4e7 over the ocean and 1.3e8 over the
  continent in the production scaling, and the coastline is where the crust's edge is,
  blended over the interface thickness by `arithmetic`. Both branches are verified on a
  480-cell mesh, the dimensionless top row reading the water value below the trench and
  the air value above it, and the dimensional one reading 2 370 and 3 370 kg/m3. What
  the change does not state is the water column's own surface, which the model never
  had, and the drift correction of `auto_volume_multiplier` stays unweighted, so it
  holds the plain mean of the deflection rather than the contrast-weighted one.
- **Memory, the three runs** — `memory/{io,noio,notrim}` run the production case to 13.3,
  14.8, and 15.5 Myr in 147, 164, and 179 steps before the hour ends, the adapted mesh
  rising to 205k cells by step 64 and falling back to 172k by the last. Nothing grows:
  after the collection the live heap is 0.43 ± 0.02 GB per 100k cells at every one of the
  9, 10, and 11 remeshes, the collection itself reclaims no measurable byte, one retired
  mesh is retained the same way each time (`MeshTopology <- FunctionSpaceData <-
  FunctionSpace._shared_data <- method <- WithGeometry.entity_node_map`, holding one
  coordinate field), and the file mappings stay at 2 628 over 553 paths. The footprint
  follows the load rather than the run: 1.05 GB/rank before the trim at the remesh on
  147k cells, 1.18 on 186k to 205k where it holds over five remeshes, 1.12 on 182k, that
  is 0.71 GB per 100k cells at 147k, 0.53 at 205k, and 0.61 back at 182k. The writing is
  not the cause, `io` sitting within 2 to 3 % of `noio` at matched cells and 4 s/step
  slower for it, and the per-step trim is worth 0.10 to 0.16 GB/rank at the mean, `notrim`
  stating 0.10 GB above the other two within a block while the 2.01 GB/rank high-water
  mark and the step time stand unmoved. What stays monotone is the page tables, +68 to 84
  MB at the heaviest over the 9 to 11 remeshes (median 7 to 8.5 MB each, 16 MB at the
  second and 6 to 7 later), alike in all three variants and so stated by neither the trim
  nor the writing: the mapping count grows 67 to 84 per step, 7 221 to 19 242, and each
  region newly touched leaves a table behind, which puts `vm.max_map_count` of 65 530 some
  550 to 700 steps on, the one limit a 50 Myr run approaches. The adaptive mesh is not
  reproducible, the three runs starting at 147k, 142k, and 144k cells from the same
  target, so the variants are read at matched cell counts rather than matched steps.
- **MUMPS segmentation fault** — a run died at 34.21 Myr with exit status 139, no PETSc
  error, no NaN, and no divergence. The 11 GB core put the fault in `ompi_comm_invalid`
  under `MPI_Comm_size`, reached from MKL ScaLAPACK inside a MUMPS root factorisation.
  The level-set gradient solve was the one MUMPS instance without `ICNTL(13) = 1`, which
  `gadopt/level_set_tools.py` now takes from a `"grad"` key of `solver_parameters`, the
  default staying empty. Where the poisoned system-context slot entered is unexplained,
  and an OpenMPI upgrade would neither break nor fix it.
- **`diagnostics` memory leak** — `functools.cache` on ten methods keyed on the instance,
  so the cache kept `MeshTopology <- FunctionSpace <- Function <- WithGeometry` alive
  past every remesh. The entries are held on the instance now, and `extract_functions`
  memoises in a `WeakKeyDictionary` that caches Operators alone. That was necessary and
  not sufficient: `ts_cache` keyed on the arguments of the call and so held the fields,
  one generation per adaptation, which `clear_ts_caches` emptied and which is now gone.
  Verified on Gadi, 933 library objects and one retained mesh at each of the ten remeshes
  of the 4 Myr run and each of the twenty-four of the 8 Myr run, resident flat at
  2.55 GB/rank and the peak at 2.9 over its last eight.
- **Initial solve** — `_picard_solve` runs one solve at the reference viscosity, which
  keeps the phase switch well posed, then up to eight at the lagged viscosity with
  `snes_type` `ksponly`. The startup that cost 46, 124, 129, and 126 SNES evaluations
  became one reference solve, eight linear solves, and a Newton solve of five or six
  iterations, and the span outside the reported step times fell from 670 and 756 s to at
  most 310 s.
- **MUMPS control integers everywhere** — `parameters.mumps_options` states
  `mat_mumps_icntl_13` and `_28`, a sequential root and a sequential analysis, and
  reaches the Picard, Stokes, energy, and level-set gradient solvers.
- **Strain-rate partition** — `sum_m eps_m(tau) = eps` is solved in logs, reaching
  0.008 dex worst against the balance each creep law states, against 0.05 dex median and
  0.46 dex tail for the ten-sweep relaxation it replaced, at 26 ms against 51 ms on
  5 400 nodes, and at 27 SNES iterations either way. `partition_iterations` unrolls it
  and `partition_tolerance` settles a node.
- **Physics**, closed: geometric yield at 15 % fewer SNES function norms over ten steps
  than a sharp rule; the weak layer 5.8 to 7.3 times below the mantle above 10 km and 0.1
  to 1.6 % of its nodes at the cap; quasi-static flow at 0.13 to 0.23 m/yr, 2 to 4 times
  what the plate age implies; transport stable on adapted meshes, `T` in [0, 1.003] to
  4 Myr and material volumes drifting 1.2e-4 where the runaway was 20 % on an unadapted
  800-cell mesh; deviatoric stress spanning 5e3 to 8e11 Pa; the time-step ramp obsolete,
  `dt` being CFL-bound at 3 to 12 kyr against the 400 kyr cap; and `eps` cell-locality,
  the circle discretisation, radiogenic heating, the diagnostic set, `target_complexity`,
  tag sharpness, ring order, dict-order coupling, a dead `adapt` kwarg, the Gadi crash,
  multiple level sets, the continental geotherm, and the smoothing overshoot.
- **Deformation mechanism** — a tag names a category, and the output states its triangles
  at the degree of the highest field, the velocity, so a continuous tag reads between its
  vertices: `production/` carries a non-integer tag at 1.7 to 2.2 % of its nodes, where a
  cell-wise space states none. At the cap the tag then named the mechanism the clip
  overrode, since both are blends, 4 278 of the 41 006 cells at the cap in frame 91
  reading within 2.1e-14 of it; `rheology.BOUND_TOLERANCE` reads each bound within 1e-4,
  which those frames predate. What remains is a cell whose centre sits below the cap while
  a vertex reaches it, 5 665 cells in that frame, 48 of them with a centre within 1 %.
- **Diagnostics** — the framework's reductions and measures replace the hand-written
  allreduces, matching them exactly on the temperature, viscosity, velocity, and phase
  integrals. The log carries the wall time per step, the resident memory of a rank at
  the moment of the frame beside the high-water mark per rank and per job, and the trench
  with its retreat, reported twice: from the outcrop of the weak-layer
  level set and from the convergence of the surface velocity, both stated by `trench.py`
  from a boundary profile alone. By frame 101 of `production_new/` the two read 3403 and
  3429 km, within 30 km. The last-crossing rule that read the buried tongue is gone, so
  figures derived with it need re-deriving.
- **Case structure and review** — the MUMPS integers moved to `parameters.mumps_options`,
  every reduction uses `self.comm`, and the memory probe became a subclass of the case.
  The base class gained `transfer_state` and `update_field`, raises `ValueError` when
  `metric_fields` names an unregistered field, and tests `callable(scale)` in
  `write_output`. `rheology` states the constitutive equations once and
  `material_properties` composes them, the comparison with the staged modules being
  bit-identical on 2 880 nodes, 2 000 of them plastic. The free-surface normal needs no
  floor; `use_irksome` defaults to True in `scalar_equation` and False on the Stokes free
  surface; `auto_volume_multiplier` validates that a supplied multiplier is a `Constant`.
  The documentation pass of the case then stated the free-surface condition once instead
  of once per approximation, took the strain-rate invariant the caller already holds into
  the rheology, folded `_holder_path` into `_reference_path`, named the offending value in
  every error the mesh generator raises, and corrected the docstrings that described a
  quantity the code does not compute: the trim's figure, the ranks a page spread covers,
  the flag that records a reference, the nesting `material_field` no longer applies, and
  the orders of magnitude between a bound and a float32 output. The conversion to 1/s
  that `rheology.per_second` stated for one caller is stated where the invariant is
  taken, the function having lost its second caller in the same pass. The same reading
  of `gadopt/adaptive_simulation.py` then corrected the text the code contradicts: the
  jump `remesh_jump_limit` compares as a ratio and at or above, `scale` divides the
  metric's Frobenius norm rather than multiplying it, only the write goes through
  `checkpoint_state`, the checkpoint and output files open on Firedrake's default
  communicator rather than on `comm`, and `update_field` feeds the metric and a
  subclass's diagnostics rather than the output. The frequency that counts steps or
  spans time is stated once, in `_event_frequency`, which `restore` shares with the time
  loop, and `transfer_state` and the logged-field guard name the value a caller mistyped.
- **Environment** — `animate` on its `release` branch, rebuilt against PETSc 3.26.1, and
  both it and `adapt_common` installed editable. `InteriorBC` reads
  `FunctionSpace.node_count`, `FunctionContext.boundary_ids` reads
  `topology.exterior_facets.unique_markers`, and the limiter and
  `extend_function_to_3d` are back on their PyOP2 implementations, so `utility.py`
  carries no active `import pyop3`. With that the case reproduces its pre-update numbers,
  retreat +5.4, +6.0, and +6.5 km over the first three steps and a drift of 9.3e-06 to
  4.9e-05.
