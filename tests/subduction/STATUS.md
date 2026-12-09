# Subduction case: status and open questions

An oceanic plate with a weak layer at its surface subducts beneath an overriding plate
that cools as oceanic lithosphere, `parameters.overriding_plate` being `"ocean"` at 20
Myr, with temperature-dependent creep, plasticity, phase level sets, and an adaptively
refined mesh. The crustal and lithospheric phases are still carried as material boxes
across the overriding side, which the open items state. `adaptive_subduction.py` is the
case, `adaptive_subduction_debug.py` adds a memory probe to it, and the remaining
modules hold its parameters, its initial fields, its rheology, its mesh, its frame
report in `diagnostics.py`, and its trench estimators in `trench.py`. The case is a
research example rather than a regression test, for the reason in Open.

`production_new/` is running: 102 frames to 40.4 Myr at the time of writing, 134k to
160k cells, and no non-finite value in any of them. The earlier 8 Myr job completed on
Gadi in 3 h 13 m and 668 SU across twenty-four remeshes. What follows states the
configuration, how to run it, what is still in progress or open, and, last, the audit
trail of what closed and the numbers that closed it.

## Configuration

- Domain 8 x 2.9 Mm from a gmsh mesh of three vertical layers, dimensionless by
  default; the incoming plate is 100 Myr old and the overriding one 20 Myr.
- Five phases: mantle, weak layer (6 km), upper crust (25 km), lower crust (40 km),
  lithosphere (150 km).
- Creep: diffusion, dislocation, and Peierls per phase, with the strain rate partitioned
  between them inside the viscosity expression, `parameters.partition` choosing
  `"newton"`; a geometric yield rule at a friction coefficient of 0.25, and 0.015 in the
  weak layer; viscosity bounded to 1e18 - 1e25 Pa s, and the deformation mechanism
  reporting on a discontinuous space of degree zero, a tag being a category rather than
  a quantity.
- Initial Stokes solve at the reference viscosity, then up to eight Picard iterations
  at 5e-2 relative velocity change, then Newton.
- Stokes `direct` with a `bisection` line search, 300 iterations and `rtol` 1e-5; energy
  through Irksome at `ImplicitMidpoint`; level-set advection every step and
  reinitialisation every third, on `parameters.reinitialisation`, which states
  `parameswaran`, a projected gradient, and the frequency; CFL 0.6 under a 0.4 Myr
  ceiling on the step.
- Mesh adaptation every 16 steps at a `target_complexity` of 300 000, driven by the
  level sets, the strain rate in log, the temperature, the velocity, and the
  viscosity; checkpoint every 2 Myr and output every 0.4 Myr, out to 50 Myr.

## How to run

`production/` and `production_new/` carry the modules and the `job.sh` that starts a job
of 24 h on 104 cores from `parameters.restart`. Each job must copy the newest checkpoint
out of `checkpoints/`, which a run recreates and a restart cannot start inside, into
`restart/`, and point `parameters.restart` at the copy. Set `ulimit -c 0`: a crash at
2.6 GB/rank writes about 270 GB of core into the working directory and fills the scratch
quota, and the MUMPS fault that once motivated cores is now avoided by the control
integers. Output runs at 0.55 GB per Myr, so 50 Myr is about 28 GB of frames beside 3 GB
of checkpoints, with `output_frequency` the knob if that is tight.

## In progress

- Restart — `AdaptiveSimulation.restore` assigns the solutions back into the functions
  `set_up` built and resumes the clock, the time step, and the counters from the
  `gadopt_state_*` attributes, shortening the first block so that its remesh lands
  where the continued run remeshed. Chaining is now a matter of walltime: 8 Myr cost
  3 h 13 m on 104 cores at 185k to 225k cells, 668 SU, that is 24 min per Myr
  averaged, and the last Myr alone runs at 22 min as `dt` halves from 26 to 15.7 kyr,
  so 50 Myr is 20 to 30 h and 100 Myr two or three jobs.
- Picard against the trajectory — the 4 Myr run that introduced the warm-up changed
  three things at once, Picard, the initial partition from symbolic to newton, and
  `partition_iterations` from 12 to 8, and the trajectory moved: retreat +20.1 km
  against +28.5 and +29.2, `eta_min` 4.37e18 against 6.34e18 and 5.12e18, volume
  drift 5.3e-05 against 8.7e-05 and 8.8e-05, and a first frame at `u_max` 0.051
  against 0.367 m/yr, the offset already there at 0.5 Myr (-3.7 km against -1.0 and
  -0.6). Two converged initial solves a factor seven apart is the signature of a
  plasticity branch selected by the initial viscosity, and the baselines agree with
  each other to 0.7 km, so the difference is real. With the two-formulation split
  gone, `picard_iterations = 0` against the current configuration is the run that
  isolates the warm-up. The per-step wall time fell from 29.9 and 30.4 s to 26.2 s
  while the iteration count held at 28 median against 27 and 29, which is the 8/12
  ratio of the partition rather than the warm start.
- Jacobian test — `-snes_test_jacobian` assembles the full finite-difference Jacobian
  one column per unknown through `SNESComputeJacobianDefault`, so the production mesh
  at roughly 990k unknowns is hours per iteration; it belongs on a 500-cell mesh with
  8 ranks. What it would settle is still open: the two formulations differ in the UFL
  the Jacobian assembles, newton being the only one carrying `conditional` masks, and
  that difference is untested.
- Cost per step — at 218k cells a step is 26.2 s, of which `-log_view` accounts for
  most: 16 ms per SNES function evaluation at 19.6 evaluations per Newton iteration,
  39 ms per Jacobian, 319 ms per MUMPS factorisation, and 32 ms per Krylov solve at
  1.18 factorisations and 2.3 solves per iteration. The bisection search and the
  factorisation cost about the same, 0.31 s against 0.38 s per iteration, which is
  where to look first if the step has to shrink.
- Solver at the production size — still `solver_parameters="direct"`. The
  factorisation used 161 to 166 GB of the 500 GB requested, so memory is not the gate
  on Gadi, while the local 24 GB confines development to about 15k cells and any
  further refinement meets the factorisation first. An iterative solver with a
  preconditioner built for the viscosity contrast is the way to buy both back.
- Realised resolution — `target_complexity` is 300 000 and the production mesh
  carries 189k to 225k cells, so the metric does not reach its target. Find out where
  the cells go, the interface or the slab core, and whether `h_max` at 500 km binds
  too early.
- Default formulation — `symbolic` or `newton`, now one choice for every stage through
  `parameters.partition`. The symbolic production run reached 10.71 Myr: `u_max`
  falls from 0.37 to 0.042 m/yr, the free surface settles at -6.2 km, and the level
  sets hold the phase volumes to 1e-4. Its 553 Stokes solves take 29 iterations
  median and 136 at worst, none reaching the 300 cap, and the mean does not drift
  between the first fifth of the run and the last (30.1 against 29.1), which is the
  bar `newton` has to beat in the time loop. Newton differs by 2.4e-6 median and
  1.9 % worst in viscosity on a 1 000-state sample, so the comparison is about cost
  and convergence, not accuracy. A newton time loop over a symbolic initial solve
  ran 0.84 to 0.96 s per kyr against 1.44 to 1.59 symbolic, at the same cell count
  within 1.4 %, the same `u_max` within 0.3 %, and much the same iteration count (26
  against 29): the 1.7-fold gain is the cost of one iteration, the linear tree of six
  unrolled steps against the exponential tree of ten sweeps, not better convergence.
  Still open is whether newton holds over 10 Myr and how far its partition drifts from
  the converged one at the nodes the sweeps resolve worst. `bisection` stays whatever
  the time loop runs: it is what carries the symbolic run and what lets newton's
  first solve descend at all, since `bt` never lets the residual rise above the 7.80e4
  it starts from while `bisection` climbs 20-fold to 1.56e6 and then converges in 49
  iterations. A trust-region Newton, `newtontr` with `snes_tr_delta0` 0.2, is the
  variant `notes.txt` proposes and nothing has tried.
- Free-surface deflection — -1.37 km after the initial solve and -5.71 km by 4 Myr, with
  +1.11 km of uplift elsewhere; `production_new/` reaches -3.8 km and +2.0 km by frame
  101. Check what `auto_volume_multiplier` allows, whether the trench depth is physical,
  and what water load it implies.

## Open

- Case outside the harness — `tests/subduction` carries no `meta.py`, so `doit` finds
  nothing there and neither CI nor a local `doit run` exercises the case: every number
  in this file comes from Gadi or from throwaway scripts. Either register it with a
  cheap configuration, so a regression in the rheology or the module split is caught
  without a 20 h job, or state here that it stays a standalone example documented by
  this file.
- `parameters_backup.py` — a stale snapshot of the parameter file that should not
  enter the history.
- Picard exhaustion — the loop falls through silently when it spends its iterations,
  so a reader cannot tell a converged warm start from a truncated one. Log the
  exhaustion, and consider an under-relaxed update: 0.124 rising to 0.187 is a fixed
  point being overshot, not a slow one.
- Outside density as a material field — water over the incoming plate and air over the
  overriding continent. Blocks the ocean-continent setup, since a single water density
  is never right there.
- Continent not reaching the boundary — the crustal and lithospheric boxes still span
  the trench to the right boundary.
- Subduction starting angle — the slab leaves the trench flat and only reaches
  `slab_tip_angle` at its tip, because `ann_centre` is `ann_outer_radius` below the top
  boundary and the slab surface is therefore tangent to it there. That tangency is
  what lets the weak layer graze the surface for tens of kilometres landward of the
  trench and expose the tongue the trench diagnostic used to follow, so starting the
  slab at a dip would remove the ambiguity at its source as well as the flat-slab
  artefact.
- Friction coefficient — 0.25, 0.20, 0.15, and 0.10 measured at 0.107, 0.108, 0.119,
  and 0.295 m/yr of `u_max`, with yielding rising from 3.0 to 4.3 %. Re-run now that
  the temperature and the partition are fixed, and with the weak layer held at 0.015.
- Weak-layer rheology — `act_nrg` and `surf_strength` are the mantle's and only
  `friction_coeff` differs. The cap no longer binds, so weakening it is measurable.
- Plate age — 100 Myr is the current single age; a sweep over 20 to 100 Myr tests
  whether the setup subducts across the range it should.
- Sharp rule and the mantle fallback — the sharp rule gives the background phase to
  every node no level set claims above 0.5, and the note "No level set above 0.5" in
  `notes.txt` asks what decides whether to keep it: does that unclaimed share fall where
  the physics expects mantle, or where a level set drifted below 0.5? The reaction form
  carries an area drift on the benchmarks, 2.21 % of the square and 1.15 % of the
  vortex, which is of that size, though the drift this run states has not been measured.
  Over the four frames of `split_production` it is 39 to 44 % of the nodes, 2 % of them
  unclaimed while some phase comes within 0.2, and the 3.1 to 4.6 % in the 0.4 to 0.6
  band never decide which phase wins, since no node is claimed twice. The nodes that
  flip between frames are the 2 % inside an interface, which the geometric blend keeps
  continuous.
- Pressure in the rheology — `lith_pres` uses the mantle density in every phase.
- Anelastic liquid approximation — with Boussinesq the adiabat the rheology sees is
  inconsistent with the equations, and ALA is the principled alternative.
- `crustal_phases` without crustal materials — the geotherm still carries crustal
  heating that the energy equation does not see when the crust is trimmed.
- NaN at the annulus centre — `acos((ann_outer_radius - depth) / dist_ann_centre)` is
  0/0 where the distance to `ann_centre` vanishes, masked only by the trench there.
- Dimensional branch — `dimensionless = False` has never been run, and `H` relies on
  the scales collapsing to 1.0.
- Regression tests — the geotherm, `H` against its analytic profile, level-set
  coverage, viscosity bounds, mechanism tags, the agreement of the two formulations on
  the T/p/eps grid, the immutability of `smoothing_params`, and the level-set gradient
  solver taking its parameters from `grad` were verified in throwaway scripts and
  belong in a test.
- Stale scratch scripts — `viscosity_balance_experiments/*` and
  `nan_diagnostics/postmortem.py` import `material_viscosity` from `rheology`, and
  `viscosity_variants.py` names `rheology.yield_point`.
- Weak layer against the mesh — at 6 km the phase is thinner than any cell the case
  runs, 20 km at the production size, so its volume is a quadrature artefact: 4.8e-4
  from the degree-4 measure of the diagnostics against 0 from the default one and 2.9e-3
  analytically on a 1 300-cell mesh. The drift the log reports for that phase therefore
  measures the interface's sub-cell position rather than conservation; the drift
  `Reinitialisation` states is the level set's own area, a separate quantity, which
  `production_new/` puts at 0.00314 to 0.00335 of the domain over 40.4 Myr.
- Environment — `animate` stays on `release` and its Cython extension must be rebuilt
  whenever PETSc is rebuilt: the PyOP3 `main` branch cannot import against the release
  Firedrake, and an extension linked to an older PETSc soname does not load.

## Reinitialisation

Two formulations share `LevelSetSolver`. `parameswaran` integrates Eq. 17 of
Parameswaran and Mandal (2023) as a reaction, `0.02` of pseudo-time in one step, on any
mesh. `scls_dg` integrates Eqs 19 and 21 of Shervani-Tabar and Vasilyev (2018) as one
conservation law across the faces of a discontinuous space on simplex cells, with `sip`
diffusion at any degree or `ddg` from degree two, and one of four compressive fluxes.
The first holds a profile through the strain that flattens the second, because its
reaction reads every point at a rate of order one, at the cost of the area it drifts.
The second conserves to rounding and needs the interface resolved by more than a cell,
because its sharpening moves `psi (1 - psi)` at no more than a quarter per unit of
pseudo-time.

| Case | Reaction | Flux form |
| --- | --- | --- |
| Circle, 48 by 48, `epsilon = h` | 41.17 % of L1 | 47.8 to 49.2 % |
| Square, 48 by 48, `epsilon = h` | 28.42 % | 16.5 to 18.6 % |
| Vortex, one period, adapted | 15.00 % | 75.5 to 84.3 % |
| Disk, one period, adapted | 1.079 % | unmeasured |
| Rayleigh-Taylor, adapted | stable to t 400 | stable to t 120 |

The area states the same split: the reaction form loses 1.24 % of the circle and gains
2.21 % of the square, 1.15 % of the vortex and 0.036 % of the disk, where the flux forms
hold the uniform shapes to rounding and the vortex to -0.2 to -0.6 %, which is the
transport's share rather than the reinitialisation's.

`production_new/` states the net drift of a run of the case, the shares of the
reinitialisation, the transport, and the remeshing being inseparable. Over frames 0 to
101, that is 40.4 Myr, the weak layer gains 6.7 % of its area, 0.00314 to 0.00335 of the
domain, where the upper crust loses 1.5 %, the lower crust 1.1 %, and the lithosphere
0.4 %; over the same span the four fields leave [0, 1], from -0.57 to 1.58. The areas
are integrals of the output field, which the midpoint rule states exactly on the
quadratic triangles, and the mesh area holds at 2.758621 throughout. The volume drift
the log reports for a material phase is a different quantity, the sub-cell position of
its interface.

Three defects were found and closed on the way, each of which supersedes numbers
recorded before it. The facet averages read `avg(dot(flux, n))` over an unrestricted
`FacetNormal`, which UFL restricts per side, so a smooth flux cancels: the interior
penalty was penalty-only, consistent for no mesh and dissipative only where facets align
with the axes, which is why uniform meshes held and adapted ones overflowed.
`_average_along_normal` states the average with one normal, in seven places. The
pseudo-step followed the thickness alone, so an adapted mesh, whose cells beside the
interface are as thin as the interface, took a step past what the explicit diffusion
admits; it is now `min(0.05 epsilon, h^2 / (8 kappa epsilon))`, for `kappa` three times
`(k + 1)(k + 2)`, with the steps that cover the same pseudo-time, and both are restated
from the mesh whenever `set_up_solvers` runs. The compressive direction was stated once
per call, which a call of sixteen steps outlives; it now follows the field each step
starts from.

The limiter binds the level set alone, in the two places the solver takes it: the field
the transport leaves after each subcycle, and the field every pseudo-step of the
reinitialisation leaves. What it buys is the meaning of the shares `material_field`
reads, since a level set states the fraction of a point its phase holds: a node at -0.57
hands that share of the phase to the background, and one at 1.58 compresses every share
by 1/1.58, so the viscosity, and the heating were it nonzero, follows the excursion
rather than the phase. It cannot bound the temperature, which it never reads: the energy
equation carries no such option and sees the level set only through the viscosity and
the heating, so the limiter is no lever on energy conservation. Nor can it remove drift
that has reached a cell mean, which it preserves by construction. Its cost is nothing
where the transport resolves the interface and 8.8 points of L1 on the vortex, where it
does not.

The ratio of the thickness to the cell governs what the flux form costs, and the two
benches disagree about which ratio it wants. `interface_thickness` states `0.35 h` to
keep materials immiscible, a constraint about material fields rather than about holding
a profile, and the flux form holds a band at that thickness: both benches favour it
there. It holds one at the cell as well, and the vortex prefers the thinner, 14.86 %
against 32.65 %, where a thickness of `2 h` states 61.96 %. Lowering `h_min` cannot
raise the ratio while the thickness follows the mesh, since it states `0.35` of whatever
the mesh holds and has no fixed point below; `scale` states it directly. Sweeps per call
follow `14.4 (epsilon / h)^2` and the advection steps follow the inverse of the cell, so
a ratio of four costs about sixty-four times a run of ratio one, which the vortex states
as twenty-five steps in thirteen minutes at a ratio of two, seven hours for a period,
against half an hour at one.

The flux form was unstable, and the pseudo-step was why. It read `mesh.cell_sizes`, the
diameter of a cell, where the inverse inequality reads its width: on the right triangles
of a structured mesh the diameter overstates the width by the square root of two, and
the squared length the step states by four. At `kappa` three times `(k + 1)(k + 2)` the
default therefore sat above the admissible step, and a band of `epsilon = h` overflowed
within ten calls of a reinitialisation alone, the area doubling in the first and the
range reaching 1e26 by the eighth, while `epsilon = 0.35 h` held. The instability
survived every compressive flux, `rusanov` included, and survived the removal of the
compressive term altogether, so what diverged was the diffusion and the interior
penalty, not the sharpening. At a tenth of the step, over the same pseudo-time, the band
held to rounding. The step is now stated from the width, which `interface_thickness`
reaches by the same division, and `kappa` is six times `(k + 1)(k + 2)`, twice the value
the module carried, because a step at the previous constant left the band with an
undershoot of a few thousandths where half of it holds the band to rounding. The cost
follows the bound: `28.8 (epsilon / h)^2` sweeps per call at degree two, twice the count
at degree one, so the case's `0.35 h` costs two sweeps per call where it cost one, and a
thickness at the cell costs fifteen.

| Case, thickness | Reaction | Flux form | Best flux form |
| --- | --- | --- | --- |
| Vortex, `0.35 h` | 18.22 % | 14.86 % | 14.86 % |
| Vortex, `h` | 29.68 % | 32.65 % | 32.65 % |
| Disk, `0.35 h` | 8.37 % | 7.35 % | 7.35 % |
| Disk, `h` | 3.45 % | 7.32 % | 3.00 % |

The bench is a uniform 64 by 64 mesh, a level set of degree one, a Courant number of
0.5, a reinitialisation at every step, and the relative L1 against the profile the case
starts from, over one period of each flow. The area states where the two part company:
the flux form holds it to rounding in all four rows, where the reaction form drifts from
0.61 to 1.47 %. At the thickness the case runs the flux form leads on both benches. At
`epsilon = h` it leads on the disk, where three steps between reinitialisations state
3.00 % and two pseudo-steps per call 3.32 % against the 3.45 % the reaction form states,
and trails on the vortex, where two pseudo-steps per call state 37.34 % and forty-five
state 41.06 %, so the setting is not what decides it: that bench measures a thin profile
against the smearing the transport states, and the area the reaction form gains, not the
sharpening it applies, is what buys it the difference. A thicker interface is worse
there still, 61.96 % at `2 h`, where the profile the flux form holds never reaches the
peak the case states, 0.771 against 1.

What is left, in the order worth taking it. Decide the target, now that both benches
favour the flux form at the thickness the case runs; the drift `parameswaran` states on
the case, 6.7 % of the weak layer over 40.4 Myr, is what a replacement has to beat, and
re-running the case on `scls_dg` is the measurement that decides it, at two sweeps per
call where it cost one. The vortex at `epsilon = h` is the one bench that still favours
the reaction form, and curvature is the reason to expect it: the compressive flux states
a transport, so an interface curved on the scale of the thickness moves at a rate the
reaction form does not reproduce, which is the role the filtered `m` of Shervani-Tabar
and Vasilyev plays and which this module dropped. Restoring it is the one change worth
trying there, and it is worth trying again now that the step no longer overflows, since
the measurements that rejected it were taken above the step the diffusion admits. Beyond
that, the diffusion treated implicitly removes the `h^-2` in the sweeps and the `h^-1`
in the steps together. The limiter is the cheap experiment beside that decision, since
it bounds the excursions without changing the formulation. Then the Rayleigh-Taylor case
to t 1000, two to four hours of a core. Two facts about the harness belong with these:
the diagnostics measure only on multiples of the cadence, so a run whose step count
misses one states no final error, and the transport needs the step the smallest cell
admits, since the reaction form states `DIVERGED_FUNCTION_NANORINF` at a step of `0.8`
on the disk where `0.4` holds it. Runs go concurrently, one core each: four ranks state
1.2 times the throughput of one on ten thousand cells.

## Resolved

The mechanism behind each of these lives in the code and its docstrings now, so the
entries below keep only what decides whether a finding can be reopened.

- **MUMPS segmentation fault** — a run died at 34.21 Myr with exit status 139, no PETSc
  error, no NaN, and no divergence. The 11 GB core put the fault in `ompi_comm_invalid`
  under `PMPI_Comm_size`, reached from `MKLMPI_Comm_size`, `PB_CpgemmMPI`, `pdgemm_`,
  `pdgetrf2_`, and `pdgetrf_`: a MUMPS root factorisation through MKL ScaLAPACK, with a
  communicator of `0xffffffff88610650`. The level-set gradient solve was the one MUMPS
  instance without `ICNTL(13) = 1`, because `set_gradient_solver` built
  `fd.LinearVariationalSolver` with no parameters and Firedrake's default direct solver
  applied; `gadopt/level_set_tools.py` now configures it from a `"grad"` key of
  `solver_parameters`, which the `solver_parameters_extra` that `LevelSetSolver` gained
  now passes and the case sets to `mumps_options`. The default stays empty, so no other
  is affected, and an invalid `pc_factor_mat_solver_type` under `grad` fails inside
  `MatGetFactor`, which shows the dictionary is honoured rather than dropped. No handle
  is truncated on the way there — BLACS calls the real `MPI_Comm_f2c`, the conversion
  tables are bounds-checked, and twenty thousand `c2f`/`f2c` round trips mismatched none
  on 4.0.7 or 5.0.8 — so a poisoned MKL system-context slot is what reached
  `MPI_Comm_size`. Where it entered is unexplained, and an OpenMPI upgrade would neither
  break nor fix it.
- **`diagnostics` memory leak** — `functools.cache` on ten methods keyed on the
  instance, so the cache kept the chain
  `MeshTopology <- FunctionSpace <- Function <- WithGeometry` alive past every remesh.
  `instance_cache` now holds those entries on the instance,
  `get_dx/get_ds/get_normal/get_volume` are built inline in `cached_property`s, and
  `extract_functions` memoises in a `WeakKeyDictionary` that caches Operators alone, a
  Function keyed on itself retaining itself. That was necessary and not sufficient: the
  next run still grew 58 library objects per remesh at +0.06 GB/rank, and once the probe
  stopped accusing a cached `Sqrt(Inner(...))` that its own walk had collected, the walk
  named `ts_cache`, whose dictionaries key on the arguments of the decorated call and so
  hold the fields and their mesh, one generation per adaptation. `clear_ts_caches`
  empties them, and `AdaptiveSimulation.run` calls it between the adaptation and the
  rebuild. Verified on Gadi: 933 library objects and one retained mesh at each of the
  ten remeshes of the 4 Myr run and at each of the twenty-four of the 8 Myr run,
  resident flat at 2.55 GB/rank and the peak at 2.9 over its last eight.
- **Initial solve** — `_picard_solve` runs one solve at the reference viscosity, which
  keeps the phase switch well posed, then up to eight at the lagged viscosity with
  `snes_type` `ksponly`, each ending on a 5e-2 relative velocity change. The startup
  solves that cost 46, 124, 129, and 126 SNES evaluations, 425 in all, became one
  reference solve, eight linear solves, and a Newton solve of five or six iterations,
  and the span outside the reported step times fell from 670 and 756 s to at most 310 s.
  The tolerance is never met, 3.45 down to 0.0751 and not monotonically, so the loop
  always spends its iterations; see Open.
- **MUMPS control integers everywhere** — `parameters.mumps_options` states
  `mat_mumps_icntl_13` and `_28`, a sequential root and a sequential analysis, and
  reaches the Picard, Stokes, energy, and level-set gradient solvers.
- **Strain-rate partition** — `"newton"` solves `sum_m eps_m(tau) = eps` in logs,
  reaching 0.008 dex worst against the balance each creep law states, against 0.05 dex
  median and 0.46 dex tail for the ten-sweep `"symbolic"`, at 26 ms against 51 ms to
  evaluate on 5 400 nodes, and at 27 SNES iterations per step either way, so closing the
  balance costs no convergence. `partition_sweeps` and `partition_tolerance`
  parameterise symbolic, `partition_iterations` unrolls newton, and `partition_initial`
  is gone: one choice covers every stage.
- **Physics**, closed:
  - geometric yield rule kept, at 15 % fewer SNES function norms over ten steps than a
    sharp rule;
  - weak layer no longer the softest material, 5.8 to 7.3 times below the mantle's above
    10 km and 20 times at t = 0 in `new_slow`, with 0.1 to 1.6 % of its nodes at the
    1e25 cap;
  - quasi-static flow, `u_max` 0.13 to 0.23 m/yr, that is 2 to 4 times the 6 cm/yr the
    plate age implies;
  - transport stable on adapted meshes, `T` in [0, 1.003] to 4 Myr and material volumes
    drifting 1.2e-4, where the runaway was measured on an unadapted 800-cell mesh at
    20 %;
  - non-metric fields no longer zero, the outputs carrying deformation tags 0 to 5 and a
    deviatoric stress spanning 5e3 to 8e11 Pa;
  - the time-step ramp is obsolete, `dt` being CFL-bound at 3 to 12 kyr against the
    400 kyr cap;
  - `eps` cell-locality, circle discretisation, radiogenic heating, the diagnostic set,
    `target_complexity`, tag sharpness, ring order, dict-order coupling, a dead `adapt`
    kwarg, the Gadi crash, multiple level sets, the continental geotherm, and the
    smoothing overshoot.
- **Deformation mechanism** — a tag names a category rather than a quantity, and a
  continuous field is read between its vertices in a file whose triangles the writer
  states at the degree of the highest field, the velocity: `production/` carries a
  non-integer tag at 1.7 to 2.2 % of its output nodes from frame to frame, the
  interpolation of two tags that names no mechanism, where a cell-wise space states one
  tag per cell and no such value (`production_new/` reads none). At the cap the tag then
  named the mechanism the clip overrode, since the viscosity and the bound it is
  compared against are both geometric blends, and a value at a bound lands a few units
  in the last place either side of it: 4,278 of the 41,006 cells at the cap in frame 91
  of `production_new/` read as Peierls, diffusion, or dislocation, every one of them
  within 2.1e-14 relative of the cap, and the count grows with the capped region from
  1,112 in the first frame. `rheology.BOUND_TOLERANCE` reads each bound within 1e-12 of
  itself, which the frames of that run predate. What remains is a cell whose centre sits
  below the cap while a vertex reaches it, the difference between a continuous viscosity
  and a cell-wise tag rather than a defect: 5,665 cells in that frame, 48 of them with a
  centre within 1 % of the cap.
- **Diagnostics** — the framework's reductions and measures replace the hand-written
  allreduces, matching them exactly on the temperature, viscosity, velocity, and phase
  integrals. The log labels the wall time per step, reports the peak RSS per rank and
  per job, and carries the trench position and its retreat since the first frame. The
  trench is reported twice, from the outcrop of the weak-layer level set and from the
  convergence of the surface velocity, both stated by `trench.py` from a boundary
  profile alone, and the last-crossing rule that read the buried tongue is gone, so
  figures derived with it need re-deriving wherever they are quoted. The outcrop sits at
  the initial 4000 km in the first frame of `production_new/`, and by frame 101 the two
  estimates read 3403 km and 3429 km, within 30 km of one another.
- **Case structure and review** — the MUMPS integers moved to
  `parameters.mumps_options`, every reduction uses `self.comm`, and the memory probe
  became a subclass that inherits everything and adds only its two hooks. The base class
  gained `transfer_state` and `update_field`, raises `ValueError` when `metric_fields`
  names a field no `add_field` registered, and tests `callable(scale)` in
  `write_output`. Eight review findings are fixed, among them that `initial_temperature`
  relabels a copy of `smoothing_params` rather than the caller's dictionary, and that
  `material_heat_production` takes the mesh rather than the domain of a possibly empty
  level-set list. `rheology` states the constitutive equations once and
  `material_properties` composes them, the comparison against the staged modules being
  bit-identical on 2 880 nodes, 2 000 of them plastic. The free-surface normal needs no
  floor, the tangential projection leaving unit component along the reference normal;
  `use_irksome` defaults to True in `scalar_equation`, where the energy equation always
  runs through Irksome, and to False on the Stokes free surface, where `StokesSolver`
  discretises the equation itself; and `auto_volume_multiplier` validates that a
  supplied multiplier is a `Constant`, naming the boundary otherwise.
- **Environment** — `animate` on its `release` branch, rebuilt against PETSc 3.26.1, and
  both it and `adapt_common` installed editable, so no `PYTHONPATH` is needed.
  `InteriorBC` reads `FunctionSpace.node_count`, `FunctionContext.boundary_ids` reads
  `topology.exterior_facets.unique_markers`, `get_boundary_nodes` filters a
  `DirichletBC` by `dof_dset.size`, and the limiter and
  `extend_function_to_3d`/`ExtrudedFunction` are back on their PyOP2 implementations, so
  `utility.py` carries no active `import pyop3` and
  `tests/unit/test_extrusion_tools.py` collects again. With all of that the case
  reproduces its pre-update numbers, retreat +5.4, +6.0, and +6.5 km over the first
  three steps and a drift of 9.3e-06 to 4.9e-05.
