r"""This module contains classes that augment default Firedrake preconditioners.

"""

import functools
import sys

import firedrake as fd
import numpy as np

try:
    from scipy.linalg import lu_factor as _lu_factor, lu_solve as _lu_solve
    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover - scipy ships in the firedrake venv
    _HAVE_SCIPY = False
from ufl import as_vector as ufl_as_vector
from ufl import Form as ufl_Form
from ufl.algorithms import expand_derivatives
from ufl.corealg.traversal import unique_pre_traversal
from ufl.indexed import Indexed
from ufl.restriction import Restricted
from firedrake.dmhooks import get_function_space
from firedrake.petsc import PETSc
from mpi4py import MPI
from firedrake.assemble import get_assembler
from firedrake import dmhooks
from firedrake.slate import AssembledVector
from firedrake.slate.static_condensation.la_utils import LAContext
from .nullspaces import near_incompressible_modes, rigid_body_modes
from .utility import InteriorBC, log


class FreeSurfaceMassInvPC(fd.MassInvPC):
    """Version of MassInvPC that includes free surface variables."""

    def form(
        self,
        pc: fd.PETSc.PC,
        tests: list[fd.Argument | Indexed],
        trials: list[fd.Argument | Indexed | fd.Function],
    ) -> tuple[fd.Form, list[fd.DirichletBC]]:
        """Sets the form.

        Args:
          pc:
            PETSc preconditioner
          tests:
            List of Firedrake test functions
          trials:
            List of Firedrake trial functions
        """
        appctx = self.get_appctx(pc)

        # N.B. trials[0] is pressure
        mu = appctx.get("mu", 1.0)
        a = fd.inner(1 / mu * trials[0], tests[0]) * fd.dx

        ds = appctx["ds"]
        bcs = []
        for bc_id, (eta_ind, _) in appctx["free_surface"].items():
            a += 1 / mu * fd.inner(trials[eta_ind - 1], tests[eta_ind - 1]) * ds(bc_id)

            bcs.append(InteriorBC(trials.function_space()[eta_ind - 1], 0, bc_id))

        return a, bcs


def near_nullspace_basis(V, modes: str, *, max_degree: int = 1,
                         divfree_tol: float = 1e-8):
    """The near-nullspace named by `modes`, on the function space `V`.

    Split out of `SPDAssembledPC.initialize` so that the name can be validated
    without a PETSc `PC` in hand. That matters because a `ValueError` raised
    inside a python PC callback does not reach the caller as itself - see
    `_loud`.

    Args:
      V: the function space the modes are built on.
      modes: ``"rigid"`` for the six rigid-body modes, or ``"incompressible"``
        for those plus the low-degree divergence-free fields.
      max_degree, divfree_tol: passed to `near_incompressible_modes`; ignored
        for ``"rigid"``.

    Returns:
      A Firedrake `VectorSpaceBasis`.

    Raises:
      ValueError: if `modes` is not a recognised name. ``"none"`` is handled by
        the caller, which skips this function entirely.
    """
    if modes == "rigid":
        return rigid_body_modes(
            V, rotational=True, translations=list(range(V.value_size)))
    if modes == "incompressible":
        return near_incompressible_modes(
            V, max_degree=max_degree, divfree_tol=divfree_tol)
    raise ValueError(
        f"near_nullspace must be 'none', 'rigid' or 'incompressible', "
        f"not {modes!r}")


class _AssembledBlockPC(fd.AssembledPC):
    """`AssembledPC` with an SPD flag and a selectable near-nullspace.

    This class carries two settings that are **independent of each other**, and
    it exists in this shape because they used to be tangled together.

    **The SPD flag.** Setting the PETSc MatOption MAT_SPD (for Symmetric
    Positive Definite matrices) switches the Krylov method used for eigenvalue
    estimates to CG - both in the Chebyshev smoothers and in GAMG's
    smoothed-aggregation setup - and propagates the SPD flag to the coarse-grid
    operators. All of these are benign for a genuinely SPD block, and wrong for
    a block that is not. Use it on a fieldsplit_0 block: the Stokes velocity
    block, or the gravity potential block.

    **The near-nullspace.** GAMG builds coarse spaces that reproduce whatever
    near-nullspace it is handed, so the choice must match the block's slow
    modes:

    ``"none"``
        Smoothed aggregation alone.
    ``"rigid"``
        The six rigid-body modes. The correct choice for an elasticity block at
        a moderate bulk/shear ratio.
    ``"incompressible"``
        The rigid-body modes **and** the low-degree divergence-free fields, from
        `near_incompressible_modes`. A strict superset of ``"rigid"``. Use it
        when the volumetric penalty
        $\\lambda\\int(\\nabla\\cdot u)(\\nabla\\cdot v)$ makes the
        divergence-free space the slow one, which happens as the bulk/shear
        ratio grows and equally at any large $dt/\\tau$.

    **Why the modes are built here and not passed in.** A `near_nullspace`
    supplied on an outer mixed space never reaches GAMG underneath
    `DtNTwoBlockSchurPC`, and nothing says so. Firedrake composes the basis onto
    the outer space's field index sets and `PCFIELDSPLIT` reads it back by
    querying those index sets
    (`src/ksp/pc/impls/fieldsplit/fieldsplit.c:721`, in `PCSetUp_FieldSplit`).
    `DtNTwoBlockSchurPC` registers *merged* index sets of its own, and the
    nested split inside block 0 builds fresh ones from a sub-DM, so the query
    matches nothing and the modes are silently dropped: no error, no warning,
    and the only symptom is GAMG coarsening an elasticity block on smoothed
    aggregation alone. This class stops relying on propagation. It asks its own
    DM for its own function space, builds the modes there *after* `AssembledPC`
    has assembled the block, and hangs them on the assembled matrix where GAMG
    will actually look.

    Both settings are read as PETSc options under this PC's prefix, so a driver
    can now ask for **any** combination::

        "..._pc_python_type": "gadopt.SPDAssembledPC",
        "..._spd": True,                    # default for this class
        "..._near_nullspace": "rigid",      # "none" | "rigid" | "incompressible"

    and the ``"incompressible"`` mode set takes two more::

        "..._solenoidal_max_degree": 1      # the default (before filtering)
        "..._solenoidal_divfree_tol": 1e-8  # relative L2 divergence cut

    Degree 1 already spans the complete space of linear divergence-free fields;
    raising it saturates GAMG's aggregates and can drive a `DIVERGED_NANORINF`
    unless the aggregate size is raised too - see `near_incompressible_modes`.

    `SPDAssembledPC`, `RigidBodyAssembledPC` and `NearlyIncompressibleAssembledPC`
    are siblings that only change the defaults below. They are siblings rather
    than a chain because a name asserting a property must not be a base for a
    class that switches it off: `RigidBodyAssembledPC` does not set MAT_SPD, and
    inheriting it from something called `SPDAssembledPC` would say otherwise.
    Keep using all three by name; every caller reaches them through the *string*
    in a solver-options dictionary, and a broken name there surfaces as
    `PETSc.Error: error code 101` naming nothing.

    Note:
      The two mode-carrying names default to ``spd = False``, which is what they
      did before this class absorbed them. That is deliberate: the
      published iteration counts for the near-incompressible arms were measured
      without the flag, and turning it on by default would silently invalidate
      them. Setting ``"..._spd": True`` on those subclasses is now a one-line
      change, and is expected to help on a genuinely symmetric block. Check that
      the block *is* symmetric first - a Nitsche or prestress-advection term can
      break the symmetry that MAT_SPD asserts.
    """

    #: Default for the MAT_SPD flag; overridden by the ``spd`` PETSc option.
    _spd = True
    #: Default mode set; overridden by the ``near_nullspace`` PETSc option.
    _near_nullspace = "none"
    _default_max_degree = 1
    _default_divfree_tol = 1e-8

    def initialize(self, pc: PETSc.PC):
        """Initialises the preconditioner.

        Args:
          pc: PETSc preconditioner.
        """
        super().initialize(pc)
        opts = PETSc.Options(pc.getOptionsPrefix() or "")
        mat = self.P.petscmat

        self._spd_wanted = opts.getBool("spd", self._spd)
        if self._spd_wanted:
            mat.setOption(mat.Option.SPD, True)

        modes = opts.getString("near_nullspace", self._near_nullspace)
        if modes == "none":
            return

        try:
            basis = near_nullspace_basis(
                get_function_space(pc.getDM()).collapse(), modes,
                max_degree=opts.getInt(
                    "solenoidal_max_degree", self._default_max_degree),
                divfree_tol=opts.getReal(
                    "solenoidal_divfree_tol", self._default_divfree_tol),
            )
        except ValueError as exc:
            # PETSc flattens a Python exception raised inside a python PC, so
            # the message has to be printed before it is raised - see `_loud`,
            # which records the measurement of that behaviour.
            raise _loud(exc)
        mat.setNearNullSpace(basis.nullspace())

    def update(self, pc: PETSc.PC):
        """Re-assembles the block, then puts the SPD flag back.

        **`MatAssemblyEnd` clears MAT_SPD** unless MAT_SPD_ETERNAL was set --
        PETSc `src/mat/interface/matrix.c:6345`,
        `if (!mat->spd_eternal) mat->spd = PETSC_BOOL3_UNKNOWN;`. The base class
        re-assembles into the same matrix on every update, so without this the
        flag is live for the first solve and absent from every one after it, and
        nothing says so. petsc4py exposes no `SPD_ETERNAL` option, so the flag is
        simply set again.

        The near-nullspace needs no such repair: it is an attribute of the
        matrix rather than a state flag, so re-assembly leaves it in place, and
        rebuilding the modes here would pay for them on every timestep.
        """
        super().update(pc)
        if getattr(self, "_spd_wanted", False):
            mat = self.P.petscmat
            mat.setOption(mat.Option.SPD, True)


class SPDAssembledPC(_AssembledBlockPC):
    """`_AssembledBlockPC` with the MAT_SPD flag and no near-nullspace.

    The historical name, and the defaults it always had. Equivalent to
    ``spd = True``, ``near_nullspace = "none"``. See `_AssembledBlockPC` for both
    settings and for how to override either from a solver-options dictionary.

    Use it on a block that is genuinely symmetric positive definite: the Stokes
    velocity block, or the gravity potential block, whose shift makes it
    strictly SPD.
    """

    _spd = True
    _near_nullspace = "none"


class RigidBodyAssembledPC(_AssembledBlockPC):
    """`SPDAssembledPC` defaulting to the six rigid-body modes, without MAT_SPD.

    Equivalent to `_AssembledBlockPC` with ``near_nullspace = "rigid"`` and
    ``spd = False``. See that class for why the modes are built from this PC's
    own block rather than propagated in, and for how to override either setting.

    Select it by name on whichever split holds the displacement::

        "dtn_fieldsplit_0_fieldsplit_0_pc_python_type":
            "gadopt.RigidBodyAssembledPC",

    **Naming `firedrake.AssembledPC` there instead is not a milder choice, it
    is the defect**: the block still assembles, the solve still converges, and
    the near-nullspace the caller declared is simply absent from GAMG's setup.
    """

    _spd = False
    _near_nullspace = "rigid"


class NearlyIncompressibleAssembledPC(_AssembledBlockPC):
    r"""`AssembledPC` seeding GAMG with rigid-body *and* divergence-free modes.

    The compressible internal-variable stress carries a volumetric penalty
    $\lambda\int(\nabla\cdot u)(\nabla\cdot v)$ with $\lambda =
    "bulk_shear_ratio"\times"bulk_modulus"$ (`approximations.py`,
    `InternalVariableApproximation.stress`). As the ratio grows -- towards the
    incompressible limit, and equally at any large $dt/\tau$, where the
    eliminated internal variable leaves the shear stiffness incremental while
    the volumetric one is untouched -- the operator's slow modes migrate into
    the **divergence-free** space. GAMG coarsens the slow modes onto whatever
    near-nullspace it is given, and the six rigid-body modes
    (`RigidBodyAssembledPC`) do not span that space, so smoothed aggregation
    stalls: measured on the coupled 3-D solve as `DIVERGED_ITS` at
    $K/\mu = 100$ and a walltime kill at $K/\mu = 1000$.

    This subclass hands GAMG `near_incompressible_modes` -- the rigid modes plus
    the low-degree divergence-free fields -- built from its *own* block after
    assembly, for the same reason `RigidBodyAssembledPC` does: a `near_nullspace`
    declared on an outer mixed space never reaches a nested GAMG (see that
    class). It is a strict superset of `RigidBodyAssembledPC`; where a plain
    `firedrake.AssembledPC` is used on the displacement block with no
    near-nullspace at all, it is a superset of that too.

    The number of divergence-free fields is set by the highest polynomial
    degree they carry, read as an integer PETSc option under this PC's prefix,
    with the candidates then filtered so only those still solenoidal on the
    actual (possibly curved) mesh survive -- see `near_incompressible_modes`::

        "..._solenoidal_max_degree": 1      # the default (before filtering)
        "..._solenoidal_divfree_tol": 1e-8  # relative L2 divergence cut

    Degree 1 already spans the complete space of linear divergence-free fields;
    raising it saturates GAMG's aggregates and can drive a `DIVERGED_NANORINF`
    unless the aggregate size is raised too -- see `near_incompressible_modes`.

    A finite mode set cannot span the whole (infinite-dimensional)
    divergence-free space, so this is expected to *reduce* rather than remove
    the ratio penalty; it is the cheap, adjoint-safe probe that bounds how much
    of the near-incompressibility failure is a missing near-nullspace as opposed
    to genuine saddle-point ill-conditioning, before committing to an
    augmented-Lagrangian block solve or a mixed (u, p) reformulation. Being a
    preconditioner only, it changes no residual and so leaves the taped adjoint
    untouched.

    Select it by name on whichever block holds the displacement, e.g. the
    single-field segregated solve::

        "pc_type": "python",
        "pc_python_type": "gadopt.NearlyIncompressibleAssembledPC",

    or the displacement split of the coupled solver, in place of
    `gadopt.RigidBodyAssembledPC`.
    """

    _spd = False
    _near_nullspace = "incompressible"


# ---------------------------------------------------------------------------
# Shared helpers for the preconditioners that own the `Real` block
#
# `DtNTwoBlockSchurPC` and `DtNMultiplierDenseSchurPC` both form a small dense
# object out of block-0 solves, both decide when it is stale from the solver's
# two staleness markers, and both have to name a refusal on stderr before PETSc
# flattens it. Those three concerns are written once here. The classes below
# keep their own names for them as thin delegates, because tests and callers
# read those names.
# ---------------------------------------------------------------------------
def _loud(exc):
    """Write the message to stderr, then hand the exception back to raise.

    **PETSc flattens a Python exception raised inside a python PC into
    `PETSc.Error: error code 101`** -- measured, on exactly the misuse these
    classes most expect. The exception object is then useless to whoever reads
    the log, because the text never reaches them. Printing it first puts the
    named cause directly above the 101 in the output, which is the only place
    it can still be read.

    Args:
      exc: the exception the caller is about to raise.

    Returns:
      The same exception, so the call site keeps `raise` and static analysis
      still sees a raise.
    """
    print(f"\n[{__name__}] {type(exc).__name__}: {exc}\n",
          file=sys.stderr, flush=True)
    return exc


def _gather(comm, vec, n_global):
    """Read a distributed vector of length `n_global` redundantly onto every rank.

    Zero-fill a buffer of the global length, write only the slice this rank
    owns, and `Allreduce` the sum. Nothing here assumes where the entries live,
    so it is correct under any distribution of the `Real` block, and the result
    is bit-identical on every rank because `Allreduce` returns the same value
    everywhere.

    Args:
      comm: the mpi4py communicator of the vector.
      vec: the distributed PETSc `Vec`.
      n_global: its global length, which must be the same on every rank.

    Returns:
      A numpy array of length `n_global`, identical on every rank.
    """
    buf = np.zeros(n_global)
    lo, hi = vec.owner_range
    buf[lo:hi] = vec.array_r
    out = np.zeros(n_global)
    comm.Allreduce(buf, out)
    return out


def _solver_appctx(pc):
    """The solver's application context, or an empty mapping.

    `PCBase.get_appctx` resolves the context through `pc.getDM()`, and a PETSc
    PC that Firedrake did not build carries no DM: `pc.getDM()` returns a
    wrapper around a NULL handle, and Firedrake's `dmhooks.get_appctx` then
    dereferences it and **crashes the process** with a segmentation violation
    rather than raising (measured on the bare dense `Mat` the unit tests of
    `DtNMultiplierDenseSchurPC` drive it over). So the handle test comes first
    and is not tidiness: it is what keeps a hand-built PC from killing the run.
    Reading `dm.handle` is a pure Python attribute lookup on the petsc4py
    wrapper and touches no PETSc object, so it is safe where everything else is
    not.

    Args:
      pc: PETSc preconditioner.

    Returns:
      The application context mapping, or `{}` when there is none to read.
    """
    dm = pc.getDM()
    if dm.handle == 0:
        return {}
    try:
        # The resolution itself is Firedrake's, so this helper owns nothing but
        # the NULL-DM guard above and the two empty-context cases below.
        return fd.preconditioners.base.PCBase.get_appctx(pc) or {}
    except AttributeError:
        # A Firedrake DM with no solver context pushed onto it:
        # `dmhooks.get_appctx` returns None and the `.appctx` lookup on it
        # raises. Read that as "no markers", exactly like an empty context.
        return {}


def _option_prefix_chain(pc) -> list:
    """This PC's options prefix and every shorter prefix above it.

    A PETSc option is found only under an exact prefix, and a preconditioner
    deep inside a nest carries a long one, for example
    `SelfGravitatingGIA_dtn_fieldsplit_0_condensed_fieldsplit_1_`. A rebuild
    rule is a property of the *run*, not of one split, and a driver writes it
    into the solver parameters dictionary at the top level, where Firedrake
    prepends the solver's own prefix alone (`SelfGravitatingGIA_`). Searching
    the chain of prefixes from the longest to the shortest lets one key be set
    at whichever level the caller finds natural, with the most specific
    setting winning.

    Args:
      pc: PETSc preconditioner.

    Returns:
      A list of prefix strings, longest first and the empty (global) prefix
      last. Each entry ends with `_` unless it is empty.
    """
    parts = [part for part in (pc.getOptionsPrefix() or "").split("_") if part]
    return ["".join(f"{part}_" for part in parts[:count])
            for count in range(len(parts), -1, -1)]


def _option_along_the_prefix_chain(pc, name, reader, default):
    """The first value of `name` set anywhere on this PC's prefix chain.

    Args:
      pc: PETSc preconditioner.
      name: the option name, without any prefix.
      reader: the name of the `PETSc.Options` accessor to use, for example
        `"getReal"` or `"getString"`.
      default: the value returned when no prefix on the chain carries the
        option.

    Returns:
      The option value, converted by `reader`, or `default`.
    """
    for prefix in _option_prefix_chain(pc):
        options = PETSc.Options(prefix)
        if options.hasName(name):
            return getattr(options, reader)(name)
    return default


#: The default of `gia_rebuild_every`: a state-dependent Jacobian rebuilds
#: its preconditioner pieces every 5 nonlinear solves. Measured on GIAMIP
#: Exp01 at L0 (moving coastline, Maxwell rheology, 500 yr steps): a rebuild
#: every 5 solves cut the solve time by 42 % against one per Newton iteration,
#: with the same Newton and outer iteration counts and the same state to four
#: digits (NOTES/EXP01-HANDOVER.md, section 16.13, giamip-exp01 worktree).
DEFAULT_REBUILD_EVERY = 5


def _rebuild_rule_option(pc):
    """The value of `gia_rebuild`, the one rebuild rule of the GIA solver.

    Every cached piece of the mechanics block follows this one rule: the
    condensed block-0 blocks of `CondensedBlockPC` with their two GAMG
    hierarchies (and through them the low-rank DtN columns of
    `LowRankPotentialPC`, which rebuild only when those blocks change), and
    the factored complement of the `Real` block, which two classes hold --
    `DtNMultiplierDenseSchurPC`, on block 1 of the fieldsplit, and
    `_SchurAinvBCache`, which owns the whole apply on the outer PC. One
    option and one reader keep them together. Two rules would let block 0
    and block 1 rebuild at different solves, so the effect of a lag would
    depend on how the two combine, and a campaign arm that wrote one key
    would measure a rule on one block and the default on the other.
    `selfgrav_dtn_iterative_solver_parameters` selects the cached apply
    wherever it forms the exact complement at all, and a caller reaches the
    block-1 class by passing `ainvb=False` or by naming it.

    The option is read along the whole chain of option prefixes above this
    preconditioner, so a driver can write `gia_rebuild` at the top
    level of its solver parameters dictionary and reach the class wherever the
    nest puts it.

    The lookup reads this rank's own options database, and every build it
    gates is collective, so a value that differed between ranks would deadlock.
    It cannot differ: the value comes from the solver parameters dictionary,
    which is one object on every rank. It is also rank-constant in time, so
    every caller reads it once at set-up and never per update.

    Args:
      pc: PETSc preconditioner.

    Returns:
      `"lagged"`, the default: the staleness-marker rule with the rebuild of a
      state-dependent Jacobian delayed over several nonlinear solves,
      configured by `_rebuild_lag_options`; `"per_solve"`, the
      staleness-marker rule with one build per nonlinear solve; or
      `"always"`, one build per `update`.

    Raises:
      ValueError: when the option carries any other value. A misspelled value
        that fell back to the default would make a campaign arm report the
        cost of a rule it did not run, and nothing else in the log would say
        so.
    """
    rule = _option_along_the_prefix_chain(
        pc, "gia_rebuild", "getString", "lagged")
    if rule not in ("per_solve", "always", "lagged"):
        raise _loud(ValueError(
            "gia_rebuild must be 'per_solve', 'always' or 'lagged'; "
            f"it got {rule!r}."))
    return rule


def _rebuild_lag_options(pc, rule):
    """The two settings of `gia_rebuild = lagged`, read and checked.

    A moving coastline makes the Jacobian depend on the state, so the solver
    publishes `operator_version = None`. `per_solve` then rebuilds every
    cached piece of the mechanics block once per nonlinear solve: the
    condensed block-0 blocks with their two GAMG hierarchies, and the
    complement of the `Real` block, which costs one block-0 solve per `Real`
    row (5 of the 8 block-0 solves of an early case D step). All of these are
    only a preconditioner, and the operator moves slowly (the coastline moves
    by a fraction of a facet per step), so pieces built a few solves earlier
    serve the outer FGMRES nearly as well. `lagged`, the default, rebuilds on
    the state-dependent branch only when one of two conditions holds:

    - `gia_rebuild_every = k` (an integer, at least 1, default
      `DEFAULT_REBUILD_EVERY`): `k` or more nonlinear solves have run since
      the last build. `k = 1` is `per_solve` exactly.
    - `gia_rebuild_max_outer = m` (a real, default 0, which switches
      the test off): the previous nonlinear solve took more than `m` outer
      linear iterations per Newton iteration. The solver publishes both
      counts after each solve (`gia_last_solve_linear_its` and
      `gia_last_solve_newton_its` in the application context). A lagged
      complement that has become poor shows as extra outer iterations, so this
      test rebuilds as soon as the lag starts to cost more than it saves.

    Two things end the lag at once, because there the operator jumps and does
    not drift. A changed `operator_version` (the integer branch of
    `_RebuildRule`, which a Jacobian that does not depend on the state uses)
    is never lagged. And on the state-dependent branch a changed time step
    rebuilds at the next solve: the solver publishes `operator_version = None`
    there and fingerprints no coefficient, so `_RebuildRule` records the time
    step of the solve at each build (`_published_dt`: the block's own time
    step `appctx["gia_dt"]` during a replay or an adjoint sweep, else
    `appctx["dt"]`) and compares it itself. Other coefficient
    changes on a state-dependent Jacobian do not end the lag. In case D the
    ice load changes at every step, and that slow change is what the lag is
    for.

    Both settings are refused when they are written but the rule is not
    `lagged`, for the reason `_rebuild_rule_option` refuses a misspelled
    rule: an arm that sets `k` and forgets the rule would report the cost of
    `per_solve` and nothing in the log would say so.

    Args:
      pc: PETSc preconditioner.
      rule: the value `_rebuild_rule_option` returned for the same PC.

    Returns:
      A dict with the keys `every` (int) and `max_outer` (float, 0 when the
      test is off), ready to pass to `_RebuildRule`. For a rule other than
      `lagged` it is `{"every": 1, "max_outer": 0.0}`, the `per_solve` values.

    Raises:
      ValueError: for a setting written without `lagged`, for `k < 1`, or for
        `m < 0`.
    """
    names = ("gia_rebuild_every", "gia_rebuild_max_outer")
    if rule != "lagged":
        written = [name for name in names if _option_along_the_prefix_chain(
            pc, name, "getString", None) is not None]
        if written:
            raise _loud(ValueError(
                f"{', '.join(written)} only applies with "
                f"gia_rebuild = 'lagged'; the rule is {rule!r}."))
        return {"every": 1, "max_outer": 0.0}
    every = _option_along_the_prefix_chain(
        pc, names[0], "getInt", DEFAULT_REBUILD_EVERY)
    max_outer = _option_along_the_prefix_chain(pc, names[1], "getReal", 0.0)
    if every < 1:
        raise _loud(ValueError(
            f"gia_rebuild_every must be at least 1; it got {every}."))
    if max_outer < 0:
        raise _loud(ValueError(
            "gia_rebuild_max_outer must be 0 (off) or positive; it "
            f"got {max_outer}."))
    return {"every": int(every), "max_outer": float(max_outer)}


def _published_dt(pc):
    """The time step in the solver's application context, as a float.

    The solvers publish `appctx["dt"]`, a `Constant`, a `Function` on the
    Real space or a number, and the drivers change it with `dt.assign`. The
    value is the same on every rank. `_RebuildRule` compares it between
    builds on the lagged branch, where no other marker moves when the time
    step changes.

    During a replay or an adjoint sweep the `dt` object holds the value of
    the last forward assignment, not the value of the step being solved.
    The step block of the GIA solver (low-rank or Quadrature) therefore
    binds `appctx["gia_dt"]` to the time step of its own forward solve
    around each of its solves (`gadopt.gia_step_adjoint`,
    `GIAStepBlockMixin._bound_to_block`), and that value wins when it is
    present.

    Args:
      pc: PETSc preconditioner.

    Returns:
      The effective history step h/alpha (h for BE) as a float, or `None` when the context carries none or it
      cannot be read as one number.
    """
    return _context_dt(_solver_appctx(pc))


def _context_dt(ctx):
    """The effective history step `h/alpha` that the context `ctx` publishes.

    The value `_published_dt` returns, read from an application context
    dict instead of a PC: `gia_dt` and `gia_time_alpha` (bound by a step
    block during a replay or a derivative sweep) win over the live `dt` and
    `time_alpha`.

    Args:
      ctx: An application context dict.

    Returns:
      The step as a float, or `None` when the context carries none or it
      cannot be read as one number.
    """
    dt = ctx.get("gia_dt", ctx.get("dt"))
    if dt is None:
        return None
    try:
        return float(dt) / float(ctx.get("gia_time_alpha", ctx.get("time_alpha", 1.)))
    except (TypeError, ValueError):
        return None


def _last_solve_outer_per_newton(pc):
    """Outer linear iterations per Newton iteration of the previous solve.

    `SelfGravitatingGIASolver.solve` writes the two counts into the
    application context after every nonlinear solve. They come from the SNES,
    which every rank runs collectively, so the ratio is the same on every rank
    and a rebuild decision taken from it is entered by all ranks together.

    Args:
      pc: PETSc preconditioner.

    Returns:
      The ratio as a float, or `None` when the context does not carry the
      counts (before the first solve, or a solver that does not publish them).
    """
    appctx = _solver_appctx(pc)
    linear = appctx.get("gia_last_solve_linear_its")
    newton = appctx.get("gia_last_solve_newton_its")
    if linear is None or newton is None:
        return None
    return float(linear) / max(1, int(newton))


def _tape_sweep(pc):
    """The replay or derivative sweep of the tape this solve belongs to.

    `gadopt.gia_step_adjoint.TapeSweepMarkerBlock` raises
    `gia_tape_sweep` in the application context when a replay, an adjoint
    sweep, a tangent sweep or a Hessian sweep of the tape starts. A forward run
    never moves it. Between two such sweeps the controls can change (a replay
    at a new control value), and the other markers that the rebuild rule
    reads do not show that change: `gia_solve_index` and the integer
    `operator_version` are moved only by `SelfGravitatingGIASolver.solve`,
    and the key that a step block publishes in place of the version during a
    sweep (`gadopt.gia_step_adjoint.tape_operator_version`) holds a field
    coefficient by the identity of its block variable, which a replay at a
    new control value does not change. So a changed sweep number is the
    signal that the cached pieces may describe another operator.

    The counter is the same on every rank: every rank runs the same blocks of
    the tape in the same order.

    Args:
      pc: PETSc preconditioner.

    Returns:
      The sweep number, or `None` when the context does not carry it (a
      forward run that has never been replayed, or a context without the
      solver's markers).
    """
    return _solver_appctx(pc).get("gia_tape_sweep")


def _staleness_markers(pc):
    """The solver's statement of when the mechanics block last changed.

    `operator_version` is the same value `gadopt.InternalVariableSCPC` keys its
    reassembly on, so the caches of pieces of one operator agree by
    construction. `gia_solve_index` covers the case that version cannot
    express, a Jacobian that moves inside one nonlinear solve.

    Both are rank-consistent: the version is bumped by a reduction over the
    communicator in `_refresh_operator_version`, and the solve index is
    incremented by the collective `solve()`. So the rebuild decision taken from
    these is identical on every rank and a collective rebuild is entered by all
    ranks together.

    These two are the only things the `Real`-block caches read from the
    application context, and neither is data a solve needs. That is what lets a
    context which carries neither -- the multiplier path's adjoint solve, whose
    kwargs pyadjoint strips of `appctx` -- leave the cached object in place and
    still be a correct solve.

    Args:
      pc: PETSc preconditioner.

    Returns:
      `(operator_version, solve_index, present)`. `present` is False when the
      context names neither marker, which is the signal to leave the cached
      object alone.
    """
    appctx = _solver_appctx(pc)
    present = "operator_version" in appctx or "gia_solve_index" in appctx
    solve_index = appctx.get("gia_solve_index")
    return (appctx.get("operator_version"),
            None if solve_index is None else int(solve_index),
            present)


class _RebuildRule:
    """When a cached piece of the mechanics block has to be built again.

    The rule is the solver's own statement of when its operator moved, not a
    second rule that could drift out of step with it, and it is keyed on the
    two markers rather than on the Jacobian's object state because that state
    moves at every assembly -- every Newton iteration of every solve -- while
    the operator itself moves far less often.

    Before the branches: the replay or derivative sweep of the tape the
    solve belongs to (`_tape_sweep`) differs from the one of the last build:
    rebuild. A replay at a new control value is a new operator that neither
    marker below can see, and a preconditioner built for another control
    value can make a capped outer solve return a wrong answer. Within one
    sweep the branches below decide as in a forward run.

    Three branches, in the order they are tested:

    1. `operator_version` is an integer and differs from the one the cached
       object was built at: rebuild. The solver bumps it for any change of a
       Jacobian coefficient, so this one test covers `dt.assign`, a viscosity
       field written between steps and `invalidate_jacobian` alike. A time step
       is a different operator because the effective bulk/shear ratio is
       `bulk_shear_ratio * (1 + dt/tau)`.
    2. `operator_version` is `None` -- a power law or a moving coastline,
       whose Jacobian depends on the state, so no version number can describe
       it -- and `gia_solve_index` moved: rebuild. That is one build per
       nonlinear solve, from the state the solve starts at, never one per
       Newton iteration. A context with `None` and no solve index comes from a
       solver that does not count its solves; it rebuilds at every update.
    3. The context carries neither marker: leave the cached object alone.

    Branch 2 can be lagged (`gia_rebuild = lagged`, the default, see
    `_rebuild_lag_options`): the rebuild then waits until the solve index is
    `every` solves away from the one of the last build, in either direction,
    until the previous solve took more than `max_outer` outer iterations per
    Newton iteration, or until the time step differs from the one of the last
    build. The index falls during an adjoint sweep, which is why the distance
    counts and not the signed difference (`_lag_expired`). With `every = 1`
    and `max_outer = 0` the rule is branch 2 as written above.

    This is the one rebuild rule of the GIA solver: `CondensedBlockPC` (block
    0) and the two classes that hold the `Real`-block complement (block 1)
    each build one through `from_options` and answer it at every `update`
    through `due`. Their inputs are the same rank-consistent markers, so all
    of them rebuild at the same solves.

    Args:
      every: rebuild on branch 2 only when the solve index is this many
        solves away from the one of the last build. At least 1.
      max_outer: also rebuild on branch 2 when the previous solve took more
        than this many outer linear iterations per Newton iteration. 0 turns
        the test off.
      rule: the value of `gia_rebuild`; `"always"` builds at every update
        (see `due`).
    """

    def __init__(self, every=1, max_outer=0.0, rule="per_solve"):
        self._operator_version = None
        self._solve_index = None
        self._every = int(every)
        self._max_outer = float(max_outer)
        #: The value of `gia_rebuild` this rule answers: `"always"` makes
        #: `due` build at every update; the other two values go through
        #: `moved`.
        self.rule = rule
        # The time step the current cached object was built at. Only the
        # lagged branch reads it; see `_published_dt`.
        self._dt = None
        # The tape sweep the current cached object was built in; see
        # `_tape_sweep`.
        self._sweep = None

    @classmethod
    def from_options(cls, pc):
        """The rule the options on this PC's prefix chain select.

        Every class that caches a piece of the mechanics block builds its
        rule here, so all of them read `gia_rebuild`, `gia_rebuild_every`
        and `gia_rebuild_max_outer` the same way and rebuild at the same
        solves. Read once at set-up and never per update, so the rule cannot
        drift during a march; a refused value raises before any build.

        Args:
          pc: PETSc preconditioner.

        Returns:
          A `_RebuildRule`, not yet recorded.
        """
        rule = _rebuild_rule_option(pc)
        return cls(rule=rule, **_rebuild_lag_options(pc, rule))

    def due(self, pc):
        """Whether the cached object must be built again at this update.

        `always` builds whenever the context carries a staleness marker; the
        markers are still adopted, so that a later comparison has the state
        of this build to compare against. The other two values ask `moved`.

        Args:
          pc: PETSc preconditioner.

        Returns:
          True when the caller must build again.
        """
        if self.rule == "always":
            _, _, present = _staleness_markers(pc)
            if present:
                self.record(pc)
            return present
        return self.moved(pc)

    @property
    def operator_version(self):
        """The `operator_version` the current cached object was built at."""
        return self._operator_version

    @property
    def solve_index(self):
        """The `gia_solve_index` the current cached object was built at."""
        return self._solve_index

    def record(self, pc):
        """Adopt the markers a build that is about to run will describe.

        Called before the first build rather than lazily at the first `update`,
        because a fixed-step Newtonian solver does not call `update` at all
        inside a one-step solve: the first `update` it sees belongs to the
        *second* solve, and a marker adopted there instead of compared against
        would miss a coefficient changed between the two.

        Args:
          pc: PETSc preconditioner.
        """
        self._operator_version, self._solve_index, _ = _staleness_markers(pc)
        self._dt = _published_dt(pc)
        self._sweep = _tape_sweep(pc)

    def moved(self, pc):
        """Whether the operator moved since the last recorded build.

        Updates the stored markers when it answers True, so that the next call
        compares against the build that is about to happen.

        Args:
          pc: PETSc preconditioner.

        Returns:
          True when the caller must build again.
        """
        version, solve_index, present = _staleness_markers(pc)
        if not present:
            return False
        sweep = _tape_sweep(pc)
        if sweep != self._sweep:
            # A new replay or derivative sweep of the tape: the controls may
            # have changed since the last build, and no other marker says so.
            self._operator_version = version
            self._solve_index = solve_index
            self._dt = _published_dt(pc)
            self._sweep = sweep
            return True
        if version is not None:
            # The forward run moves the version when a Jacobian coefficient
            # changes. A replay or an adjoint sweep does not touch the live
            # coefficients; there the step block publishes a key of its
            # saved coefficients in place of the version
            # (`gadopt.gia_step_adjoint.tape_operator_version`), and its
            # time step (`_published_dt`, `gia_dt`).
            if (version != self._operator_version
                    or _published_dt(pc) != self._dt):
                self._operator_version = version
                # Carry the solve index across with it, so that a later switch
                # to the state-dependent branch compares against this build and
                # not against an older one.
                self._solve_index = solve_index
                self._dt = _published_dt(pc)
                return True
            return False
        if solve_index is None or self._solve_index is None:
            # A state-dependent Jacobian from a solver that does not count its
            # solves: nothing says how far the operator moved, so rebuild at
            # every update, which is the safe answer.
            return solve_index is None
        if solve_index != self._solve_index:
            if not self._lag_expired(pc, solve_index):
                # Keep the stored index: the count of solves since the last
                # build has to keep growing until the lag expires.
                return False
            self._operator_version = version
            self._solve_index = solve_index
            self._dt = _published_dt(pc)
            return True
        return False

    def _lag_expired(self, pc, solve_index):
        """Whether a lagged complement must be rebuilt at this solve.

        Always True with the defaults, which is the unlagged `per_solve`
        rule. Every input is rank-consistent (the solve index and the SNES
        counts), so every rank takes the same decision.

        Args:
          pc: PETSc preconditioner.
          solve_index: the current `gia_solve_index`.

        The count of solves since the last build is the distance
        `|solve_index - index at last build|`, not the signed difference. A
        forward run and a replay raise the index by one per solve. An adjoint
        sweep solves the taped steps from the last to the first, and each
        step block binds the index of its own forward solve
        (`gadopt.gia_step_adjoint`), so there the index falls by one per
        solve. A signed difference is negative on that sweep, and the lag
        would never expire.

        Returns:
          True when `every` solves separate this one from the last build,
          when the time step differs from the one of the last build, or when
          the previous solve took more than `max_outer` outer iterations per
          Newton iteration.
        """
        if abs(solve_index - self._solve_index) >= self._every:
            return True
        if _published_dt(pc) != self._dt:
            return True
        if self._max_outer > 0:
            ratio = _last_solve_outer_per_newton(pc)
            if ratio is not None and ratio > self._max_outer:
                return True
        return False


class _DenseLU:
    """A factored small dense matrix, redundant on every rank.

    The blocks these preconditioners factor are tiny -- 4 rows at production
    with the low-rank representation, 76 with the multiplier one -- so the
    factorisation is done in numpy on every rank, which at that size is free
    and needs no parallel dense solver. The array it is built from comes out of
    an `Allreduce`, so it is bit-identical everywhere and the factors are too.

    **The array is scaled symmetrically by its own diagonal before it is
    factored.** The rows of the `Real` block measure different physical things
    at different scales -- a core pressure, three rotation rows, a
    centre-of-mass row, a sea-level shift, a DtN multiplier -- so the condition
    number of the raw array is dominated by the spread of those scales and says
    almost nothing about how the rows couple. With `d = sqrt(abs(diag(S)))` and
    `D = diag(d)`, this class factors `T = D^-1 S D^-1`, whose diagonal is plus
    or minus one, and reports `cond(T)`. Measured on the complements saved in
    `NOTES/frame3d/` of the `sghelichkhani/sea-level` worktree:

    ====================================  ===  ===========  ===============
    arm                                    n   cond(S)      cond(T)
    ====================================  ===  ===========  ===============
    low-rank, cap, frame on                 4  2.89e4       1.02
    low-rank, sea level, frame on           5  9.29e5       1.71
    multiplier, sea level                  77  1.24e4       90.6
    ====================================  ===  ===========  ===============

    So the whole condition number of the low-rank block is the spread of the
    row scales, and after the scaling the number describes the coupling between
    the rows and can be compared between two cases that hold different kinds of
    row. The array is at most a few dozen rows, so the scaling costs nothing.

    The absolute value is what keeps `d` real: a complement row may carry a
    negative diagonal, and the scale of that row is still its magnitude. A row
    whose diagonal is exactly zero has no known scale, so **the scaling is
    refused as a whole in that case** and the raw array is factored instead.
    The zero-pivot refusal runs on whichever array was factored and means the
    same thing either way: a diagonal scaling by strictly positive numbers
    cannot turn a singular matrix into a regular one, because
    `det T = det S / prod(d)^2`.

    Args:
      S: the dense array to factor, shape `(n, n)`.
      description: what the array is, used in the zero-pivot message so that a
        singular block names itself in the log.

    Attributes:
      condition_number: `numpy.linalg.cond` of the array that was factored, so
        the scaled one wherever the scaling applied. This is what the two
        owners of this class print.
      scaled: whether the symmetric scaling was applied. `False` says that some
        row had a zero diagonal and the condition number is the raw one.
    """

    def __init__(self, S, description):
        n = S.shape[0]
        # `d` holds the square root of each row's own scale, so that dividing
        # the array by `outer(d, d)` leaves a diagonal of plus or minus one and
        # keeps the array symmetric when it started symmetric. A single zero
        # entry makes the whole scaling undefined, so the raw array is factored
        # in that case and `scaled` records which of the two ran.
        d = np.sqrt(np.abs(np.diag(S)))
        self.scaled = bool(np.all(d > 0.0))
        self._d = d if self.scaled else None
        factored = S / np.outer(d, d) if self.scaled else S
        self.condition_number = float(np.linalg.cond(factored))
        if _HAVE_SCIPY:
            lu = _lu_factor(factored)
            # lu_factor never raises on a singular matrix -- it returns a U with
            # a zero pivot and a LinAlgWarning. Catch the zero pivot here so the
            # failure is a NAMED ValueError above the eventual PETSc 101, never a
            # silent NaN solve.
            if not np.all(np.abs(np.diag(lu[0])) > 0.0):
                raise _loud(ValueError(
                    f"the {n}x{n} {description} is singular: a zero pivot "
                    "appeared in its LU factorisation. A mode with zero scale "
                    "or a boundary with zero discrete area would do that, and "
                    "both are bugs upstream."))
            self.lu = lu
        else:  # pragma: no cover - scipy ships in the firedrake venv
            try:
                self.inv = np.linalg.inv(factored)
            except np.linalg.LinAlgError as exc:
                raise _loud(ValueError(
                    f"the {n}x{n} {description} is singular: {exc}")) from None
            self.invT = self.inv.T.copy()

    def solve(self, rhs):
        """Solve `S x = rhs`, on the original, unscaled array.

        The factors are those of `T = D^-1 S D^-1`, so `S = D T D` and the
        solve is three steps, `x = D^-1 T^-1 D^-1 rhs`: divide by `d`, apply
        the factors, divide by `d` again. The two divisions wrap both the scipy
        path and the numpy-inverse fallback, because `inv` is the inverse of
        the same scaled array.

        Args:
          rhs: a numpy array of length `n`, identical on every rank.

        Returns:
          The solution of the ORIGINAL system, a numpy array of length `n`.
        """
        if self.scaled:
            x = self._apply(rhs / self._d, trans=0)
            return x / self._d
        return self._apply(rhs, trans=0)

    def solve_transpose(self, rhs):
        """Solve `S^T x = rhs`, off the same factorisation.

        `D` is diagonal and so symmetric, which makes `S^T = D T^T D` and gives
        the transposed solve the same three steps as `solve` with the
        transposed factors.

        Args:
          rhs: a numpy array of length `n`, identical on every rank.

        Returns:
          The solution of the ORIGINAL transposed system, a numpy array of
          length `n`.
        """
        if self.scaled:
            x = self._apply(rhs / self._d, trans=1)
            return x / self._d
        return self._apply(rhs, trans=1)

    def _apply(self, rhs, trans):
        """Apply the factors of the scaled array, with no scaling around them.

        Args:
          rhs: a numpy array of length `n`.
          trans: `0` for `T x = rhs`, `1` for `T^T x = rhs`.

        Returns:
          The solution, a numpy array of length `n`.
        """
        if _HAVE_SCIPY:
            return _lu_solve(self.lu, rhs, trans=trans)
        return (self.invT if trans else self.inv) @ rhs


class _SchurAinvBCache:
    r"""The cached columns `Z = A00^{-1} A01` and the exact complement `S`.

    Installed on `DtNTwoBlockSchurPC` by the option `dtn_schur_ainvb`, and the
    owner of the apply while it is there. Write the two-block operator as

        P = [[A00, A01], [A10, A11]]

    with block 1 the `n` `Real` rows. The full Schur factorisation inverts it as

        P^{-1} = U D L,
        L = [[I, 0], [-A10 M0, I]],   D = [[M0, 0], [0, S^{-1}]],
        U = [[I, -Z], [0, I]],

    with `M0` the block-0 solve, `Z = M0 A01` and `S = A11 - A10 Z` the exact
    complement. PETSc's own `full` spends a second block-0 solve on the upper
    factor, `M0(x0 - A01 y1)`. Holding `Z` as `n` distributed vectors turns that
    solve into `n` local AXPYs, so one apply costs ONE block-0 solve.

    ## One block-0 solve per column gives both objects

    Column `k` of the complement is

        S e_k = A11 e_k - A10 (A00^{-1} A01 e_k) = A11 e_k - A10 z_k,

    and `z_k` is column `k` of `Z`. So the same solve produces both, and the
    build is `n` block-0 solves rather than the `2n` that forming `S` through
    `n` applications of PETSc's `MATSCHURCOMPLEMENT` and then solving again for
    `Z` would cost -- `MatMult_SchurComplement` computes `z_k` internally and
    discards it.

    ## What is exact and what is not

    With an exact, linear `M0` -- a `preonly` KSP over an LU -- `S` is the exact
    complement and `P^{-1} A` is the identity. At production `M0` is an FGMRES
    to a relative tolerance, which is not a linear operator, so each column is
    built with a slightly different effective inverse and both `Z` and `S` are
    approximate. That is harmless: this is a preconditioner, it changes no
    residual, and the outer FGMRES absorbs the difference. It is also why the
    block-0 tolerance matters -- the columns are only as good as the solve that
    produced them.

    ## Parallel layout

    `Z[k]` is distributed in the block-0 layout. `S`, its factors and every
    length-`n` intermediate are redundant on every rank: `n` is at most a few
    dozen, so the redundancy is free and no parallel dense solver is needed.
    The redundant values are identical everywhere because `_gather` ends in an
    `Allreduce`, and the rebuild decision is identical everywhere because both
    staleness markers are rank-consistent, so every rank enters the collective
    build together.

    ## When the cache is rebuilt

    The option `gia_rebuild` selects the rule, with the same two
    values and the same meaning they have on `DtNMultiplierDenseSchurPC`.
    `per_solve`, the default, rebuilds when `_RebuildRule` says the operator
    moved. `always` rebuilds at every `update`, which is what a moving
    coastline needs, because there the sea-level sheet follows the unknowns and the
    complement is stale before the solve that built it ends. `update` below
    carries the reasoning for each branch. Which value is cheaper at
    production scale is a measurement, which is why the rule is an option.
    The third value, `lagged`, is `per_solve` with the rebuild of a
    state-dependent Jacobian delayed over several nonlinear solves; its two
    settings and the reason for it are in `_rebuild_lag_options`.

    Args:
      pc: the outer PETSc `PC`, used for its communicator, its operator layout
        and the staleness markers on its DM.
      inner: the `PCFIELDSPLIT` the outer PC owns. The cache borrows its
        block-0 KSP and its extracted sub-matrices and never creates either.
      is0: the merged index set of the non-`Real` rows in the monolithic space.
      is1: the merged index set of the `Real` rows, in `real_fields` order.
    """

    def __init__(self, pc, inner, is0, is1):
        # The rebuild rule, read once and never re-read: the value is
        # rank-constant and constant in time, because it comes from the solver
        # parameters dictionary, which is one object on every rank. It is read
        # first, before any block-0 solve, so that a misspelled value is
        # refused before the build spends `n` solves on it. The reader is
        # shared with `DtNMultiplierDenseSchurPC`, which holds the same
        # complement on the other block-1 route.
        # The rule is read here, before any build, so a refused value
        # raises before it costs a build; `initialize`-time state is recorded
        # in `reset`.
        self._rule = _RebuildRule.from_options(pc)
        self._rebuild_rule = self._rule.rule
        self.inner = inner
        self.ksp0, self.ksp1 = inner.getFieldSplitSchurGetSubKSP()

        #: Builds over the life of this cache, `initialize` included. Tests read
        #: these four to pin the rebuild rule and the cost model; nothing in the
        #: solve path branches on any of them.
        self.build_count = 0
        self.apply_count = 0
        self.apply_transpose_count = 0
        self.block0_solve_count = 0
        #: Diagnostics of the last build, printed at every build.
        #: `condition_number` is the SCALED one, `cond(D^-1 S D^-1)` with
        #: `D` the square root of the magnitude of the diagonal of `S`, so that
        #: it describes how the `Real` rows couple and not the spread of their
        #: physical scales; see `_DenseLU` for the measurement behind that.
        self.condition_number = None
        self.relative_asymmetry = None

        self.A01, self.A10, self.A11 = self._sub_blocks()
        self._handles = self._sub_block_handles()
        self.n = self._block1_size()

        # The block vectors take their layouts from the sub-block that couples
        # them: the rows of A01 are block 0 and its columns are block 1.
        self.x0 = self.A01.createVecLeft()
        self.y0 = self.A01.createVecLeft()
        self.w0 = self.A01.createVecLeft()
        self.x1 = self.A01.createVecRight()
        self.y1 = self.A01.createVecRight()
        self.c1 = self.A01.createVecRight()
        self.e1 = self.A01.createVecRight()

        # The two scatters are PETSc's own: `PCSetUp_FieldSplit` builds each
        # ilink's scatter as `VecScatterCreate(x, ilink->is, ilink->x, NULL)`,
        # which maps the index set's entries, in its order, onto the block
        # vector's local entries in their order. The same construction here
        # keeps the block ordering of `Z` and `S` equal to the fieldsplit's.
        monolithic = pc.getOperators()[0].createVecRight()
        self.sct0 = PETSc.Scatter().create(monolithic, is0, self.x0, None)
        self.sct1 = PETSc.Scatter().create(monolithic, is1, self.x1, None)
        monolithic.destroy()

        self.Z = []
        self.S = np.zeros((self.n, self.n))
        self._factors = None
        self._rule = _RebuildRule.from_options(pc)
        self._rule.record(pc)
        self.build(pc)

    # -- the sub-matrices the fieldsplit already extracted -------------------
    def _sub_blocks(self):
        """`(A01, A10, A11)`, read off the fieldsplit's own Schur operator.

        The block-1 KSP's `Amat` is the `MATSCHURCOMPLEMENT` that
        `PCSetUp_FieldSplit` assembled out of the sub-matrices it extracted, so
        these are those very objects: no second extraction, no second set of
        matrix-free action kernels, and they are refreshed in place with
        `MAT_REUSE_MATRIX` whenever the fieldsplit sets itself up again.

        Returns:
          The `(block 0, Real)`, `(Real, block 0)` and `(Real, Real)` blocks.
        """
        schur = self.ksp1.getOperators()[0]
        if schur.getType() != "schurcomplement":
            raise _loud(ValueError(
                "dtn_schur_ainvb needs the block-1 operator to be PETSc's "
                f"MATSCHURCOMPLEMENT, but it is {schur.getType()!r}. That is "
                "what a Schur fieldsplit with "
                "dtn_pc_fieldsplit_schur_fact_type full hands block 1."))
        _A00, _Ap00, A01, A10, A11 = schur.getSchurComplementSubMatrices()
        return A01, A10, A11

    def _sub_block_handles(self):
        """The three sub-block pointers, as integers, to detect a re-extraction.

        With a matrix-free Jacobian the nonzero structure never changes, so the
        fieldsplit reuses the same `Mat` objects at every setup and these stay
        equal. A handle that does move means the fieldsplit built new objects
        and everything built from the old ones describes nothing.

        Returns:
          A tuple of three integers.
        """
        return (self.A01.handle, self.A10.handle, self.A11.handle)

    def _block1_size(self):
        """The global row count of the `Real` block, checked for consistency.

        `n` must be the GLOBAL count on every rank. Keying it on the local count
        makes a rank that owns no `Real` degree of freedom form a 0x0 complement
        and skip the collective block-0 solves while the owning rank blocks
        inside them -- the failure a 104-rank Gadi run produced for
        `DtNMultiplierDenseSchurPC`, invisible to any serial test.

        Returns:
          The number of `Real` rows.
        """
        n = self.A01.getSizes()[1][1]
        rows10 = self.A10.getSizes()[0][1]
        rows11 = self.A11.getSizes()[0][1]
        if not n == rows10 == rows11:
            raise _loud(ValueError(
                f"the Real block is {n} columns of A01, {rows10} rows of A10 "
                f"and {rows11} rows of A11; dtn_schur_ainvb needs one size."))
        return n

    # -- the build ----------------------------------------------------------
    def build(self, pc):
        """Run `n` block-0 solves and keep both `Z` and `S` from them.

        For each `Real` row `k`: form `A01 e_k` (one action of the coupling
        block), solve block 0 against it to get `z_k`, then form
        `S[:, k] = A11 e_k - A10 z_k`, which is column `k` of the exact
        complement. `n` solves, `3n` matrix-free actions of small sub-blocks and
        `n` `Allreduce`s of length `n`.

        The three cached objects -- the columns, the array and its factors --
        are replaced together at the end, so a build that raises leaves the
        previous cache whole and does not increment the counter. An
        implementation that refreshed one of the three and not another would
        still converge and would cost outer iterations for the rest of a march.

        Args:
          pc: PETSc preconditioner, for its communicator and to carry the
            failed reason of a broken-down column solve.
        """
        comm = pc.comm.tompi4py()
        n = self.n
        S = np.zeros((n, n))
        columns = []
        lo, hi = self.e1.owner_range
        for k in range(n):
            # e_k on the rank that owns global Real row k, zero elsewhere.
            self.e1.set(0.0)
            if lo <= k < hi:
                self.e1.setValue(k, 1.0)
            self.e1.assemble()
            self.A01.mult(self.e1, self.w0)
            # One block-0 solve, from a zero initial guess, is the whole cost of
            # this column. Its result is column k of Z and the only term of
            # column k of S that is not free.
            z = self.A01.createVecLeft()
            z.set(0.0)
            self.ksp0.solve(self.w0, z)
            self.block0_solve_count += 1
            # A column solve that breaks down puts a garbage vector straight
            # into Z and into S, so the rest of this operator's life runs on a
            # wrong preconditioner with no error message. The same check the
            # forward apply makes is the cheapest way to say so; it lets a
            # merely capped solve through, because an inexact column costs
            # outer iterations and not correctness.
            self._check_block0(pc)
            self.A10.mult(z, self.c1)
            self.A11.mult(self.e1, self.y1)
            self.y1.axpy(-1.0, self.c1)
            S[:, k] = _gather(comm, self.y1, n)
            columns.append(z)

        factors = _DenseLU(S, "Real-block Schur complement")
        # The old columns are dropped rather than destroyed: a test or a caller
        # may still hold a reference to one, and petsc4py frees each Vec when
        # the last reference to it goes.
        self.Z = columns
        self.S = S
        self._factors = factors
        self.build_count += 1
        scale = max(np.abs(S).max(), 1e-300)
        # The number comes off the factors, so it is the condition number of
        # the diagonally scaled array and two arms holding different kinds of
        # `Real` row can be compared by it. The asymmetry stays a measure of
        # the raw array, because that is a property of the operator and not of
        # any scaling put on it.
        self.condition_number = factors.condition_number
        self.relative_asymmetry = float(np.abs(S - S.T).max() / scale)
        PETSc.Sys.Print(
            f"    [ainvb] {n}x{n} complement and {n} cached columns from {n} "
            f"block-0 solves; scaled cond {self.condition_number:.3e}  "
            f"relative asymmetry {self.relative_asymmetry:.3e}")

    def update(self, pc):
        """Rebuild when the mechanics block moved, or when the blocks were replaced.

        Two rules, selected by the option `gia_rebuild` and read once
        in `__init__`. The default `per_solve` rebuilds when `_RebuildRule`
        says the operator moved, which is once per changed operator version
        and, for a state-dependent Jacobian, once per nonlinear solve. The
        value `always` rebuilds at every call, which is one build per outer
        linear solve and per Newton iteration; it exists for a moving
        coastline, where the sea-level sheet follows the unknowns and so sits in
        `A01`, `A10` and `A11` as well as in `A00`, and a complement formed at
        the start of a solve is stale before the solve ends.

        The value `lagged` takes the `per_solve` branch; `_RebuildRule`
        then delays the rebuild of a state-dependent Jacobian as
        `_rebuild_lag_options` describes.

        Both rules leave the cache alone when the context carries neither
        staleness marker, because such a context is the multiplier path's
        adjoint sweep and not a new state. `DtNMultiplierDenseSchurPC.update`
        makes exactly the same two branches with the same guard.

        The handle test is outside both rules: a sub-block the fieldsplit
        re-extracted into a new `Mat` makes everything built from the old
        objects describe nothing, whatever the rule says about staleness.

        Only the three sub-block handles are refreshed here. The work vectors
        and the two scatters stay as `__init__` built them, and that is safe
        because a re-extraction cannot change a LAYOUT in this solver: the two
        index sets are built once in `DtNTwoBlockSchurPC.initialize` from
        `W.field_ises` and handed to the inner fieldsplit with
        `PCFieldSplitSetIS`, so every extraction, reusing the old `Mat` objects
        or building new ones, addresses the same rows of the same mixed space
        on the same communicator. A different space or a different communicator
        is a different solver, hence a different PC and a fresh cache from
        `initialize`. Nothing in this library calls `PCFieldSplitSetIS` on a
        live PC.

        Args:
          pc: PETSc preconditioner.
        """
        A01, A10, A11 = self._sub_blocks()
        self.A01, self.A10, self.A11 = A01, A10, A11
        handles = self._sub_block_handles()
        replaced = handles != self._handles
        self._handles = handles
        # Both tests are evaluated: `due` records the markers of the build it
        # asks for, and skipping it when the handles moved would leave the rule
        # comparing against an older state.
        due = self._rule.due(pc)
        if replaced or due:
            self.build(pc)

    # -- the applies --------------------------------------------------------
    def apply(self, pc, x, y):
        """`y = P^{-1} x`, the full factorisation with the upper solve cached.

        In order: the lower factor `y0 = M0 x0`, `x1 <- x1 - A10 y0`, which is
        PETSc's `full` unchanged; the block-1 solve `y1 = S^{-1} x1`, done by
        the dense factors instead of by a Krylov method over the complement;
        and the upper factor `y0 <- y0 - Z y1`, where the second block-0 solve
        is replaced by `n` AXPYs over the cached columns.

        Args:
          pc: PETSc preconditioner.
          x: Vector the preconditioner is applied to.
          y: Vector receiving the result, not guaranteed zero on entry and
            written in full by the two reverse scatters.
        """
        comm = pc.comm.tompi4py()
        insert = PETSc.InsertMode.INSERT_VALUES
        forward = PETSc.ScatterMode.FORWARD
        reverse = PETSc.ScatterMode.REVERSE
        self.sct0.scatter(x, self.x0, insert, forward)
        self.sct1.scatter(x, self.x1, insert, forward)

        self.y0.set(0.0)
        self.ksp0.solve(self.x0, self.y0)
        self.block0_solve_count += 1
        self._check_block0(pc)

        # x1 <- x1 - A10 y0, the lower factor's correction to the Real rows.
        self.A10.mult(self.y0, self.c1)
        self.x1.axpy(-1.0, self.c1)

        # The Real block is solved redundantly in numpy and only the owned
        # slice is written back, so nothing here assumes where a Real row lives.
        s1 = self._factors.solve(_gather(comm, self.x1, self.n))
        lo, hi = self.y1.owner_range
        self.y1.array_w[:] = s1[lo:hi]

        # y0 <- y0 - sum_k s1[k] z_k. This is the upper factor: local, no
        # communication, and the block-0 solve PETSc spends here.
        self.y0.maxpy(-s1, self.Z)

        self.sct0.scatter(self.y0, y, insert, reverse)
        self.sct1.scatter(self.y1, y, insert, reverse)
        self.apply_count += 1

    def applyTranspose(self, pc, x, y):
        r"""`y = P^{-T} x`, which is one transpose solve and not PETSc's two.

        Transposing the product gives `P^{-T} = L^T D^T U^T`, whose two block-0
        transpose solves merge into one by linearity:

            w1 = x1 - Z^T x0,   y1 = S^{-T} w1,   y0 = M0^T (x0 - A10^T y1).

        The columns of `Z` enter as inner products here (`VecMDot`) where the
        forward apply used them as update directions (`VecMAXPY`), the dense
        factors are used transposed, and `A10` acts through `multTranspose`.
        PETSc's own transpose does not use the cached columns at all and pays
        two transpose solves.

        Args:
          pc: PETSc preconditioner.
          x: Vector the preconditioner is applied to.
          y: Vector receiving the result.
        """
        comm = pc.comm.tompi4py()
        insert = PETSc.InsertMode.INSERT_VALUES
        forward = PETSc.ScatterMode.FORWARD
        reverse = PETSc.ScatterMode.REVERSE
        self.sct0.scatter(x, self.x0, insert, forward)
        self.sct1.scatter(x, self.x1, insert, forward)

        # Z^T x0 in one collective reduction, in place of the transpose solve
        # PETSc spends on `A01^T A00^{-T} x0`, which is the same vector.
        w1 = _gather(comm, self.x1, self.n) - np.asarray(self.x0.mDot(self.Z))
        t1 = self._factors.solve_transpose(w1)
        lo, hi = self.y1.owner_range
        self.y1.array_w[:] = t1[lo:hi]

        # w0 <- x0 - A10^T y1, the single right-hand side of the one solve.
        self.A10.multTranspose(self.y1, self.w0)
        self.w0.aypx(-1.0, self.x0)
        self.y0.set(0.0)
        self._solve_transpose_block0()
        self.block0_solve_count += 1
        self._check_block0(pc)

        self.sct0.scatter(self.y0, y, insert, reverse)
        self.sct1.scatter(self.y1, y, insert, reverse)
        self.apply_transpose_count += 1

    def _solve_transpose_block0(self):
        """`y0 = M0^T w0`, or a named refusal when block 0 has no transpose.

        `KSPSolveTranspose` on the block-0 KSP reaches `PCApplyTranspose` on its
        preconditioner, and the production one, `gadopt.CondensedBlockPC`, has
        none by design. Without this wrap the log carries a bare PETSc error
        code from two levels down and names nothing the reader can act on.
        """
        # Read the block-0 preconditioner's identity before the solve, so that
        # the message is assembled from objects no failed solve has touched.
        pc0 = self.ksp0.getPC()
        name = pc0.getType()
        if name == PETSc.PC.Type.PYTHON:
            name = f"{name} ({type(pc0.getPythonContext()).__name__})"
        try:
            self.ksp0.solveTranspose(self.w0, self.y0)
        except PETSc.Error:
            raise _loud(NotImplementedError(
                "the transpose of the dtn_schur_ainvb apply needs a transpose "
                f"solve of block 0, and its preconditioner ({name}) has none. "
                "gadopt.CondensedBlockPC refuses the transpose application by "
                "design. An adjoint solve does not come this way: pyadjoint "
                "solves adjoint(J) with the forward options, so it reaches the "
                "forward apply over the transposed operator.")) from None

    def _check_block0(self, pc):
        """Mirror `KSPCheckSolve`: a diverged block 0 must stop the outer solve.

        A negative converged reason means the solve failed. Telling the outer PC
        makes the outer Krylov exit `DIVERGED_PC_FAILED` instead of iterating on
        a vector of NaNs.

        The iteration cap is excluded, exactly as PETSc's own `KSPCheckSolve`
        excludes it (`src/ksp/ksp/interface/iterativ.c`: `reason < 0 && reason
        != KSP_DIVERGED_ITS`; petsc4py spells that reason `DIVERGED_MAX_IT` and
        it is -3 either way). Block 0 is an inner solve of a preconditioner, so
        stopping it at `block0_max_it` is a budget the preset sets on purpose
        and not a breakdown: the outer FGMRES is flexible and absorbs the
        resulting inexactness in extra outer iterations. Flagging it would be
        worse than useless, because the flag is sticky -- `PCSetUp` never clears
        `pc->failedreason` and `KSPSetUp` reads it
        (`src/ksp/ksp/interface/itfunc.c`) -- so the step that hits the cap
        would succeed and the NEXT step would die at setup after zero nonlinear
        iterations, with a message naming nothing about block 0.

        Args:
          pc: PETSc preconditioner.
        """
        reason = self.ksp0.getConvergedReason()
        if reason < 0 and reason != PETSc.KSP.ConvergedReason.DIVERGED_MAX_IT:
            pc.setFailedReason(PETSc.PC.FailedReason.SUBPC_ERROR)

    def view(self, viewer):
        """Print what is cached and what is consequently never solved.

        Args:
          viewer: an ASCII PETSc viewer.
        """
        viewer.printfASCII(
            f"cached A00^-1 A01: {self.n} Real rows, {self.build_count} "
            f"builds, last build scaled cond {self.condition_number:.3e}, relative "
            f"asymmetry {self.relative_asymmetry:.3e}\n")
        viewer.printfASCII(
            "block 1 solved by the dense LU of the exact complement; "
            "dtn_fieldsplit_1_ is not solved\n")


class DtNTwoBlockSchurPC(fd.PCBase):
    """Schur fieldsplit whose two blocks are described by index sets.

    The gravitational Poisson solver gives every treated angular mode its own
    scalar Real-space sub-field, so its mixed space carries 1 + n fields (plus
    a cross-mesh dummy where one is used). PETSc enumerates the sub-fields of
    the DM before grouping them and refuses more than 128 of them
    (`PCFieldSplitSetDefaults`: "Cannot currently support N > 128 fields"),
    which caps the coupled DtN solve at a truncation of L = 6 on a two-boundary
    shell. That enumeration is only reached when no split has been registered
    yet, so registering the two blocks directly as index sets - the potential
    (and dummy) degrees of freedom in one, every multiplier degree of freedom
    in the other - bypasses it, leaving the Schur factorisation, the potential
    block solver and the multiplier solve exactly as they are below the cap.
    Only the description of which degrees of freedom belong to which block
    changes; the weak form, the mixed space and the taped variational problem
    are untouched, so the adjoint is unaffected.

    The two blocks are found by introspecting the mixed space of the operator
    for its Real sub-fields, never from the application context, which pyadjoint
    drops from the kwargs of the adjoint solve on the multiplier path (the
    low-rank path supplies it through `LowRankVariationalSolver`'s
    `adj_kwargs`, and this class does not need it there either).

    Options for the inner fieldsplit are read under a `dtn_` prefix, e.g.
    `Gravity_dtn_fieldsplit_0_ksp_type`. Never supply `pc_fieldsplit_%d_fields`
    options there: the splits are already defined and the field lists would be
    silently ignored.

    Users can provide this class as a `pc_python_type` entry to a PETSc solver
    option dictionary; the preconditioning operator must be matrix-free.

    ## `update` is a no-op, and a state-dependent Jacobian is still followed

    `update` does nothing because the only thing this class owns is the pair of
    index sets, and those do not change. That is not the same as freezing the
    nested preconditioner. The inner fieldsplit is a separate PETSc object that
    keeps its own setup state against the preconditioning matrix's object
    state, and `PCApply` calls `PCSetUp` on it first
    (`petsc/src/ksp/pc/interface/precon.c:542`). Every Newton iteration
    assembles the matrix-free Jacobian, `MatAssemblyEnd` moves the outer `Mat`'s
    object state, and `PCSetUp_FieldSplit` therefore re-extracts its sub-matrices
    with `MAT_REUSE_MATRIX`; Firedrake's `createSubMatrix` assembles into the
    reused sub-matrix, which moves every sub-matrix's state in turn, so every
    sub-preconditioner's `update` runs once per Newton iteration.

    Measured on the 2-D annulus at exponent 3 and transition stress 1e-3
    (`NOTES/PLAN-POWER-LAW-SELFGRAVITY.md` section 2): `InternalVariableSCPC`,
    `SPDAssembledPC` on the potential block and `DtNMultiplierDenseSchurPC` are
    all updated at every Newton iteration, and `InternalVariableSCPC.
    assembly_count` equals the Newton iteration count of the solve. So a
    state-dependent Jacobian is a supported configuration of this class, and
    `SelfGravitatingGIASolver` runs a power law on it.

    Two consequences worth knowing before tuning anything:

    - **`snes_lag_preconditioner` and `ksp_reuse_preconditioner` reach only this
      python PC.** `PCSetReusePreconditioner` sets a flag on the outer PC alone
      (`precon.c:1338-1346`) and `PCPYTHON` composes no
      `PCSetReusePreconditioner_C`, so the inner fieldsplit sees only its own
      flag and re-runs its setup inside `apply` whenever the Jacobian's object
      state changed, whatever lag the outer PC carries. Measured: with
      `snes_lag_preconditioner -2` the outer `update` never runs again and
      `InternalVariableSCPC.update` still runs at every Newton iteration.
      `snes_lag_jacobian` is the setting that lags the nested preconditioner,
      because it stops the state bump at its source.
    - **Every assembled sub-block is reassembled at every Newton iteration**,
      the constant potential block included: `AssembledPC.update` reassembles
      unconditionally. That work is correct and wasted, and how much it costs
      at production rank counts belongs to the 3-D measurement (parent plan
      S4).

    The gravitational Poisson solver is the special case where nothing is ever
    rebuilt, because its Jacobian is constant by construction (see `update`).

    ## `dtn_schur_ainvb`: one block-0 solve per apply instead of two

    The boolean option `<prefix>dtn_schur_ainvb`, off by default, makes this
    class own the apply instead of delegating it. The inner fieldsplit stays
    and keeps doing what it does well -- the two index sets, the sub-matrix
    extraction, the block-0 KSP with its `dtn_fieldsplit_0_` prefix and its
    sub-DM -- and the private `_SchurAinvBCache` runs the arithmetic on it.
    At every operator change the cache spends `n` block-0 solves, one per
    `Real` row, and keeps from them both the columns `Z = A00^{-1} A01` and the
    exact complement `S = A11 - A10 Z`. Each apply then costs ONE block-0 solve
    where `pc_fieldsplit_schur_fact_type full` costs two, and block 1 is solved
    by the dense factors of `S` rather than by a Krylov method, so the block-0
    cost of one outer solve is `n * builds + outer iterations`. The option is
    read once in `initialize`; changing it afterwards has no effect, like every
    other option of this class.

    `pc_fieldsplit_schur_fact_type: lower` reaches the same one block-0 solve
    per apply on the delegating path, which is why
    `selfgrav_dtn_iterative_solver_parameters` writes it when this option is
    off. The two are alternatives: `lower` gets there by spending more outer
    iterations (14 against `full`'s 8 over the same four solves) and the cached
    apply gets there while keeping `full`'s count: 16.78 s per warm 100 yr step
    at 96 ranks with 2 outer iterations, against the delegating path's 25.6 s
    with 3 (arms Z2 and Z1 of job 179510821), and 45 min 44 s against 1 h 18 32
    over the full Spada ladder (job 179511971 against 179496714). The earlier
    pair, arm W1's 47.5 s against arm B4's 88.2 (jobs 179402871 and 179385036),
    measures the same two routes with the four-iteration CG on the displacement
    split, which the preset no longer writes.

    Three things are refused under the option, each before the first block-0
    solve and each named on stderr first: any factorisation type other than
    `full`, because the apply IS `full` and an arm that asked for `lower` would
    believe it measured `lower`; a block-1 KSP that is not `preonly` with
    `pc_type none`, because that block is never solved and a configuration that
    is written and silently unused is unreadable afterwards in a cost model;
    and the transpose apply when block 0 has no transpose solve, which is the
    production case.

    **Under the option the lag settings above change meaning.** The inner
    fieldsplit's setup does not happen inside `apply`, because nothing calls
    `PCApply` on it; `update` runs it instead. So a lagged outer python PC
    freezes the whole nested preconditioner, `gadopt.CondensedBlockPC`
    included, where on the delegating path it freezes nothing below this class.
    """

    needs_python_pmat = True

    def initialize(self, pc: PETSc.PC):
        """Initialises the preconditioner.

        Builds the two index sets and the inner fieldsplit, threads the sub-DMs
        that let the sub-preconditioners resolve their contexts, and -- when
        `dtn_schur_ainvb` is set -- checks the configuration the cached apply
        needs and builds the cache. The build's first block-0 solve reaches the
        block-0 preconditioner through the sub-DM threaded just before, which is
        the same order the delegating path reaches it in.

        Args:
          pc: PETSc preconditioner.
        """
        A, P = pc.getOperators()
        ctx = P.getPythonContext()
        W = ctx.a.arguments()[0].function_space()

        real = [i for i, V in enumerate(W)
                if V.ufl_element().family() == "Real"]
        if not real:
            raise _loud(ValueError(
                f"{type(self).__name__} needs Real sub-fields to split off, "
                "but the mixed space has none; use a plain fieldsplit."))
        i_R, n = real[0], len(real)
        # Anything but a contiguous trailing run of Real sub-fields would
        # leave sub-fields out of both blocks - a silently wrong split.
        if real != list(range(i_R, len(W))):
            raise _loud(ValueError(
                f"{type(self).__name__} requires the Real sub-fields to be "
                f"contiguous and last, but sub-fields {real} of {len(W)} are "
                "Real."))
        if i_R == 0:
            raise _loud(ValueError(
                f"{type(self).__name__} requires at least one non-Real "
                "sub-field to form the first block, but sub-field 0 is Real."))

        # field_ises is Firedrake's own authority on where each sub-field lives
        # in the monolithic row space, and the merged sets are exact in-order
        # concatenations of them, which is what lets the matrix-free submatrix
        # extraction recognise them as whole fields.
        field_ises = W.field_ises

        def merge(ises):
            indices = np.concatenate([iset.getIndices() for iset in ises])
            return PETSc.IS().createGeneral(
                indices.astype(PETSc.IntType), comm=pc.comm)

        is0 = merge(field_ises[:i_R])
        is1 = merge(field_ises[i_R:i_R + n])

        inner_prefix = (pc.getOptionsPrefix() or "") + "dtn_"
        inner = PETSc.PC().create(comm=pc.comm)
        inner.incrementTabLevel(1, parent=pc)
        inner.setOptionsPrefix(inner_prefix)
        inner.setOperators(A, P)
        inner.setType(PETSc.PC.Type.FIELDSPLIT)
        inner.setFieldSplitIS(("0", is0), ("1", is1))
        inner.setFieldSplitType(PETSc.PC.CompositeType.SCHUR)
        inner.setFromOptions()
        inner.setUp()

        # Pre-registering the index sets skips the branch of
        # PCFieldSplitSetDefaults that would otherwise hand each sub-KSP a
        # sub-DM, and AssembledPC (hence SPDAssembledPC) resolves its function
        # space and its split solver context through that DM. Thread it on by
        # hand: createSubDM invokes Firedrake's own hook, which pushes the
        # split context onto the new DM as a side effect. The DM is left
        # inactive so that KSPSetUp does not try to build operators from it.
        ksp_potential, ksp_real = inner.getFieldSplitSchurGetSubKSP()
        # `createSubDM` invokes Firedrake's own hook, which dereferences the DM
        # without testing it. On a PC that Firedrake did not build, `getDM()`
        # returns a wrapper around a NULL handle and the call ends in a
        # segmentation violation instead of an error. Reading `.handle` is a
        # pure Python attribute lookup and touches no PETSc object.
        if pc.getDM().handle == 0:
            raise _loud(ValueError(
                f"{type(self).__name__} needs the DM Firedrake attaches to a "
                "solver's PC, so that it can thread a sub-DM onto block 0; "
                "this PC carries none."))
        _, subdm = pc.getDM().createSubDM(list(range(i_R)))
        ksp_potential.setDM(subdm)
        ksp_potential.setDMActive(PETSc.KSP.DMActive.ALL, False)
        # **And the same for the multiplier KSP when its PC uses the DM.** A
        # `PCBase` subclass resolves its appctx through `pc.getDM()` and needs
        # the split context. `pc_type: none` does not use a DM and must not ask
        # Firedrake to split one: a taped linear residual can contain
        # `Action(MatrixBase, u)`, which Firedrake cannot split when `u` is a
        # cross-mesh Real field. Both shipped low-rank presets use `none` here.
        #
        # Without the DM on an active block-1 PC, the recorded symptom is
        # `AttributeError: 'NoneType' object has no attribute 'appctx'`. It does
        # not name this preconditioner or the faulty block. Reverting these
        # three lines and running
        # `tests/unit/test_dtn_multiplier_pc.py::TestTheSolveAgrees` gives a
        # SEGMENTATION FAULT (exit 139), not a Python exception**. This DM makes
        # `DtNMultiplierDiagPC` available when the caller selects it.
        if ksp_real.getPC().getType() != PETSc.PC.Type.NONE:
            _, subdm_real = pc.getDM().createSubDM(
                list(range(i_R, len(W))))
            ksp_real.setDM(subdm_real)
            ksp_real.setDMActive(PETSc.KSP.DMActive.ALL, False)

        self.pc = inner
        #: The `Z`/`S` cache when `dtn_schur_ainvb` is set, `None` otherwise.
        #: Its absence is what selects the delegating apply below.
        self.ainvb = None
        if not PETSc.Options(pc.getOptionsPrefix() or "").getBool(
                "dtn_schur_ainvb", False):
            return

        # The cached apply IS the full factorisation with the upper factor's
        # block-0 solve replaced by the stored columns, so an arm that asked
        # for a partial factorisation and got this one would believe it
        # measured something it did not run. PETSc's own default is `full`, so
        # an unset key passes.
        fact_type = PETSc.Options(inner_prefix).getString(
            "pc_fieldsplit_schur_fact_type", "full")
        if fact_type.lower() != "full":
            raise _loud(ValueError(
                f"dtn_schur_ainvb implements pc_fieldsplit_schur_fact_type "
                f"full with the second block-0 solve replaced by the cached "
                f"columns A00^-1 A01, but {inner_prefix}"
                f"pc_fieldsplit_schur_fact_type is {fact_type!r}. An arm that "
                "wants lower, upper or diag must leave dtn_schur_ainvb off."))
        # Block 1 is solved by the factors of the exact complement, so its KSP
        # is never entered. A Krylov method left configured there means
        # something specific in every other arm -- its converged-reason lines
        # are half of the block-application cost model -- and one that is
        # configured and silently never run makes a campaign's numbers
        # unreadable after the fact.
        if (ksp_real.getType() != PETSc.KSP.Type.PREONLY
                or ksp_real.getPC().getType() != PETSc.PC.Type.NONE):
            raise _loud(ValueError(
                "dtn_schur_ainvb solves block 1 with its own dense factors of "
                "the exact complement, so the block-1 KSP is never entered; "
                f"set dtn_fieldsplit_1_ksp_type preonly and "
                f"dtn_fieldsplit_1_pc_type none, not "
                f"{ksp_real.getType()!r} and "
                f"{ksp_real.getPC().getType()!r}."))
        self.ainvb = _SchurAinvBCache(pc, inner, is0, is1)

    def update(self, pc: PETSc.PC):
        """Updates the preconditioner state.

        On the delegating path there is nothing to do; see below. Under
        `dtn_schur_ainvb` this method carries the whole of the setup that the
        delegating path gets for free, in two steps.

        **`self.pc.setUp()` first, and it is not a formality.** On the
        delegating path `PCApply` on the inner fieldsplit calls `PCSetUp` on it,
        which re-extracts the sub-matrices with `MAT_REUSE_MATRIX`, and
        Firedrake's `createSubMatrix` assembles into the reused target, which
        moves every sub-block's object state, which is what makes every
        sub-preconditioner's `update` run. Under the option nothing calls
        `PCApply` on the inner fieldsplit, so without this call the block-0
        sub-operator's state never moves, `gadopt.CondensedBlockPC` keeps the
        blocks of the first Jacobian for the whole march, every answer stays
        right and only the iteration count says so. `PCSetUp` compares the
        stored matrix state with the current one and returns at once when they
        agree, so the call costs nothing when nothing moved.

        Then the cache decides whether to rebuild, from the solver's two
        staleness markers.

        **On the delegating path there is nothing to do.** This class owns the
        two index sets and nothing else, and the index sets are a property of
        the mixed space, so a repeated setup can only rebuild what is already
        held. Everything that does depend on the operator lives in the inner
        fieldsplit, which keeps its own setup state and rebuilds itself inside
        `apply`; the class docstring gives the mechanism and the measurement.
        So doing nothing is correct for a state-dependent Jacobian as well as
        for a constant one.

        For the gravitational Poisson solver nothing anywhere is rebuilt,
        because that Jacobian is constant by construction: the density and the
        gravitational constant enter the residual only through terms linear in
        the test function, so they vanish under differentiation, and every
        remaining coefficient (the Robin shift, the DtN eigenvalues and the
        constraint-row scalings) is fixed when the form is built.

        Args:
          pc: PETSc preconditioner.
        """
        if self.ainvb is None:
            return
        self.pc.setUp()
        self.ainvb.update(pc)

    def apply(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec):
        """Applies the inner fieldsplit, or the cached two-block apply.

        Args:
          pc: PETSc preconditioner.
          x: Vector the preconditioner is applied to.
          y: Vector receiving the result.
        """
        if self.ainvb is None:
            self.pc.apply(x, y)
        else:
            self.ainvb.apply(pc, x, y)

    def applyTranspose(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec):
        """Applies the transpose of the inner fieldsplit, or of the cached apply.

        Args:
          pc: PETSc preconditioner.
          x: Vector the preconditioner is applied to.
          y: Vector receiving the result.
        """
        if self.ainvb is None:
            self.pc.applyTranspose(x, y)
        else:
            self.ainvb.applyTranspose(pc, x, y)

    def view(self, pc: PETSc.PC, viewer=None):
        """Prints a description of the preconditioner.

        Args:
          pc: PETSc preconditioner.
          viewer: PETSc viewer.
        """
        super().view(pc, viewer)
        # The base class quietly returns on a missing or non-ASCII viewer, so
        # repeat its test before writing anything of our own.
        if viewer is None or viewer.getType() != PETSc.Viewer.Type.ASCII:
            return
        if hasattr(self, "pc"):
            viewer.printfASCII("Two-block Schur fieldsplit defined by index sets\n")
            self.pc.view(viewer)
        if getattr(self, "ainvb", None) is not None:
            self.ainvb.view(viewer)


class _RealBlockPCBase(fd.preconditioners.base.PCBase):
    """Shared plumbing for the two multiplier preconditioners.

    The multiplier block is tiny -- 72 `Real` fields at L = 5, 75 with rotation
    -- so the linear algebra is done in numpy redundantly on every rank, which
    for a 75x75 problem is free and avoids needing a parallel dense solver.

    **The arithmetic here is layout-agnostic and nothing in it assumes where
    the `Real` dofs live.** `_gather` zero-fills, writes only its own
    `[lo:hi]` slice and `Allreduce`s; `apply` writes only the local owned slice
    of the redundantly-computed solution. Both are correct under *any*
    distribution, including a future Firedrake that scatters the `Real` block
    across ranks. That today every `Real` dof happens to sit on rank 0
    (measured: at 48 ranks the block-1 index set is 75 contiguous entries all
    owned by rank 0) is **descriptive performance context, not a load-bearing
    invariant** -- recorded that way so nobody "fixes" correct code.

    The one genuine ordering dependency is global-dof order against
    `multiplier_keys` order, which the merged index set supplies and which
    the GIA solver pins by putting its `Real` fields contiguous and last.

    Neither ever asks anyone to assemble or differentiate anything on the
    `Real` space, which is what lets them work where `jacobi`, `selfp`,
    `AssembledPC` and `-pc_fieldsplit_schur_precondition full` all fail. Those
    four are dead for reasons that are properties of the *route*, not of the
    object; see `DtNTwoBlockSchurPC` and the record in the B2 probe.
    """

    def initialize(self, pc):
        raise NotImplementedError

    def update(self, pc):
        """The base does nothing; a subclass whose data moves overrides this.

        `DtNMultiplierDiagPC` needs no rebuild under any rheology. Its data is
        the exact block-1 diagonal, built from three contributions and none of
        them a function of the displacement or the internal variables:
        `theta_psi` (the row scaling, made of `scaling_factor`, `B_mu` and
        `Lambda`), the DtN mode scale times the discrete boundary area, and the
        rotation rows' `_theta_rot * _closure_constant` (made of `Omega_sq` and
        the rotation moments). So the diagonal is the same matrix at every
        Newton iteration of a power-law solve as it is at the first.

        `DtNMultiplierDenseSchurPC` does have data that moves, because its
        complement is formed from the block-0 operator, and it overrides this
        method with its own rebuild rule.

        Args:
          pc: PETSc preconditioner.
        """

    #: The module-level `_loud` under this class's own name, so that this class
    #: and its subclasses keep writing their refusals as `raise self._loud(...)`.
    _loud = staticmethod(_loud)

    def _gather(self, comm, vec, n_global):
        """Read a distributed vector redundantly onto every rank.

        Args:
          comm: the mpi4py communicator of the vector.
          vec: the distributed PETSc `Vec`.
          n_global: its global length.

        Returns:
          A numpy array of length `n_global`, identical on every rank.
        """
        return _gather(comm, vec, n_global)

    def apply(self, pc, x, y):
        self._apply(pc, x, y, self._solve)

    def applyTranspose(self, pc, x, y):
        """Precondition with S^T, not S.

        The adjoint inner solve calls `applyTranspose`. For a symmetric block --
        the exact diagonal -- S^T = S and the default forwards to `_solve`. A PC
        whose block is asymmetric -- the dense Schur complement, whose relative
        asymmetry is ~0.34 by construction -- must override `_solve_transpose` to
        solve S^T x = b. If it does not, the adjoint solve is preconditioned by
        the wrong operator: still a valid preconditioner in the sense that it
        changes no residual, but a poor one, so the outer Krylov pays for it.
        """
        self._apply(pc, x, y, self._solve_transpose)

    def _apply(self, pc, x, y, solve):
        comm = pc.comm.tompi4py()
        rhs = self._gather(comm, x, self._n)
        sol = solve(rhs)
        lo, hi = y.owner_range
        y.array_w[:] = sol[lo:hi]

    def _solve(self, rhs):
        raise NotImplementedError

    def _solve_transpose(self, rhs):
        """Solve S^T x = rhs. A symmetric block inherits the forward solve.

        Backward-compatible default: `DtNMultiplierDiagPC`'s block is diagonal,
        hence symmetric, so its transpose solve is its forward solve unchanged.
        """
        return self._solve(rhs)

    def view(self, pc, viewer=None):
        super().view(pc, viewer)
        if viewer is not None:
            viewer.printfASCII(f"{type(self).__name__} on {self._n} Real rows\n")


class DtNMultiplierDiagPC(_RealBlockPCBase):
    r"""Invert the multiplier block's diagonal exactly. It is diagonal, and known.

    **Opt-in. This class is no preset's default.** `DtNMultiplierDenseSchurPC`
    is what `selfgrav_dtn_iterative_solver_parameters` selects on the low-rank
    representation, because the exact complement is 4 columns there and the
    diagonal misses the Schur correction; this one has never been measured
    against it on a production system. Select it by name::

        "dtn_fieldsplit_1_pc_type": "python",
        "dtn_fieldsplit_1_pc_python_type": "gadopt.DtNMultiplierDiagPC",

    The `(c, c)` entries are exact and readable straight off the form as
    `-theta_psi * scale_k * A_h` (`DtNGravityForm.multiplier_diagonal`, which
    derives the sign and the discrete area there), with no assembly and no
    `MatGetDiagonal`. Setup cost is therefore *nothing* -- no block-0 solves, no
    factorisation -- which is what makes this the one to reach for first.

    **The diagonal is independent of the rheology**, so this preconditioner
    serves a power law with no rebuild rule and no refusal. Its three
    contributions are `theta_psi` (from `scaling_factor`, `B_mu` and `Lambda`),
    the mode scale times the discrete boundary area, and the rotation rows'
    closure constant (from `Omega_sq` and the rotation moments); none of them
    is a function of the displacement or of the internal variables, so the
    exact diagonal at Newton iteration k is the exact diagonal at iteration 0.

    What it misses is the Schur correction `C A00^{-1} B`, the DtN feedback
    through the potential, which is small for a boundary stood off to 2 Re and
    smaller for higher modes. So it is an approximate inverse of S, not an
    exact one, and it is only ever used as a preconditioner.

    ## Scoped to `SelfGravitatingGIASolver`. Not for `GravitySolver`.

    `DtNTwoBlockSchurPC` serves two solvers and **their block-1 rows carry
    different scalings**: the coupled solver multiplies every constraint row by
    `theta_psi`, `GravitySolver` leaves them unscaled. So one diagonal cannot
    serve both, and if this ever becomes a default it must be wired **per
    solver**, not on the shared preconditioner.

    Two independent reasons to leave the gravity-alone path at `pc_type: none`,
    both measured rather than argued:

    1. **The diagonal differs.** `gadopt/gravity_solver.py` applies no row
       scaling, so its `(c,c)` entries are `-scale_k * A_h` with no `theta_psi`.
       Using the coupled diagonal there would be wrong by that factor.
    2. **That path owns the shipped, verified adjoint**
       (`tests/unit/test_gravity_adjoint.py`), and it is *not* the deferred
       one -- while this class takes its diagonal from the **appctx**, which
       `DtNTwoBlockSchurPC`'s own docstring records pyadjoint **dropping from
       the kwargs of the adjoint solve** on that path (the low-rank path
       supplies it through `LowRankVariationalSolver`'s `adj_kwargs`; the
       multiplier path does not). That is precisely why that class
       introspects the operator instead of using appctx. An appctx-carried
       diagonal is therefore the wrong mechanism on the one path with a live
       adjoint, and no guard in this class can see the difference: the count is
       right, the forward solve is right, and the failure appears only on a
       taped replay.

    `GravitySolver` supplies no `dtn_block1_diagonal` at all, so selecting this
    preconditioner there fails rather than degrading -- but **measured, it
    fails as a bare `PETSc.Error: error code 101`**, naming neither this class
    nor the missing key, because the `ValueError` below is raised inside a
    python PC and PETSc flattens it. That is the same unhelpful failure mode
    recorded elsewhere in this project, and it is another reason the wiring
    must be per solver rather than shared. Anyone wiring it for that solver must supply the **unscaled**
    diagonal and must first establish what happens to appctx under `pyadjoint`.

    For the coupled solver the same appctx caveat applies to *its* adjoint,
    which is deferred by decision. The failure mode is a loud `ValueError`
    naming the trap, never a silent zero.

    The diagonal is taken from the appctx under `dtn_block1_diagonal`, which
    the caller supplies (no G-ADOPT solver publishes it; the self-gravitating
    GIA solver uses `DtNMultiplierDenseSchurPC` on this block); reaching it
    requires the sub-DM this module threads onto the multiplier KSP.

    Measured on the 3-D coarse coupled system: block-0 applications 111 -> 48,
    wall time 1.8x. Those figures come from the B2 probe and are **not** yet
    reproduced by a shipped-code verification run.
    """

    _prefix = "dtn_multiplier_diag_"

    def initialize(self, pc):
        appctx = self.get_appctx(pc)
        diag = appctx.get("dtn_block1_diagonal")
        if diag is None:
            raise self._loud(ValueError(
                "DtNMultiplierDiagPC needs the block-1 diagonal in the "
                "appctx under 'dtn_block1_diagonal'. No G-ADOPT solver "
                "supplies it; a caller assembling this system by hand must "
                "pass appctx={'dtn_block1_diagonal': ...} with one entry per "
                "Real sub-field: DtN multipliers, optional core pressure, then "
                "any rotation rows.\n"
                "Two common causes, and the second is not a mistake in your "
                "options:\n"
                "  * this is GravitySolver, which supplies no diagonal and "
                "whose rows are UNSCALED - see the class docstring; that path "
                "is deliberately left at pc_type: none.\n"
                "  * this is an ADJOINT solve on the multiplier path. pyadjoint "
                "drops appctx from the kwargs of that adjoint solve (see "
                "DtNTwoBlockSchurPC), so a preconditioner that reads appctx "
                "cannot be used on its taped replay; the low-rank path "
                "supplies the context through LowRankVariationalSolver's "
                "adj_kwargs. This is a loud failure by design; it must never "
                "become a silent zero diagonal."))
        A, _ = pc.getOperators()
        self._n = A.getSizes()[0][1]
        diag = np.asarray(diag, dtype=float)
        if diag.size != self._n:
            raise self._loud(ValueError(
                f"the multiplier block is {self._n} wide but the supplied "
                f"diagonal has {diag.size} entries. Include the optional core "
                "pressure and rotation rows exactly when they are in the mixed "
                "space."))
        if np.any(diag == 0.0):
            zero = np.flatnonzero(diag == 0.0).tolist()
            raise self._loud(ValueError(
                f"the block-1 diagonal contains a zero entry at positions "
                f"{zero}, so DtNMultiplierDiagPC cannot invert it. A fluid-core "
                "pressure row has a physical zero diagonal; use pc_type none or "
                "gadopt.DtNMultiplierDenseSchurPC for that saddle system. A "
                "zero DtN or rotation diagonal is a bug upstream."))
        self._d = diag

    def _solve(self, rhs):
        return rhs / self._d


class DtNMultiplierDenseSchurPC(_RealBlockPCBase):
    r"""Form the whole `Real`-block Schur complement once at setup and factor it.

    The class name comes from the multiplier representation, where the `Real`
    block holds the DtN multipliers. What it actually preconditions is whatever
    trailing run of `Real` fields block 1 is: on the low-rank representation
    that is the core pressure and the three rotation rows, and no multiplier at
    all. Every message this class prints names the block and not the
    representation, so the two arms read the same.

    **The default of `selfgrav_dtn_iterative_solver_parameters` on the
    low-rank representation**, where the `Real` block is 4 rows with rotation
    and 1 without, so one build is 4 block-0 solves and each of them is cheap:
    a solve whose right-hand side is a column of `A01` takes 63 inner
    iterations and stops at the iteration cap in 5 of 628 solves, against 131
    to 138 iterations for one carrying the mechanics residual (100 yr step, 96
    ranks; a labelled pass over the production log,
    `NOTES/team/rotation-pc/03-CAMPAIGN.md` section 4, which separates the
    three block-0 positions and so names no arm). The preset runs it under
    `preonly`, because the factored complement is an exact inverse and a
    Krylov method above it would spend a block-0 solve per extra iteration
    (120.4 s per step against 99.8 under `full`, arms B1 and B2, job
    179385036, section 24 of the same record), and under
    `dtn_pc_fieldsplit_schur_fact_type: lower`, which brings the step to
    88.2 s (arm B4, job 179385036) against 269 s with block 1
    unpreconditioned (arms B0 and C0).

    **It stays opt-in on the multiplier representation and on the direct
    preset.** There the block is about 76 columns at L = 5, so a build costs
    more than a whole outer solve and has to amortise over a segment of the
    march; how long that takes is unmeasured. Select it there by name on the
    multiplier block::

        "dtn_fieldsplit_1_pc_type": "python",
        "dtn_fieldsplit_1_pc_python_type": "gadopt.DtNMultiplierDenseSchurPC",

    **Tighten the block-0 relative tolerance to 1e-4 wherever this runs.** S is
    only as linear as the block-0 solve that builds its columns, and at 1e-2
    the arm stagnates: 642 non-convergent block-0 calls, worse than leaving
    block 1 unpreconditioned (Gadi job 176078939). At 1e-4 it is 19 block-0
    calls and 69 s per marching step against `none`'s 354 and 1036 s (job
    176103130, medium rung, L = 5, 104 ranks; NOTES/fastdtn/HANDOVER.md). The
    iterative preset's `block0_rtol` default is 1e-4 for this reason; a
    hand-written dictionary must set it.

    The class needs a Schur fieldsplit above it, of any factorisation type, so
    that the `Amat` it is handed is PETSc's `MATSCHURCOMPLEMENT`. **One
    `A.mult(e_k)` is then one application of the Schur complement S**, and that
    many `MatMult`s build S entirely, each costing one block-0 solve. Contract
    the columns into a dense array on every rank, factor it once, and apply the
    factors from then on. No Firedrake assembly is involved anywhere, which is
    why this works where `jacobi`, `selfp`, `AssembledPC` and
    `-pc_fieldsplit_schur_precondition full` all fail on the `Real` block --
    the same reason `DtNMultiplierDiagPC` above works.

    Unlike the diagonal PC, this one takes **no data** from the appctx. It needs
    no `dtn_block1_diagonal`, no module global and no per-solver wiring: it forms
    S purely from the operator handed to it. That is the design rule this project
    settled on -- a preconditioner that reads its data off the operator has no
    appctx failure mode, so it works where the diagonal PC raises: inside the
    multiplier path's adjoint solve, whose kwargs pyadjoint strips of `appctx`
    (`firedrake/adjoint_utils/blocks/solving.py:578`). The low-rank path
    supplies the context through `LowRankVariationalSolver`'s `adj_kwargs`,
    and this class reads nothing from it there either.

    What it does read from the appctx is two *markers* that say when the
    complement is stale (see "When the complement is rebuilt" below). Neither
    is data the solve needs: a context that carries neither leaves the
    complement in place, which is a valid preconditioner and a correct solve.

    ## When the complement is rebuilt

    The complement describes the mechanics block, so the question `update` has
    to answer is "has that block moved since the last build". The solver
    already answers it, for itself and for the nested condensation, and this
    class reads the same answer rather than inventing a second one:

    - **`operator_version`**, published by
      `CoupledInternalVariableSolver._refresh_operator_version` at the start of
      every `solve`. It is an integer that changes whenever any coefficient of
      the Jacobian changes - the time step, a viscosity field written between
      steps, a shear modulus or `B_mu` `Constant` assigned - and `None` when
      the rheology makes the Jacobian depend on the state. A changed integer
      means a new mechanics block, so `update` builds a new complement.
      `gadopt.InternalVariableSCPC` keys its own reassembly on this same value,
      which is the argument for using it here: one statement of when the
      operator changed, trusted by everything that caches a piece of it, and no
      second rule to drift out of step with it. It follows that
      `CoupledInternalVariableSolver.invalidate_jacobian` rebuilds this
      complement as well as the condensed operator, which is how a caller
      declares a change the fingerprint cannot see - a coefficient written
      through a view of its data, or one that appears only in a user-supplied
      Jacobian `J`.
    - **`gia_solve_index`**, incremented by `SelfGravitatingGIASolver.solve`
      before each nonlinear solve, read only when `operator_version` is `None`.
      For a power law the block-0 operator moves with the state, so a
      complement built at one Newton iteration describes a Jacobian the later
      iterations no longer have, and no version number can express that. The
      rule is **once per solve**: the complement is built at the first Newton
      iteration of a solve, from the state that solve starts from, and kept as
      a preconditioner through the rest of that solve's Newton iterations.

    Cost rules out the alternative of one build per Newton iteration. One build
    is one block-0 solve per column: 4 columns on the low-rank representation,
    which is where the preset selects this class, and 72 at L = 5 on the
    multiplier one (75 with rotation), so on the multiplier representation a
    build at every Newton iteration roughly triples the block-0 work of a
    three-iteration step. A complement that lags the state costs outer
    iterations and changes no residual, so the cheap rule is the right trade.

    ## The option `gia_rebuild`

    Which of the two rules is cheaper comes from a measurement, so the rule
    is an option. The value `per_solve`, the default, is the pair of triggers
    above. The value
    `always` rebuilds the complement at every `update`, which is one build per
    linear solve. It exists for the configuration a moving coastline creates:
    with `SeaLevel(fixed_ocean=False)` the sea-level sheet follows the unknowns
    and sits in `A01`, `A10` and `A11` as well as in `A00`, because the sea-level
    `Shift` is a `Real` row, so every factor of a complement built at the
    start of a solve is stale in a way a power law does not make it. Which
    value is cheaper at production scale is what job G4-rule measures. The
    value `lagged` is `per_solve` with the rebuild of a state-dependent
    Jacobian delayed over several nonlinear solves (`_rebuild_lag_options`).

    The option is read along the whole chain of option prefixes above this
    preconditioner, so a driver can write it at the top level of its solver
    parameters dictionary.

    Behaviour under `pyadjoint`, which is not the obvious one. Everything in
    this paragraph describes `per_solve`, the default; the `always` paragraph
    below it says where that value differs. The **forward
    replay** solver is built from the taped constructor kwargs
    (`firedrake/adjoint_utils/variational_solver.py:50, 83-91`), and `appctx`
    is one of them, so the replay solver shares the *live* application context
    of the forward solver. What a replay never does is run
    `SelfGravitatingGIASolver.solve`: replays go through `_forward_solve`
    (`firedrake/adjoint_utils/blocks/solving.py:650`), so that method moves
    neither `operator_version` nor `gia_solve_index` during a replay, and
    without the refinements below the replay solver's own complement would
    be built once at its `initialize` and kept across every replay,
    including every replayed step of a taped march. The
    **adjoint** solve differs by path. On the multiplier path it carries
    Firedrake's default empty context, because pyadjoint pops `appctx` from
    its kwargs (`blocks/solving.py:578`), so both markers are absent, `update`
    returns without comparing anything, and its complement is built once and
    kept. On the low-rank path `LowRankVariationalSolver` supplies the live
    context through `adj_kwargs`, so both markers are present; they are
    frozen during a reverse sweep for the same reason they are frozen during a
    replay (nothing runs `SelfGravitatingGIASolver.solve`), so `update`
    compares equal values and the adjoint's complement is likewise built once,
    at the first adjoint solve, and kept.

    Three refinements of that picture hold. On the low-rank path and with
    the Quadrature history each step block binds the solve index and the
    time step of its own forward solve around its replay and derivative
    solves (`gadopt.gia_step_adjoint`), so
    the lagged rule moves through a sweep as it does through the forward run.
    Where the forward run publishes an integer version, each step block
    publishes a key of its saved Jacobian coefficients in its place
    (`gadopt.gia_step_adjoint.tape_operator_version`), so a coefficient
    changed between two taped steps rebuilds in the sweep where it rebuilt
    in the forward run; around Firedrake's own solve block (multiplier path,
    DG history) the sweep markers publish it for the replay only, because
    the adjoint and tangent solvers of that block hold another context.
    And `gia_tape_sweep` (`_tape_sweep`, moved by
    `gadopt.gia_step_adjoint.TapeSweepMarkerBlock`) changes at the start of
    every replay and derivative sweep, in every context that carries the
    solver's markers, so a replay at a new control value rebuilds the
    complement instead of keeping the one of the taping value. The multiplier
    path's adjoint solve still carries no context and builds once; its options
    accept no capped outer solve (`StokesSolverBase.adjoint_solver_parameters`),
    so a complement too poor for the cap makes that solve raise.

    Under `always` the multiplier path is unchanged, because the guard that
    leaves the complement alone when neither marker is present is kept inside
    that branch, and the adjoint sweep there carries neither. The low-rank
    adjoint does carry both, so `always` rebuilds its complement at every
    update, which is `n` block-0 applications per update with `n` the number
    of `Real` rows. On the multiplier representation that would be about 76
    per update at `L = 5`, so `always` belongs to a forward run on a narrow
    `Real` block and not to a taped one.

    ## Two correctness conditions, and the second is not what the design assumed

    - The complement is a **preconditioner**. A stale one changes no residual,
      only the outer iteration count, which is what makes a per-solve rebuild
      rule a cost decision instead of a correctness one. A new time-step value
      changes the mechanics block and triggers a rebuild anyway, and a
      state-dependent Jacobian triggers one per solve.
    - S must be *linear*, and it is only as linear as the block-0 solve inside
      it. With `dtn_fieldsplit_0_ksp_type: preonly` (a fixed LU) that solve is a
      linear operator and the complement is exact to roundoff. With an iterative
      block-0 KSP -- the configuration that runs at production -- FGMRES to a
      relative tolerance is **not** a linear operator, so each column is built
      with a slightly different effective inverse and S is approximate. Harmless
      for a preconditioner, fatal for "apply it exactly forever": the honest
      description is a very good preconditioner built once.

    ## Transpose

    S is **structurally asymmetric** (relative asymmetry ~0.34): the constraint
    row carries `theta_psi * u_k^T` while the feedback column carries
    `theta_psi * (lam_k - alpha/R) * u_k`, so S is a symmetric matrix times a
    diagonal spanning 0..L/R. `applyTranspose` -- which the adjoint inner solve
    calls -- must therefore solve S^T x = b, not S x = b. `_solve_transpose`
    below does exactly that; the base default (forward = transpose) would be
    silently wrong here.
    """

    _prefix = "dtn_multiplier_dense_schur_"

    def initialize(self, pc):
        """Record the state this build describes, then build the complement.

        Both markers are read before `_build`, so that an `update` inside the
        same solve compares against the state this build describes and does no
        work. Reading them here, rather than lazily at the first `update`, is
        what makes the rule correct for a Newtonian march: `update` is not
        called at all inside a solve that takes one Newton step, so the first
        `update` a fixed-step Newtonian solver sees belongs to the *second*
        solve, and a marker adopted there instead of compared against misses a
        coefficient changed between the two.

        Args:
          pc: PETSc preconditioner.
        """
        # The rebuild rule, read once here and never re-read, so it cannot
        # drift during a march. `_RebuildRule.from_options` is shared with
        # `_SchurAinvBCache`, the class that holds the same complement on the
        # other block-1 route, and with `CondensedBlockPC` on block 0, so all
        # three answer the options identically and rebuild at the same solves.
        self._rule = _RebuildRule.from_options(pc)
        self._rebuild_rule = self._rule.rule
        self._rule.record(pc)
        # Counts builds over the life of this PC instance, `initialize`
        # included. Tests read it to pin the rebuild rule; nothing in the
        # solve path branches on it.
        self.build_count = 0
        self._build(pc)

    @property
    def _operator_version(self):
        """The `operator_version` the current complement was built at."""
        return self._rule.operator_version

    @property
    def _solve_index(self):
        """The `gia_solve_index` the current complement was built at."""
        return self._rule.solve_index

    def update(self, pc):
        """Rebuild the complement when the mechanics block it describes moved.

        Two triggers, and the class docstring section "When the complement is
        rebuilt" carries the argument for each:

        1. `operator_version` is an integer and differs from the one this
           complement was built at. The solver bumps it for any change of a
           Jacobian coefficient, the time step included, so this one test
           covers a viscosity field written between steps as well as a
           `dt.assign`.
        2. `operator_version` is `None` - the rheology makes the Jacobian
           depend on the state, so no version can describe it - and
           `gia_solve_index` has moved. The complement is then a preconditioner
           frozen at the state each solve starts from, which is one build per
           time step instead of one per Newton iteration.

        A context carrying neither marker leaves the complement alone. That is
        the multiplier path's adjoint solve, whose kwargs pyadjoint strips of
        `appctx`. The low-rank path's adjoint carries the live context through
        `LowRankVariationalSolver`, with both markers frozen for the sweep, so
        it ends in the same place: one complement, built at the first adjoint
        solve and kept.

        The option `gia_rebuild` selects between the two rules. The
        default `per_solve` is the pair of triggers above. `always` rebuilds
        at every call, which is one build per Newton iteration and per outer
        linear solve, and is worth its cost only where the operator moves fast
        inside a solve - a moving coastline, where the sheet sits in every
        block of the `Real` row and column. Both rules leave the complement
        alone when the context carries neither marker, because that context is
        an adjoint sweep and not a new state. The value `lagged` takes the
        `per_solve` branch, and `_RebuildRule` delays trigger 2 as
        `_rebuild_lag_options` describes.

        Args:
          pc: PETSc preconditioner.
        """
        if self._rule.due(pc):
            self._build(pc)

    def _appctx(self, pc):
        """The solver's application context, or an empty mapping.

        Args:
          pc: PETSc preconditioner.

        Returns:
          The application context mapping, or `{}` when there is none to read.
        """
        return _solver_appctx(pc)

    def _markers(self, pc):
        """The solver's statement of when the mechanics block last changed.

        Args:
          pc: PETSc preconditioner.

        Returns:
          `(operator_version, solve_index, present)`. `present` is False when
          the context names neither marker, which is the signal to leave the
          complement alone.
        """
        return _staleness_markers(pc)

    def _build(self, pc):
        A, _ = pc.getOperators()
        # getSizes returns ((local_rows, GLOBAL_rows), (local_cols, GLOBAL_cols)).
        # Take the GLOBAL sizes. Every Real dof sits on one rank, so the LOCAL
        # column count is the whole block (72) on that rank and 0 on every other.
        # This PC builds S redundantly on every rank -- `_gather` Allreduces a
        # buffer of length `self._n`, and `_solve` runs the dense factor on all
        # ranks -- so `n` must be the global size everywhere. Keying it on the
        # local size makes the off-rank processes build a 0x0 S, skip the
        # (collective) MatMult loop, and raise "zero-size array to reduction" at
        # `np.abs(S).max()`. Measured on a 104-rank Gadi run: an Unhandled Python
        # Exception on every rank but 0, invisible to any serial unit test.
        ((_lm, m), (_ln, n)) = A.getSizes()
        if m != n:
            raise self._loud(ValueError(
                f"DtNMultiplierDenseSchurPC needs a square operator to form the "
                f"Schur complement, but its Amat is {m}x{n}. The block-1 PC must "
                "be handed the MATSCHURCOMPLEMENT of a Schur fieldsplit "
                "(pc_fieldsplit_type: schur), which every factorisation type "
                "hands to the block-1 KSP alike; the shipped preset runs this "
                "class under dtn_pc_fieldsplit_schur_fact_type: lower."))
        comm = pc.comm.tompi4py()
        e = A.createVecRight()
        col = A.createVecLeft()
        S = np.zeros((n, n))
        for k in range(n):
            e.set(0.0)
            lo, hi = e.owner_range
            if lo <= k < hi:
                e.setValue(k, 1.0)
            e.assemble()
            # One MatMult of the MATSCHURCOMPLEMENT is one application of S, so
            # column k of S is S e_k, gathered redundantly onto every rank.
            A.mult(e, col)
            S[:, k] = self._gather(comm, col, n)
        e.destroy()
        col.destroy()
        self._n = n
        self._S = S
        self._factorise(S)
        # Counted after the factorisation, so the count is the number of usable
        # complements this PC has produced and a build that raised is not one
        # of them.
        self.build_count = getattr(self, "build_count", 0) + 1
        scale = max(np.abs(S).max(), 1e-300)
        # As in `_SchurAinvBCache`: the condition number is the scaled one, off
        # the factors, so that it measures the coupling between the `Real` rows
        # and not the spread of their physical scales. The asymmetry stays a
        # measure of the raw array.
        PETSc.Sys.Print(
            f"    [dense Schur] {n}x{n} built in {n} block-0 applications; "
            f"scaled cond {self._factors.condition_number:.3e}  "
            f"relative asymmetry {np.abs(S - S.T).max() / scale:.3e}")

    def _factorise(self, S):
        """Factor S so that both S x = b and S^T x = b are cheap from here on.

        Args:
          S: the dense complement, shape `(n, n)`, identical on every rank.
        """
        self._factors = _DenseLU(S, "Real-block Schur complement")

    @property
    def _lu(self):
        """The scipy LU factors of S, absent when scipy is not installed."""
        return self._factors.lu

    @property
    def _inv(self):
        """The explicit inverse of S, the fallback when scipy is absent."""
        return self._factors.inv

    @property
    def _invT(self):
        """The transpose of the explicit inverse, the same fallback."""
        return self._factors.invT

    def _solve(self, rhs):
        return self._factors.solve(rhs)

    def _solve_transpose(self, rhs):
        return self._factors.solve_transpose(rhs)


class _LowRankPotentialOperator:
    r"""`A_psipsi + B` on the potential space, with `B` applied in factored form.

    The potential block of `gadopt.CondensedBlockPC`'s nest on the low-rank DtN
    path. `B = theta * sum_b C_b^T W_b C_b` is the exterior condition the
    multiplier representation obtains through its Schur complement; here it is
    the rank-k update `gadopt.dtn_coupled.CoupledLowRankDtN` applies, and it is
    never formed. One application is the assembled matrix-vector product plus,
    per DtN boundary, two small dense products against the boundary entries with
    one `Allreduce` of the `k`-vector in between.

    **The indices are the potential space's own.** The sub-vector of the nest
    carries the potential space's layout, so the rows are
    `BoundaryModeRows.dofs` directly. `CoupledLowRankDtN.rows_mono` shifts the
    same rows onto the monolithic mixed vector by `psi_local_offset` and is
    wrong here by exactly the owned size of the displacement and history fields
    in front of the potential. That error writes the update into the wrong rows
    of a vector it still fits inside, so it neither raises nor changes the
    residual: it degrades the preconditioner and nothing says so.

    **`theta` is read at every application.** It is
    `scaling_factor * B_mu / Lambda`, all three of which can be adjoint
    controls, so it is taken from the operator's own callable rather than
    folded into the weights once.

    `multTranspose` is the same action, because `B` is symmetric and the
    assembled potential block is too.

    Attributes:
      assembled: The assembled `A_psipsi`, as a `PETSc.Mat`. Reassembled in
        place by `CondensedBlockPC._assemble_blocks`, so this reference stays
        valid across every rebuild.
      dtn: The `CoupledLowRankDtN`, for its `mode_rows`, its prefactor and its
        communicator.
      applications: Counts applications, so a test can confirm the update ran
        rather than being bypassed.
    """

    def __init__(self, assembled, dtn_operator):
        self.assembled = assembled
        self.dtn = dtn_operator
        self.applications = 0

    def mult(self, mat, x, y):
        """`y = (A_psipsi + B) x`."""
        self.assembled.mult(x, y)
        theta = self.dtn.theta_value
        x_local = x.array_r
        # `array_w` hands back the same local memory and marks it modified, so
        # the `+=` below accumulates onto what `mult` just wrote. This is the
        # pattern `gadopt.dtn_lowrank.LowRankDtNOperator._add_low_rank` uses.
        y_local = y.array_w
        for rows in self.dtn.mode_rows:
            if rows.rows.size:
                local = rows.rows @ x_local[rows.dofs]
            else:
                local = np.zeros(len(rows.keys))
            total = np.empty_like(local)
            # The modes are global and the boundary dofs are partitioned, so
            # the `k`-vector is summed before it is scattered back. This is the
            # whole of the parallel communication of one application.
            self.dtn.comm.Allreduce(local, total)
            if rows.rows.size:
                y_local[rows.dofs] += theta * (
                    rows.rows.T @ (rows.weights * total))
        self.applications += 1

    # Symmetric, so the transpose action is the same action. Stated rather than
    # left to inheritance: PETSc will use this for a transposed solve, and
    # getting it wrong would show up only in the adjoint.
    multTranspose = mult


class LowRankPotentialPC(fd.preconditioners.base.PCBase):
    r"""GAMG plus a Woodbury correction for `A_psipsi + B`.

    The preconditioner of the potential split of `gadopt.CondensedBlockPC` on
    the low-rank DtN path. Its operator is `_LowRankPotentialOperator`, which
    the class reads off its own preconditioning matrix's Python context; it
    needs no application-context key of its own.

    ## Why this exists

    `AugmentedImplicitMatrixContext` adds `B` to the OUTER Jacobian's action
    only. Firedrake's `createSubMatrix` builds every fieldsplit sub-block as a
    plain `ImplicitMatrixContext`, so block 0 never sees `B`, and
    `CondensedBlockPC` assembles `A_psipsi` from the bilinear form, which has no
    `B` in it either. Measured on the annulus: the outer FGMRES then spends 8 or
    9 iterations where the multiplier representation spends 3
    (`NOTES/FINDING-LOWRANK-ITERATIVE-2026-09-16.md`). This class is what puts
    `B` inside block 0.

    ## The identity

    With `U` the `n_psi x k` matrix whose columns are the mode rows, `W` the
    diagonal of the weights and `theta` the prefactor, the Woodbury identity in
    the form that never inverts `W` is

        (A + theta U W U^T)^-1 = A^-1 - Z Cap^-1 (theta W U^T A^-1)
        Z   = A^-1 U
        Cap = I + theta W (U^T Z)

    so one application costs one solve against `A` alone, one `Allreduce` of a
    `k`-vector, one dense solve of size `k`, and one scatter back.

    **`W` is singular in every default configuration, which is why the identity
    is written this way.** A weight is `(lam_k - alpha/R) / (scale_k * A_h)`,
    and `gadopt.dtn_form` builds `lam = (l+1)/R` on an exterior boundary and
    `l/R` on an interior one with `alpha = 1`, so the weight is exactly zero for
    the exterior `l = 0` mode and the interior `l = 1` modes: four modes at
    every truncation, in 2-D and in 3-D alike. The textbook form of the identity
    carries `W^-1/theta` in the capacitance and does not exist for any of them.
    This form carries `theta W` instead, contributes nothing for a zero weight,
    which is what a zero weight means, and stays well conditioned for a small
    one. `Cap` is non-singular exactly when `A + B` is, by the determinant
    lemma.

    `Z = A^-1 U` is built by `k` accurate solves of `A_psipsi`, to the fixed
    `_column_rtol` of 1e-10, because an error in a column enters `Cap` and is not
    corrected by the outer Krylov method. The application's own `A^-1` may be as
    inexact as one V-cycle: it makes the identity approximate, which is what a
    preconditioner is allowed to be.

    ## What is rebuilt, and when

    Within one forward run nothing is. The potential block is
    `theta * (grad psi . grad v dx + sum_b (alpha/R_b) psi v ds_b)`, so neither
    `dt` nor the stress nor the rheology enters it, and `B = theta * B0` with
    `theta = scaling_factor * B_mu / Lambda` does not either. `Z`, `Cap` and the
    multigrid hierarchy therefore survive every time-step change and every
    Newton iteration, which the multiplier representation's dense complement
    cannot do, because that complement goes through the mechanics block.

    **`theta` is not an independent input.** It multiplies the whole potential
    row, so it scales `A_psipsi` and `B` together: a replay with `Lambda`,
    `B_mu` or `scaling_factor` as a control moves `A_psipsi` by the same factor
    it moves `B`. Refactoring `Cap` at a new `theta` while keeping `Z` and the
    hierarchy of the old matrix would build a capacitance belonging to no
    operator at all. So there is ONE reuse test, the Frobenius norm of
    `A_psipsi`, and everything is rebuilt together when it moves.

    The inner Krylov solve works on a private copy of `A_psipsi`, refreshed from
    the same test. Without the copy, `CondensedBlockPC.update` reassembling the
    block in place and calling `assemble()` on the enclosing nest bumps the
    matrix state and makes PETSc re-run the multigrid setup on every `dt` change
    and every Newton iteration, which is a recomputation of the coarse operators
    for entries that did not change.

    ## Options

    Under this preconditioner's own prefix plus `lowrank_`: `ksp_*` and `pc_*`
    for the solve against `A_psipsi` that the application uses. The default the
    preset writes is one GAMG V-cycle (`ksp_type preonly`). The column build
    uses the same preconditioner and hierarchy with CG and a tight tolerance,
    so a second hierarchy is never built.

    `lowrank_reuse_rtol`, a real number and 0 by default, is the relative
    tolerance of the reuse test in `update`. It is read along the whole chain
    of option prefixes above this preconditioner, so a driver can write it at
    the top level of its solver parameters dictionary.

    ## What is refused

    A preconditioning matrix that is not `_LowRankPotentialOperator`, which
    means the class was selected on the multiplier path or outside
    `CondensedBlockPC`'s nest. A transpose application is refused for the same
    reason `CondensedBlockPC` refuses one, and because this approximate inverse
    is not symmetric anyway: the columns `Z` come from an accurate solve and the
    leading term from one V-cycle, so the two halves of the correction are built
    to different accuracies.
    """

    needs_python_pmat = True

    #: Option prefix of the solve against `A_psipsi`, under this
    #: preconditioner's own prefix.
    _prefix = "lowrank_"

    #: Relative tolerance of the `k` solves that build the columns `Z`. Tight
    #: because an error in a column enters the capacitance, which no outer
    #: Krylov method corrects; the application's own solve is separate and may
    #: be one V-cycle.
    _column_rtol = 1e-10

    def initialize(self, pc):
        """Build the hierarchy, the columns `Z` and the capacitance."""
        _, P = pc.getOperators()
        # The type is tested before the context is asked for: `getPythonContext`
        # on a matrix of any other type raises inside PETSc, and this method
        # runs inside a PETSc callback, where a raised error is reported as an
        # error code with the Python cause some distance away.
        context = (P.getPythonContext()
                   if P.getType() == PETSc.Mat.Type.PYTHON else None)
        if not isinstance(context, _LowRankPotentialOperator):
            raise ValueError(
                "gadopt.LowRankPotentialPC preconditions the potential block "
                "of gadopt.CondensedBlockPC on the low-rank DtN path, so its "
                "preconditioning matrix must carry a "
                "_LowRankPotentialOperator Python context; it got "
                f"{type(context).__name__}. On the multiplier representation "
                "the potential split has no low-rank update and its "
                "preconditioner is plain GAMG: select this class only through "
                "selfgrav_dtn_iterative_solver_parameters("
                "dtn_representation='lowrank').")
        self.context = context
        self.assembled = context.assembled
        self.dtn = context.dtn
        self.comm = self.dtn.comm

        # The columns of `U`, flattened across the DtN boundaries: one entry
        # per mode, holding the owned local indices it touches, the row itself
        # and its weight. The flattening is what makes the capacitance one
        # dense `k x k` system instead of one per boundary, which it must be:
        # two boundaries share the potential space, so their columns are not
        # orthogonal and a per-boundary capacitance would ignore the coupling.
        # A zero weight is kept, not refused and not dropped: it contributes
        # nothing to `B`, and the capacitance below carries `theta W` instead
        # of `W^-1/theta`, so a zero costs a row of the identity and nothing
        # else. Four modes are exactly zero in every default configuration.
        self._columns = []
        for rows in self.dtn.mode_rows:
            for mode in range(len(rows.keys)):
                self._columns.append((rows.dofs,
                                      np.ascontiguousarray(rows.rows[mode]),
                                      float(rows.weights[mode])))
        self._n_modes = len(self._columns)
        self._weights = np.array([w for _, _, w in self._columns])

        # A private copy, so that the multigrid hierarchy is not torn down and
        # rebuilt every time `CondensedBlockPC.update` reassembles the block in
        # place and calls `assemble()` on the enclosing nest. Those two bump the
        # matrix state, and PETSc then re-runs the setup of any preconditioner
        # built on it, whether or not an entry moved. The copy is refreshed from
        # the same reuse test that governs `Z`.
        self._matrix = self.assembled.copy()

        prefix = (pc.getOptionsPrefix() or "") + self._prefix
        ksp = PETSc.KSP().create(comm=pc.comm)
        ksp.incrementTabLevel(1, parent=pc)
        ksp.setOptionsPrefix(prefix)
        ksp.setOperators(self._matrix, self._matrix)
        ksp.setFromOptions()
        self.ksp = ksp

        # The reuse tolerance of the columns, read once. It is searched along
        # the whole prefix chain, so a driver can write `lowrank_reuse_rtol`
        # at the top level of its solver parameters dictionary and reach this
        # preconditioner without spelling out the nest it sits in.
        self._reuse_rtol = _option_along_the_prefix_chain(
            pc, "lowrank_reuse_rtol", "getReal", 0.0)
        # Rank-constant for the same reason as `gia_rebuild` above:
        # the value comes from the solver parameters dictionary, which is one
        # object on every rank. A rank that read a different tolerance could
        # only pull every rank into a rebuild through the `MPI.LOR` below,
        # never leave one behind in the collective `_rebuild`.
        if self._reuse_rtol < 0.0:
            raise _loud(ValueError(
                "lowrank_reuse_rtol must not be negative; it is a relative "
                "tolerance on the Frobenius norm of A_psipsi, and it got "
                f"{self._reuse_rtol!r}. Use 0 for the exact-equality "
                "rule."))

        #: Builds of the columns `Z` and of everything keyed with them. A
        #: forward march at any number of time steps must leave this at 1.
        self.column_builds = 0
        self._rebuild()

    def _mark_spd(self):
        """Claim the private copy symmetric positive definite, as the block is.

        `CondensedBlockPC._assemble_blocks` makes the same claim on the block
        itself after every assembly, and a copy does not inherit it. Without it
        the multigrid setup takes its non-symmetric path on a Laplacian.
        """
        self._matrix.setOption(PETSc.Mat.Option.SPD, True)
        self._matrix.setOption(PETSc.Mat.Option.SYMMETRY_ETERNAL, True)

    def _rebuild(self):
        """Refresh the private copy, the columns `Z` and the capacitance.

        `_columns`, `_weights` and `_n_modes` are read once in `initialize`
        and are not refreshed here, because the mode rows are built once in
        the operator's constructor and a change of truncation needs a new
        solver. A rebuild answers a change of `A_psipsi` or of the prefactor,
        which moves `Z`, `U^T Z` and the capacitance and nothing else.
        """
        self.assembled.copy(self._matrix,
                            PETSc.Mat.Structure.SAME_NONZERO_PATTERN)
        self._mark_spd()
        self._build_columns()
        self._factorise_capacitance()
        self._fingerprint = self._matrix_fingerprint()
        self.column_builds += 1

    def _matrix_fingerprint(self) -> float:
        """The Frobenius norm of `A_psipsi`, as the reuse test for `Z`.

        A norm is a weak fingerprint, and it is the right strength here: the
        columns are expected never to need rebuilding, so this exists to catch
        a potential block that moves against expectation, and a move that
        preserved the norm exactly would have to be a reflection of the
        entries. The cost is one pass over the non-zeros per linear solve,
        against a multigrid V-cycle on the same matrix.
        """
        return float(self.assembled.norm(PETSc.NormType.FROBENIUS))

    def _build_columns(self):
        """`Z = A^-1 U`, by one accurate solve per mode.

        The solves borrow this class's KSP, and so its multigrid hierarchy,
        with the method and tolerance temporarily replaced: building a second
        KSP would build a second hierarchy on the same matrix.
        """
        saved_type = self.ksp.getType()
        saved_rtol, saved_atol, saved_dtol, saved_max = self.ksp.getTolerances()
        self.ksp.setType(PETSc.KSP.Type.CG)
        self.ksp.setTolerances(rtol=self._column_rtol, max_it=1000)
        try:
            rhs = self.assembled.createVecRight()
            self._Z = []
            for dofs, row, _ in self._columns:
                # `set` then `array_w`, and not two writes through one view:
                # the cached norm `KSPSolve` tests `rtol` against is
                # invalidated when the array view is released, and a single
                # view would leave that release to the moment CPython drops the
                # previous iteration's reference. Two explicit acquisitions
                # cost one call and depend on nothing.
                rhs.set(0.0)
                rhs.array_w[dofs] = row
                column = self.assembled.createVecRight()
                self.ksp.solve(rhs, column)
                reason = self.ksp.getConvergedReason()
                if reason < 0:
                    raise ValueError(
                        "gadopt.LowRankPotentialPC could not solve for a "
                        "column of Z: the potential block's Krylov solve "
                        f"stopped with PETSc reason {reason}. The columns "
                        "enter the capacitance directly, so an inaccurate one "
                        "is a wrong preconditioner and not a slow one.")
                self._Z.append(column)
        finally:
            self.ksp.setType(saved_type)
            self.ksp.setTolerances(rtol=saved_rtol, atol=saved_atol,
                                   divtol=saved_dtol, max_it=saved_max)
        # `U^T Z`, the part of the capacitance that does not carry the
        # prefactor. Built rank-locally against the sparse rows and summed
        # once, instead of by `k^2` global dot products.
        local = np.zeros((self._n_modes, self._n_modes))
        for j, column in enumerate(self._Z):
            column_local = column.array_r
            for i, (dofs, row, _) in enumerate(self._columns):
                local[i, j] = row @ column_local[dofs]
        self._UtZ = np.empty_like(local)
        self.comm.Allreduce(local, self._UtZ)

    def _factorise_capacitance(self):
        """`Cap = I + theta W (U^T Z)`, factored for the application.

        This form of the identity never inverts `W`, which is what lets the
        four zero-weight modes of every default configuration through. The
        prefactor is read here and enters as a row scaling.
        """
        self._theta = self.dtn.theta_value
        cap = np.eye(self._n_modes) + (
            (self._theta * self._weights)[:, np.newaxis] * self._UtZ)
        if _HAVE_SCIPY:
            lu = _lu_factor(cap)
            # `lu_factor` never raises on a singular matrix: it returns a `U`
            # with a zero pivot and a warning. Catching it here makes the
            # failure a named error instead of a silent NaN application that
            # the outer Krylov method reports as stagnation.
            if not np.all(np.abs(np.diag(lu[0])) > 0.0):
                raise ValueError(
                    f"gadopt.LowRankPotentialPC's {self._n_modes}x"
                    f"{self._n_modes} capacitance matrix is singular: a zero "
                    "pivot appeared in its LU factorisation.")
            self._cap_lu = lu
            self._cap_inv = None
        else:  # pragma: no cover - scipy ships in the firedrake venv
            self._cap_lu = None
            self._cap_inv = np.linalg.inv(cap)

    def _cap_solve(self, rhs):
        """`Cap^-1 rhs` through the stored factorisation.

        `check_finite=False`: a non-finite residual arriving from a diverged
        displacement split must propagate as a NaN, which the outer Krylov
        method reports as `DIVERGED_NANORINF`, the same way the multiplier
        path reports it. With the check on, scipy raises `ValueError: array
        must not contain infs or NaNs` here, and the traceback points at the
        capacitance instead of at the split that diverged.
        """
        if self._cap_lu is not None:
            return _lu_solve(self._cap_lu, rhs, check_finite=False)
        return self._cap_inv @ rhs

    def update(self, pc):
        """Rebuild everything, or nothing, on one test of `A_psipsi`.

        PETSc calls this on every linear solve. The prefactor is NOT a second
        input to test: it scales the assembled block and the update together,
        so a change in it moves this norm.

        The test is `|fp - fp_built| > rtol * fp_built` on the Frobenius norm
        `fp`, with `rtol` from the option `lowrank_reuse_rtol` and 0 by
        default. At 0 that is exact equality, which is the rule to keep when
        the block only ever moves between time steps: a rebuild is then one
        accurate solve per DtN mode and it is paid once.

        A positive tolerance is for the case a moving coastline creates. There
        the block-0 Jacobian moves at every Newton iteration, so the norm moves
        at every linear solve and the exact rule rebuilds the columns each
        time. The columns are preconditioner data, so a stale set changes no
        residual and no converged state; it costs outer iterations. `rtol`
        sets that trade: rebuild only when the block moved by more than that
        relative amount. The production value comes from a measurement, so
        there is no useful default other than the exact rule.
        """
        # The rebuild below is COLLECTIVE (it solves, and it reduces), so every
        # rank must reach the same decision or the ones that rebuild wait on an
        # `Allreduce` the others never enter. `Mat.norm` reduces and MPI
        # guarantees an identical result everywhere, so comparing the floats
        # already agrees; this one-flag reduction removes the dependence on
        # that guarantee for the price of one boolean. It is the pattern
        # `_refresh_operator_version` uses for the same reason.
        fingerprint = self._matrix_fingerprint()
        # Scaled by the norm the columns were BUILT at, not by the current
        # one, so the threshold describes the distance from the state the
        # cache actually holds. `abs` on the built norm is defensive only: a
        # Frobenius norm is non-negative.
        moved = (abs(fingerprint - self._fingerprint)
                 > self._reuse_rtol * abs(self._fingerprint))
        if self.comm.allreduce(moved, MPI.LOR):
            self._rebuild()

    @PETSc.Log.EventDecorator("LowRankPotentialPCApply")
    def apply(self, pc, x, y):
        """`y = (A + theta U W U^T)^-1 x`, to the accuracy of the inner solve."""
        self.ksp.solve(x, y)
        y_local = y.array_r
        local = np.array([row @ y_local[dofs]
                          for dofs, row, _ in self._columns])
        total = np.empty_like(local)
        # The modes are global and the boundary dofs are partitioned, so the
        # `k`-vector is summed before the dense solve. This is the whole of the
        # parallel communication of one application.
        self.comm.Allreduce(local, total)
        correction = self._cap_solve(self._theta * self._weights * total)
        # One fused pass over the potential vector instead of `k` separate
        # ones. At the truncations this exists for, `k` is in the hundreds per
        # boundary, so `k` calls to `axpy` would read `k` potential vectors per
        # block-0 Krylov iteration.
        y.maxpy(-correction, self._Z)

    def applyTranspose(self, pc, x, y):
        """Refused; the transpose application is not implemented.

        Two reasons, either sufficient. pyadjoint solves `adjoint(J)` with the
        forward options, so an adjoint solve reaches `apply` on the adjoint
        operator and never this method, which is why `CondensedBlockPC` refuses
        one as well. And the map this class applies is not symmetric even
        though its operator is: the leading term comes from one multigrid
        V-cycle and the columns `Z` from an accurate solve, so the two halves of
        the correction are built to different accuracies. A silent `apply` here
        would precondition a transposed solve with a map that is close to the
        right one and not equal to it.
        """
        raise NotImplementedError(
            "gadopt.LowRankPotentialPC has no transpose application. An "
            "adjoint solve reaches the forward apply, because pyadjoint solves "
            "adjoint(J) with the forward solver options.")

    def view(self, pc, viewer=None):
        super().view(pc, viewer)
        # The base class quietly returns on a missing or non-ASCII viewer, so
        # repeat its test before writing anything of our own.
        if viewer is None or viewer.getType() != PETSc.Viewer.Type.ASCII:
            return
        viewer.printfASCII(
            f"Low-rank potential preconditioner, {self._n_modes} modes, "
            f"{self.column_builds} build(s)\n")
        self.ksp.view(viewer)


class SubstitutedDisplacementPC(fd.AuxiliaryOperatorPC):
    r"""Precondition the displacement Schur complement of a coupled GIA solve.

    `CoupledInternalVariableSolver` keeps the internal variables `m_i` as
    unknowns next to the displacement `u`. Eliminating them exactly from the
    coupled Jacobian gives the displacement operator of the substituted solver
    (`InternalVariableSolver`), because the backward-Euler update

    $$ m_i^{new} = \frac{m_i^{old} + (dt/\tau_i)\,d(u)}{1 + dt/\tau_i} $$

    is linear in the deviatoric strain `d(u)` and the internal-variable block
    is a cell-local DG mass matrix. The eliminated operator is therefore the
    elastic displacement block minus the viscous part of the shear response:

    $$ S = A_{uu} - \sum_i 2\mu_i \frac{dt}{\tau_i + dt}
           \int d(v) : d(u) \, dx $$

    which has shear coefficient `eta_eff = sum_i mu_i tau_i / (tau_i + dt)`.

    This class builds that operator as the preconditioning matrix for the
    displacement split of a Schur fieldsplit that eliminates the internal
    variables first. It reuses the elastic block `A_uu` handed to it by the
    fieldsplit, which already carries the Nitsche boundary terms and the
    free-surface prestress term, and subtracts the volume correction above.
    It differs from the exact Schur complement in two places. The exact
    complement carries the L2 projection of `d(u)` onto the DQ1
    internal-variable space, which for a Q2 displacement on hexahedra is not
    the identity, while the correction here uses `d(u)` itself; that is a
    volume difference. And the boundary terms of `A_uu` keep the elastic
    coefficient `mu0`, so on a boundary with a weak normal condition the two
    differ by a boundary term as well. GAMG then runs on a sparse matrix that
    is spectrally close to the substituted operator.

    The application context must carry:

    - `approximation`: the `InternalVariableApproximation` of the solve, for
      `shear_modulus`, `maxwell_times` and `deviatoric_strain`.
    - `dt`: the time step.
    - `scaling_factor` (optional, default 1): the factor the coupled solver
      applies to the displacement residual.
    - `displacement_near_nullspace` (optional): a callable that takes the
      displacement space and returns a `VectorSpaceBasis`. It is used when the
      fieldsplit hands over no near-nullspace, which is what GAMG needs for
      the rigid-body modes.

    Options for the inner solver use the `aux_` prefix, for example
    `fieldsplit_1_aux_pc_type: gamg`. The matrix is flagged SPD.
    """

    def form(self, pc: PETSc.PC, test, trial):
        _, P = pc.getOperators()
        if P.getType() != "python":
            raise ValueError(
                f"{type(self).__name__} needs a matrix-free operator "
                "(mat_type matfree) so that it can read the displacement "
                "block's bilinear form."
            )
        context = P.getPythonContext()
        if not context.on_diag:
            raise ValueError("Only makes sense to precondition a diagonal block")
        elastic_block = context.a
        bcs = context.row_bcs

        appctx = self.get_appctx(pc)
        missing = [key for key in ("approximation", "dt") if key not in appctx]
        if missing:
            raise KeyError(
                f"{type(self).__name__} needs {missing} in the application "
                "context; CoupledInternalVariableSolver.set_solver_options sets them."
            )
        approximation = appctx["approximation"]
        dt = appctx["dt"]
        scaling_factor = appctx.get("scaling_factor", 1)

        # Use the arguments of the extracted block so that the correction lives
        # on the same (sub)space as the elastic block it is added to.
        block_test, block_trial = elastic_block.arguments()
        # Reuse the quadrature degree of the elastic block's cell integrals so
        # that the two parts of the form are integrated consistently.
        degrees = {
            integral.metadata().get("quadrature_degree")
            for integral in elastic_block.integrals()
            if integral.integral_type() == "cell"
        }
        degrees.discard(None)
        dx = fd.dx(degree=max(degrees)) if degrees else fd.dx

        # Viscous part of the shear response that the eliminated internal
        # variables remove from the elastic block. Each Maxwell element with
        # shear modulus mu_i and Maxwell time tau_i contributes the fraction
        # dt/(tau_i + dt) of its elastic stiffness after one implicit step.
        # These are the unscaled Maxwell times: for a power-law rheology the
        # residual scales them by the power-law factor, so this operator is
        # right for a Newtonian rheology only.
        strain = approximation.deviatoric_strain(block_trial)
        correction = 0
        for mu_i, tau_i in zip(
            approximation.shear_modulus, approximation.maxwell_times
        ):
            correction += 2 * mu_i * dt / (tau_i + dt)
        viscous_part = (
            scaling_factor
            * fd.inner(fd.nabla_grad(block_test), correction * strain)
            * dx
        )
        return elastic_block - viscous_part, bcs

    def set_nullspaces(self, pc: PETSc.PC):
        """Copy the parent nullspaces, and build the near-nullspace if absent."""
        super().set_nullspaces(pc)
        Pmat = self.P.petscmat
        if Pmat.getNearNullSpace().handle != 0:
            return
        builder = self.get_appctx(pc).get("displacement_near_nullspace")
        if builder is None:
            return
        V = get_function_space(pc.getDM()).collapse()
        Pmat.setNearNullSpace(builder(V).nullspace())

    def initialize(self, pc: PETSc.PC):
        super().initialize(pc)
        mat = self.P.petscmat
        mat.setOption(mat.Option.SPD, True)


def _restrict_to_mesh(form, mesh):
    """Keep only the integrals of `form` written on `mesh`.

    Slate compiles an expression whose integrals are on ONE mesh, and the
    self-gravity block-0 form spans two: the potential on the parent mesh and
    the displacement and internal variables on the mantle submesh. Extracting
    the `(u, M)` sub-block is enough on the forward path, where every surviving
    integral is on the submesh. It is NOT enough on an adjoint operator: one
    cell integral on the PARENT mesh survives the same extraction, and Slate
    then fails with `too many values to unpack (expected 1)` out of
    `slate/slac/compiler.py:_compile_expression_comm`.

    Measured on the annulus with a fluid core
    (`NOTES/team/lowrank-block0/diag_adj.py`): the forward `(u, M)` block has
    15 integrals, all on the submesh; the adjoint's has one more, on the
    parent mesh.

    **That integral is identically zero**, and this function exists because
    the splitter does not reduce it. Its integrand is

        conj(theta * sum_i grad([v_0[0..5], 0, ..., 0])[6, i]
                    * grad([v_1[0..5], 0, ..., 0])[6, i])

    the potential Laplacian with the potential slot, component 6, already set
    to `Zero` by `ExtractSubBlock.argument`. UFL folds `Grad(Zero)` and does
    not fold `Indexed(Grad(ListTensor), 6)`, so the integrand survives as a
    symbol with no value: `expand_derivatives` on it returns a form with no
    integrals. It appears only on an adjoint operator because `ufl.adjoint`
    reorders the arguments after `derivative` has run, and a forward block
    reaches this class already expanded.

    So this filter changes no number, on either path, and it proves that on
    every call: the dropped integrals are expanded, and a form that keeps any
    integral after `expand_derivatives` is refused. A genuine cross-mesh
    `(u, M)` coupling on the parent mesh would belong in `A_uM`, and dropping
    it would change `S_uu` with nothing in any log to say so. The proof is one
    `expand_derivatives` on one integral, once per `initialize`.

    Args:
      form: the extracted `(u, M)` sub-block.
      mesh: the mesh the internal-variable elimination runs on.

    Returns:
      The form with the integrals on other meshes removed, or the form itself
      when every integral is already on `mesh`, which is every forward call.
    """
    kept = [integral for integral in form.integrals()
            if integral.ufl_domain() is mesh]
    if len(kept) == len(form.integrals()):
        return form
    if not kept:
        raise ValueError(
            "gadopt.CondensedBlockPC found no integral of the "
            "(displacement, internal variable) block on the displacement's "
            f"own mesh {mesh}. There is then nothing to eliminate and the "
            "block-0 form is not the one this class was written for.")
    dropped = [integral for integral in form.integrals()
               if integral.ufl_domain() is not mesh]
    # The proof that the filter changes no number: every dropped integral
    # expands to nothing.
    if not expand_derivatives(ufl_Form(dropped)).empty():
        raise ValueError(
            "gadopt.CondensedBlockPC found a (displacement, internal "
            "variable) coupling on a mesh other than the displacement's own "
            f"mesh {mesh} that does not expand to zero. Dropping it would "
            "change the eliminated block silently, so it is refused; the term "
            "belongs in the displacement-internal-variable coupling block.")
    return ufl_Form(kept)


def _split_mixed_coefficients(form):
    """Replace every mixed-space coefficient of `form` by its components.

    Slate compiles an expression whose arguments and coefficients live on ONE
    mesh. The self-gravity block-0 space spans two: the potential on the parent
    mesh and the displacement on the mantle submesh. Extracting the `(u, M)`
    sub-block makes the ARGUMENTS single-mesh, and a coefficient on the whole
    mixed space still spans both, so Slate refuses the form with
    `too many values to unpack (expected 1)` out of
    `slate/slac/compiler.py:_compile_expression_comm`.

    On the forward path the question never arises. Firedrake reaches this class
    through `createSubMatrix`, which runs `solving_utils.split`, and that
    replaces the mixed solution by its per-field components before the form
    ever gets here. An adjoint solve builds its operator from
    `adjoint(dFdu)` and hands over a form whose coefficients are still on the
    mixed space, so the same class meets a form the forward path never
    produces.

    This does what `solving_utils.split` does to `J`: rebuild each mixed
    coefficient as a `ufl.as_vector` of the scalar components of its
    sub-functions, in field order, and substitute it. A form with no mixed
    coefficient is returned unchanged, which is every forward call.

    Args:
      form: the extracted sub-block, a UFL form.

    Returns:
      The same form with every mixed-space coefficient replaced.
    """
    replacements = {}
    for coefficient in form.coefficients():
        space = coefficient.function_space()
        if space is None or len(space) <= 1:
            continue
        components = []
        for piece in fd.split(coefficient):
            if piece.ufl_shape == ():
                components.append(piece)
            else:
                # A tensor-valued field (the combined internal variables are
                # `(n, d, d)`) contributes every scalar component, in the
                # order `as_vector` expects.
                components.extend(piece[index]
                                  for index in np.ndindex(piece.ufl_shape))
        replacements[coefficient] = ufl_as_vector(components)
    if not replacements:
        return form
    return fd.replace(form, replacements)


def internal_variable_condensation(A, keep: int = 0, eliminate: int = 1):
    r"""The Slate Schur complement of the cell-local internal-variable block.

    The coupled internal-variable Jacobian couples the displacement `u` to the
    combined history field `M` through the two off-diagonal blocks, and the
    `M` block itself is block-diagonal per cell: a DG mass matrix scaled by
    `1/dt + 1/tau_i` per Maxwell element, plus the coupling between elements
    that a power-law rheology introduces. Its inverse is therefore cell-local
    and exact, and eliminating `M` gives the exact Schur complement

    $$ S_{uu} = A_{uu} - A_{uM} A_{MM}^{-1} A_{Mu} $$

    on the displacement space. All Maxwell elements live in the one field, so
    the number of elements never appears here and the expression is the same
    for `n = 1` and for `n = 4`.

    This is written once and used by both routes that eliminate `M`:
    `InternalVariableSCPC`, which eliminates it on every inner iteration of a
    Krylov solve over the pair `(u, M)`, and `CondensedBlockPC`, which
    eliminates it once per block-0 application. Two copies of one Slate
    expression would be two chances for a sign or a transpose to drift apart,
    and a preconditioner built from a slightly different operator still
    converges, only more slowly.

    Args:
      A: a Slate `Tensor` of the mixed bilinear form. It may hold more fields
        than the two named here (the block-0 form of the self-gravity solver
        holds `(u, M, psi)`); only the two named blocks are read.
      keep: the field index of the displacement, which stays in the condensed
        system.
      eliminate: the field index of the combined internal-variable field.

    Returns:
      `(S, inverse)`, the Slate expression for the condensed displacement
      operator and the Slate inverse of the `M` block. The inverse is returned
      because the caller needs the same expression for the right-hand side
      elimination and for the back-substitution.
    """
    blocks = A.blocks
    # One Slate inverse of the cell-local internal-variable block, which for a
    # power-law rheology also holds the coupling between elements, so this is
    # the exact tangent elimination and not an approximation of it.
    inverse = blocks[eliminate, eliminate].inv
    condensed_operator = (blocks[keep, keep]
                          - blocks[keep, eliminate] * inverse
                          * blocks[eliminate, keep])
    return condensed_operator, inverse


def single_domain_slate_form(form):
    """The integrals of `form` that Slate can compile on one mesh.

    Leaves out every exterior-facet integral whose integrand contains a
    restricted expression. On the mechanics submesh an exterior-facet integrand
    needs no restriction of its own, so a restriction there comes from a field
    of the parent mesh evaluated on the parent's interior facet, through a
    measure intersected with the parent's `dS`. The sea-level load is such a
    term: its displacement block contains `avg(psi)` through the sheet. Slate
    merges the kernels of one mesh and fails on that facet map with
    `KeyError: 'facet_1'`, and in a pytest process the same failure has been
    seen as a segmentation fault.

    The result is used only to build a preconditioner, so leaving a term out
    changes the convergence rate and not the solution. For the sea-level load
    the missing term is the weight of the ocean column,
    `c B_mu g rho_w B C (u.n)(w.n)`, on the surface facets only. That term
    belongs to the consistent tangent, so the filtered complement is the
    approximation, and it is stiffer than the exact block along a rigid
    translation in proportion to the ocean area (`CondensedBlockPC`, "The
    rigid translations"). The internal variable block and its couplings
    contain no such integral, so the back-substitution is exact.

    Args:
      form: a bilinear form.

    Returns:
      `form` itself when nothing is left out, otherwise a new `Form`.
    """
    kept = []
    for integral in form.integrals():
        if integral.integral_type() == "exterior_facet" and any(
                isinstance(node, Restricted)
                for node in unique_pre_traversal(integral.integrand())):
            continue
        kept.append(integral)
    if len(kept) == len(form.integrals()):
        return form
    return ufl_Form(kept)


class InternalVariableSCPC(fd.SCPC):
    r"""Static condensation of the DG internal variables of a coupled GIA solve.

    The coupled internal-variable Jacobian has a displacement block and one
    cell-local block for the internal-variable field (a DG mass matrix scaled
    by `1/dt + 1/tau_i` per Maxwell element, plus the cross coupling between
    elements that a power-law rheology introduces). Slate eliminates that
    block cell by cell and assembles the condensed displacement operator

    $$ S = A_{uu} - A_{uM} A_{MM}^{-1} A_{Mu} $$

    as a sparse matrix on the displacement space, which is the exact Schur
    complement of the coupled system. The condensed system is solved with the
    options under the `condensed_field_` prefix, and the internal variables
    are recovered locally afterwards. Every Maxwell element lives in the one
    field, so the elimination is always of field 1 and the number of elements
    never appears here. For a power-law rheology the cross coupling between
    elements sits inside the `M` block, so its Slate inverse is the exact
    tangent elimination.

    `SCPC`'s own Schur builder assumes the eliminated fields come before the
    kept one (its default keeps the last field), and fails on the `(u, M)`
    layout where the displacement comes first. This class therefore writes
    the condensed system and the back-substitution itself, in
    `condensed_system` and `local_solver_calls`, as one Slate inverse of the
    `M` block. On top of that it adds two things to `SCPC`.

    **Nullspaces.** `SCPC` reads `condensed_field_nullspace` from the
    application context and sets it on the condensed operator. GAMG on the
    displacement operator also needs the rigid-body modes as a near-nullspace,
    and CG on a singular operator needs the transpose nullspace to make the
    right-hand side consistent, so this class also reads
    `condensed_field_near_nullspace` and `condensed_field_transpose_nullspace`.
    Each is a callable taking the condensed space and returning a
    `VectorSpaceBasis`; `CoupledInternalVariableSolver` sets them from its
    `nullspace`, `transpose_nullspace` and `near_nullspace` arguments.

    **Operator reuse.** `SCPC.update` reassembles the condensed matrix on every
    preconditioner setup, which PETSc requests on every linear solve. A
    Newtonian march with a fixed time step has a constant Jacobian, so the
    condensed matrix and the GAMG hierarchy built on it can serve the whole
    march. This class reads `operator_version` from the application context
    and reassembles only when the version differs from the one the current
    matrix was built with. `None` means "always rebuild", which the solver
    publishes when the Jacobian depends on the solution (a power-law
    rheology, where the operator changes within one Newton solve). Without
    the key the class behaves as `SCPC` does. `assembly_count` records how
    many times the condensed operator has been assembled.

    A replay or a derivative sweep of the tape does not run the solver's
    `solve`, so the solver does not move the version there. For the solve
    of each step block, the step block publishes a key of the block's saved
    coefficients in place of the version
    (`gadopt.gia_step_adjoint.tape_operator_version`), which moves where the
    forward version moved. Around Firedrake's own solve block (multiplier
    DtN, DG history) the sweep markers publish the key in the solver's
    application context, which the replay solver of that block shares and
    its adjoint and tangent solvers do not, so there the key reaches the
    replay only. Two more markers also force a reassembly: the
    tape sweep counter `gia_tape_sweep`
    (`gadopt.gia_step_adjoint.TapeSweepMarkerBlock`), which moves when a
    replay at a new control value or a derivative sweep starts, and the
    effective history step `dt / alpha` (`_context_dt`), which a step block
    binds to its own forward step around each of its solves. In a forward
    run neither moves without the version, so the reuse there is unchanged.

    This class reads the attributes `cxt`, `weight`, `S` and `S_pc` of `SCPC`,
    and `CoupledInternalVariableSolver` reads `_bases` of Firedrake's
    `MixedVectorSpaceBasis` to hand over the displacement nullspaces. Both
    were written against Firedrake main of 2026-08-06 (450aa7905); a
    Firedrake update can change any of these.

    Select with `pc_type: python`, `pc_python_type: gadopt.InternalVariableSCPC`
    and `pc_sc_eliminate_fields: "1"`. The operator must be matrix-free
    (`mat_type: matfree`).
    """

    def condensed_system(self, A, rhs, elim_fields, prefix, pc):
        blocks = A.blocks
        vectors = AssembledVector(rhs).blocks
        if list(elim_fields) != [1] or len(rhs.subfunctions) != 2:
            raise ValueError(
                "InternalVariableSCPC keeps the displacement (field 0) and "
                "eliminates the internal-variable field (field 1) of a two-field "
                f"space; got eliminated fields {list(elim_fields)} of "
                f"{len(rhs.subfunctions)}."
            )
        condensed_operator, inverse = internal_variable_condensation(A)
        condensed_rhs = vectors[0] - blocks[0, 1] * inverse * vectors[1]
        return LAContext(condensed_operator, condensed_rhs, (0,)), inverse

    def local_solver_calls(self, A, rhs, solution, elim_fields, inverse):
        displacement = AssembledVector(solution.subfunctions[0])
        field_rhs = AssembledVector(rhs.subfunctions[1])
        # Back-substitute: M = A_MM^-1 (b_M - A_Mu u), cell by cell.
        local_solution = inverse * (field_rhs - A.blocks[1, 0] * displacement)
        return [
            functools.partial(
                get_assembler(
                    local_solution, form_compiler_parameters=self.cxt.fc_params
                ).assemble,
                tensor=solution.subfunctions[1],
            )
        ]

    @PETSc.Log.EventDecorator("SCPCInit")
    def initialize(self, pc):
        """Build the condensed system, its solver and the local recovery.

        This is `SCPC.initialize` of Firedrake main (2026-08-06) with one
        change: a strong boundary condition on a *component* of the
        displacement (`ux`, `uy`, `uz` in the G-ADOPT boundary dictionary)
        is carried over to the same component of the condensed space, where
        `SCPC` refuses it because the component subspace has no field index
        of its own. `SCPC`'s guard against more than three fields is dropped
        on purpose: `condensed_system` enforces the two-field layout. Everything
        else is unchanged, so the attributes the rest of the class reads
        (`cxt`, `weight`, `S`, `S_pc`, `condensed_ksp`) are the ones `SCPC`
        defines.
        """
        from firedrake.bcs import DirichletBC
        from firedrake.function import Function
        from firedrake.cofunction import Cofunction
        from firedrake.functionspace import FunctionSpace
        from firedrake.matrix_free.operators import ImplicitMatrixContext
        from firedrake.parloops import par_loop, INC
        from firedrake.slate.slate import Tensor
        from ufl import dx
        import numpy as np

        prefix = (pc.getOptionsPrefix() or "") + "condensed_field_"
        A, P = pc.getOperators()
        self.cxt = A.getPythonContext()
        if not isinstance(self.cxt, ImplicitMatrixContext):
            raise ValueError("Context must be an ImplicitMatrixContext")

        self.bilinear_form = self.cxt.a
        # The form that Slate compiles. It leaves out the exterior-facet
        # integrals of the mechanics mesh that read the parent's interior
        # facet through a restriction (`avg(psi)`), which Slate cannot merge
        # into one kernel (`KeyError: 'facet_1'`). See
        # `single_domain_slate_form`.
        slate_form = single_domain_slate_form(self.bilinear_form)
        #: How many integrals of the operator the condensed matrix leaves out.
        #: Zero without a sea-level load.
        self.dropped_integrals = (len(self.bilinear_form.integrals())
                                  - len(slate_form.integrals()))

        # Retrieve the mixed function space
        W = self.bilinear_form.arguments()[0].function_space()

        elim_option = (pc.getOptionsPrefix() or "") + "pc_sc_eliminate_fields"
        # By default, we condense down to the last field in the mixed space.
        elim_fields = PETSc.Options().getIntArray(elim_option, range(len(W) - 1))
        elim_fields = list(map(int, elim_fields))

        condensed_fields = list(set(range(len(W))) - set(elim_fields))
        if len(condensed_fields) != 1:
            raise NotImplementedError("Cannot condense to more than one field")

        c_field, = condensed_fields

        # Need to duplicate a space which is NOT
        # associated with a subspace of a mixed space.
        Vc = FunctionSpace(W.mesh()[c_field], W[c_field].ufl_element())
        bcs = []
        for bc in self.cxt.row_bcs:
            space = bc.function_space()
            # A component subspace (`Z.sub(0).sub(1)`) has no index of its
            # own; its field is the index of its parent and its component
            # selects the same component of the condensed space.
            component = space.component
            field = space.parent.index if component is not None else space.index
            if field != c_field:
                raise NotImplementedError("Strong BC set on unsupported space")
            target = Vc if component is None else Vc.sub(component)
            bcs.append(DirichletBC(target, 0, bc.sub_domain))

        mat_type = PETSc.Options().getString(prefix + "mat_type", "aij")

        self.c_field = c_field
        self.condensed_rhs = Cofunction(Vc.dual())
        self.residual = Cofunction(W.dual())
        self.solution = Function(W)

        shapes = (Vc.finat_element.space_dimension(), np.prod(Vc.shape))
        domain = "{[i,j]: 0 <= i < %d and 0 <= j < %d}" % shapes
        instructions = """
        for i, j
            w[i,j] = w[i,j] + 1
        end
        """
        self.weight = Function(Vc)
        par_loop((domain, instructions), dx, {"w": (self.weight, INC)})
        with self.weight.dat.vec_rw as wc:
            wc.reciprocal()

        # Get expressions for the condensed linear system
        A_tensor = Tensor(slate_form)
        reduced_sys, schur_builder = self.condensed_system(
            A_tensor, self.residual, elim_fields, prefix, pc
        )
        S_expr = reduced_sys.lhs
        r_expr = reduced_sys.rhs

        # Construct the condensed right-hand side
        self._assemble_Srhs = get_assembler(
            r_expr, bcs=bcs, form_compiler_parameters=self.cxt.fc_params
        ).assemble

        # Allocate and set the condensed operator
        form_assembler = get_assembler(
            S_expr,
            bcs=bcs,
            form_compiler_parameters=self.cxt.fc_params,
            mat_type=mat_type,
            options_prefix=prefix,
            appctx=self.get_appctx(pc),
        )
        self.S = form_assembler.allocate()
        self._assemble_S = form_assembler.assemble

        self._assemble_S(tensor=self.S)
        Smat = self.S.petscmat

        # If a different matrix is used for preconditioning,
        # assemble this as well
        if A != P:
            self.cxt_pc = P.getPythonContext()
            P_tensor = Tensor(single_domain_slate_form(self.cxt_pc.a))
            P_reduced_sys, _ = self.condensed_system(
                P_tensor, self.residual, elim_fields, prefix, pc
            )
            S_pc_expr = P_reduced_sys.lhs
            self.S_pc_expr = S_pc_expr

            # Allocate and set the condensed operator
            form_assembler = get_assembler(
                S_pc_expr,
                bcs=bcs,
                form_compiler_parameters=self.cxt.fc_params,
                mat_type=mat_type,
                options_prefix=prefix,
                appctx=self.get_appctx(pc),
            )
            self.S_pc = form_assembler.allocate()
            self._assemble_S_pc = form_assembler.assemble

            self._assemble_S_pc(tensor=self.S_pc)
            Smat_pc = self.S_pc.petscmat

        else:
            self.S_pc_expr = S_expr
            Smat_pc = Smat

        # Get nullspace for the condensed operator (if any).
        # This is provided as a user-specified callback which
        # returns the basis for the nullspace.
        nullspace = self.cxt.appctx.get("condensed_field_nullspace", None)
        if nullspace is not None:
            nsp = nullspace(Vc)
            Smat.setNullSpace(nsp.nullspace())

        # Create a SNESContext for the DM associated with the trace problem
        self._ctx_ref = self.new_snes_ctx(
            pc, S_expr, bcs, mat_type, self.cxt.fc_params, options_prefix=prefix
        )

        # Push new context onto the dm associated with the condensed problem
        c_dm = Vc.dm

        # Set up ksp for the condensed problem
        c_ksp = PETSc.KSP().create(comm=pc.comm)
        c_ksp.incrementTabLevel(1, parent=pc)

        # Set the dm for the condensed solver
        c_ksp.setDM(c_dm)
        c_ksp.setDMActive(PETSc.KSP.DMActive.ALL, False)
        c_ksp.setOptionsPrefix(prefix)
        c_ksp.setOperators(A=Smat, P=Smat_pc)
        self.condensed_ksp = c_ksp

        with dmhooks.add_hooks(c_dm, self, appctx=self._ctx_ref, save=False):
            c_ksp.setFromOptions()

        # Set up local solvers for backwards substitution
        self.local_solvers = self.local_solver_calls(
            A_tensor, self.residual, self.solution, elim_fields, schur_builder
        )

        # Additions to `SCPC.initialize` start here.
        self.assembly_count = 1
        self._markers = self._published_markers()

        appctx = self.cxt.appctx
        matrices = [Smat]
        if hasattr(self, "S_pc"):
            matrices.append(Smat_pc)
        transpose_nullspace = appctx.get("condensed_field_transpose_nullspace")
        if transpose_nullspace is not None:
            basis = transpose_nullspace(Vc).nullspace()
            for matrix in matrices:
                matrix.setTransposeNullSpace(basis)
        near_nullspace = appctx.get("condensed_field_near_nullspace")
        if near_nullspace is not None:
            basis = near_nullspace(Vc).nullspace()
            for matrix in matrices:
                matrix.setNearNullSpace(basis)

    def _published_markers(self):
        """What says whether the condensed operator moved, from the context.

        The operator version the solver publishes (or a sentinel), the tape
        sweep counter and the effective history step. The sentinel is a fresh
        object, so a context without a version never compares equal to a
        stored one and the operator is rebuilt on every update, which is what
        `SCPC` does.

        Returns:
          `(version, sweep, step)`.
        """
        ctx = self.cxt.appctx
        return (ctx.get("operator_version", object()), ctx.get("gia_tape_sweep"),
                _context_dt(ctx))

    def update(self, pc):
        markers = self._published_markers()
        if markers[0] is not None and markers == self._markers:
            return
        self._markers = markers
        self.assembly_count += 1
        super().update(pc)


class CondensedBlockPC(fd.preconditioners.base.PCBase):
    r"""Block-0 preconditioner that eliminates the internal variables once.

    `SelfGravitatingGIASolver` on the full layout has a block 0 over the three
    fields `(u, M, psi)`: the displacement, the combined internal-variable
    history field and the gravitational potential. `M` is a DG field of shape
    `(n, d, d)` and carries about 85 percent of the block-0 unknowns, and its
    Jacobian block is block-diagonal per cell. This class does the whole
    block-0 solve, with `M` eliminated exactly once:

        r_u' = r_u - A_uM A_MM^-1 r_M                 Slate, cell-local
        solve [[S_uu, A_upsi], [A_psiu, A_psipsi]] (u, psi) = (r_u', r_psi)
        M    = A_MM^-1 (r_M - A_Mu u)                 Slate, cell-local

    with `S_uu = A_uu - A_uM A_MM^-1 A_Mu` the exact Schur complement that
    `internal_variable_condensation` writes. Block 0's own KSP is therefore
    `preonly`: one application of this class is one elimination, one Krylov
    solve on the `(u, psi)` system and one back-substitution.

    The alternative route, `InternalVariableSCPC` inside a two-split sweep over
    `(u, M)` and `psi`, is kept (`selfgrav_dtn_iterative_solver_parameters(
    condensed=False, block0="pair")`). There `M` rides in every block-0 Krylov
    vector and the elimination runs on every block-0 inner iteration, about
    900 times per production time step.

    **Everything here is preconditioner-side.** The residual, the mixed space,
    the tape and the adjoint are untouched, so the answer is the answer the
    direct preset gives and the only quantities that move are iteration counts
    and wall clock.

    ## The operator

    The four blocks are assembled sparse matrices held in a `PETSc.Mat` of
    type nest, in the order `(u, psi)`. The order is not cosmetic: the
    fieldsplit takes its index sets from the nest, so split 0 is the
    displacement block and split 1 the potential block, and a nest built the
    other way round would apply the displacement split's preconditioner and the
    near-incompressible modes to the potential Laplacian without raising
    anything.

    `S_uu` comes from the Slate expression; `A_upsi`, `A_psiu` and `A_psipsi`
    are sub-blocks of the block-0 bilinear form, extracted with
    `ExtractSubBlock` and assembled as `aij`. `A_psipsi` is the potential
    Laplacian with the DtN boundary terms, and it is marked SPD so that GAMG
    uses its symmetric path on it.

    ## Options

    All under this preconditioner's own prefix plus `condensed_` (under the
    shipped preset, `dtn_fieldsplit_0_condensed_`): `ksp_*` for the `(u, psi)`
    Krylov solve, `pc_type fieldsplit` with `pc_fieldsplit_type multiplicative`
    for the sweep, and `fieldsplit_0_*` / `fieldsplit_1_*` for the
    displacement and potential splits.

    ## The application context

    The key names are the ones `InternalVariableSCPC` reads, so
    `SelfGravitatingGIASolver._attach_context` publishes one set
    for both routes:

    - `operator_version` and `gia_solve_index`: the staleness markers that
      `_RebuildRule` reads (option `gia_rebuild`, shared with the
      `Real`-block complement). A Newtonian march at fixed `dt` has a
      constant Jacobian, so the four blocks and the GAMG hierarchies built on
      them serve the whole march; the class reassembles when the version
      moves. `None` (a power law, a moving coastline) means the Jacobian
      depends on the state; the rule then rebuilds every few nonlinear
      solves, counted by `gia_solve_index`.
    - `condensed_field_nullspace`, `condensed_field_transpose_nullspace`,
      `condensed_field_near_nullspace`: each a callable taking the
      displacement space and returning a `VectorSpaceBasis`. The first two are
      set on `S_uu` so that the Krylov solve works on a consistent system (on
      a nonsymmetric condensed operator the left kernel is not the right one,
      which is why both are read); the third is the near-nullspace GAMG
      coarsens onto, the rigid-body modes plus the low-degree divergence-free
      fields by default.

    ## The rigid translations

    With a fluid core, a rigid translation of the mantle together with the
    potential it induces is a near-null direction of block 0. The `Real`
    rows of `CentreOfMass` fix the translation in the full system, and
    block 0 does not see them. The exact block 0 (`ReducedGIABlockPC`) keeps
    this property at every ocean area. The complement here leaves out the
    weight of the ocean column of the sea-level load, because Slate cannot
    compile that term (`single_domain_slate_form`). That omission makes the
    complement an approximation of block 0, and it stiffens the translation
    in proportion to the ocean area: the fraction of the translation
    stiffness that is left after the potential responds is 0.003 to 0.014
    at 5 percent ocean and 0.15 at 95 percent ocean, against 6e-4 to 7e-4
    in the exact block (1000 km test sphere, NOTES/design/block0/). With a
    small ocean the translations are therefore near-null directions of this
    complement too, and the inner Krylov solve can stall on a right-hand
    side that holds a translation. This class has no translation deflation
    (`_TranslationDeflation` serves `ReducedGIABlockPC` only).

    ## What is refused

    A block-0 space that does not have exactly three fields (the Quadrature
    family of the GIA solver has two), and a strong boundary
    condition on anything but the displacement. A strong condition on the
    displacement is supported: it is carried into `S_uu` by the assembler, as
    `firedrake.SCPC` carries it into its condensed operator, and the rows it
    owns are emptied in the rectangular `A_upsi`. Production 3-D and every
    annulus test use the weak forms (`un`, `normal_stress`) instead.

    `applyTranspose` raises: pyadjoint solves `adjoint(J)` with the forward
    options, so an adjoint solve of this system reaches the forward `apply`,
    and a caller that does arrive at the transpose has reached a path this
    class does not cover.

    Select with `pc_type: python`, `pc_python_type: gadopt.CondensedBlockPC`
    and `ksp_type: preonly` on block 0. The block-0 operator must be
    matrix-free.
    """

    needs_python_pmat = True

    #: The field indices of the block-0 mixed space. Fixed by the DG family
    #: of `gadopt.gia_solver.SelfGravitatingGIASolver`: displacement first,
    #: the combined history field second, the potential third.
    DISPLACEMENT, INTERNAL_VARIABLE, POTENTIAL = 0, 1, 2

    def initialize(self, pc):
        """Assemble the four blocks, build the nest and its Krylov solve."""
        from firedrake.bcs import DirichletBC
        from firedrake.cofunction import Cofunction
        from firedrake.function import Function
        from firedrake.functionspace import FunctionSpace
        from firedrake.formmanipulation import ExtractSubBlock
        from firedrake.matrix_free.operators import ImplicitMatrixContext
        from firedrake.parloops import par_loop, INC
        from firedrake.slate.slate import Tensor
        from ufl import dx as ufl_dx

        prefix = (pc.getOptionsPrefix() or "") + "condensed_"
        _, P = pc.getOperators()
        self.cxt = P.getPythonContext()
        if not isinstance(self.cxt, ImplicitMatrixContext):
            raise ValueError(
                "gadopt.CondensedBlockPC needs a matrix-free block-0 operator: "
                "it reads the block-0 bilinear form off the operator's Python "
                f"context, and got {type(self.cxt).__name__}.")

        self.bilinear_form = self.cxt.a
        W = self.bilinear_form.arguments()[0].function_space()
        # The field count is the guard that catches the one mismatch nothing
        # else notices: the space and the preset are independent arguments,
        # and the Quadrature family gives a block 0 of two fields with no
        # history field to eliminate.
        if len(W) != 3:
            raise ValueError(
                "gadopt.CondensedBlockPC eliminates the internal-variable "
                "field (field 1) of a three-field block-0 space "
                "(displacement, internal variables, potential); the space it "
                f"was given has {len(W)} field(s): "
                f"{[V.ufl_element() for V in W]}. A two-field block 0 is what "
                "the Quadrature family builds, and it has no internal "
                "variables to eliminate: use internal_variable_family='DG', "
                "or selfgrav_dtn_iterative_solver_parameters(condensed=True), "
                "whose block 0 is a two-way sweep.")
        # Standalone copies of the two kept fields. The sub-spaces of a mixed
        # space carry the mixed dof layout, and the assembled blocks act on
        # the individual spaces. `W.mesh()[field]` rather than `W[field].mesh()`
        # because the self-gravity space spans two meshes: the potential lives
        # on the parent mesh and the displacement on the mantle submesh.
        self.displacement_space = FunctionSpace(
            W.mesh()[self.DISPLACEMENT],
            W[self.DISPLACEMENT].ufl_element())
        self.potential_space = FunctionSpace(
            W.mesh()[self.POTENTIAL], W[self.POTENTIAL].ufl_element())

        # A strong condition on the displacement is carried into the blocks
        # the preconditioner solves on, the way `firedrake.SCPC` carries it
        # into its condensed operator. Applying it to the residual and not to
        # these blocks would precondition a system the residual does not
        # describe: the constrained rows of `S_uu` would stay coupled to the
        # interior and the solve would either stall or converge to the wrong
        # fixed point, with nothing in the log to say so. Only a condition on
        # the displacement is meaningful here; the potential rows are
        # untouched by the elimination and the history field is cell-local.
        bcs = []
        for bc in self.cxt.row_bcs:
            space = bc.function_space()
            # A component subspace (`Z.sub(0).sub(1)`) has no index of its
            # own; its field is its parent's and its component selects the
            # same component of the standalone displacement space.
            component = space.component
            field = space.parent.index if component is not None else space.index
            if field != self.DISPLACEMENT:
                raise NotImplementedError(
                    "gadopt.CondensedBlockPC supports a strong boundary "
                    "condition on the displacement (field 0) only; got one on "
                    f"field {field}.")
            target = (self.displacement_space if component is None
                      else self.displacement_space.sub(component))
            bcs.append(DirichletBC(target, 0, bc.sub_domain))
        self._bcs = bcs
        # The rows of the rectangular `u`-`psi` coupling block that the
        # condition owns. `S_uu` gets an identity row there from the assembler,
        # so the coupling row must be empty for the two to describe one
        # equation `u = 0` on that degree of freedom. The columns of `A_psiu`
        # need no such treatment: the constrained entries of the incoming
        # residual are zero (the matrix-free block-0 operator eliminates them),
        # so the displacement this class returns is zero there and those
        # columns are multiplied by zero.
        self._constrained_rows = self._bc_rows(bcs)

        self.residual = Cofunction(W.dual())
        self.solution = Function(W)
        self.condensed_rhs = Cofunction(self.displacement_space.dual())

        # The multiplicity of every displacement degree of freedom: the number
        # of cells that hold it. A Slate vector expression is assembled cell by
        # cell and the contributions are summed, so a continuous field read
        # back through `AssembledVector` arrives multiplied by that count. The
        # incoming residual is therefore divided by it first, and the sum
        # reproduces it exactly. The internal-variable field is discontinuous,
        # so its multiplicity is one everywhere and it needs no such scaling.
        # This is what `firedrake.SCPC` does with the same name.
        shapes = (self.displacement_space.finat_element.space_dimension(),
                  np.prod(self.displacement_space.shape))
        domain = "{[i,j]: 0 <= i < %d and 0 <= j < %d}" % shapes
        instructions = """
        for i, j
            w[i,j] = w[i,j] + 1
        end
        """
        self.weight = Function(self.displacement_space)
        par_loop((domain, instructions), ufl_dx, {"w": (self.weight, INC)})
        with self.weight.dat.vec_rw as weight:
            weight.reciprocal()

        # -- the Slate half: the elimination, the complement, the recovery --
        # Slate compiles an expression whose arguments live on ONE mesh, and
        # the block-0 space spans two (the potential on the parent mesh, the
        # displacement on the mantle submesh). So the Slate work is done on
        # the `(u, M)` sub-form, which is single-mesh on every configuration
        # because the history field lives on the displacement's mesh. That is
        # also exactly the form `InternalVariableSCPC` is handed by the
        # `"pair"` route's fieldsplit, so both routes condense the same two by
        # two system.
        splitter = ExtractSubBlock()
        pair_indices = (self.DISPLACEMENT, self.INTERNAL_VARIABLE)
        # `single_domain_slate_form` is applied last, and it is what makes the
        # sea-level load compile here. `_restrict_to_mesh` keeps the integrals
        # written on the displacement mesh, and the ocean column of the
        # sea-level load is one of them: it is an exterior-facet integral of
        # the submesh whose integrand carries `avg(psi)` from the parent mesh.
        # Slate meets that restriction and raises `KeyError: 'facet_1'`, which
        # inside a pytest process arrives as a segmentation fault. Everything
        # this class computes is preconditioner work, so dropping that one term
        # changes the convergence rate and not the solution; see the filter's
        # own docstring, and the class docstring for its effect on the rigid
        # translations.
        self._pair_form = single_domain_slate_form(
            _restrict_to_mesh(
                _split_mixed_coefficients(
                    splitter.split(self.bilinear_form,
                                   (pair_indices, pair_indices))),
                self.displacement_space.mesh()))
        W_pair = self._pair_form.arguments()[0].function_space()
        # The Slate right-hand side and solution live on the `(u, M)` space;
        # the mixed `(u, M, psi)` residual and solution are the vectors PETSc
        # hands over. One field-wise copy each way per application keeps the
        # two layouts apart, and the copies are rank-local memory traffic on
        # fields the elimination touches anyway.
        self._pair_residual = Cofunction(W_pair.dual())
        self._pair_solution = Function(W_pair)

        A = Tensor(self._pair_form)
        blocks = A.blocks
        S_expr, inverse = internal_variable_condensation(A, keep=0,
                                                         eliminate=1)
        vectors = AssembledVector(self._pair_residual).blocks
        # r_u' = r_u - A_uM A_MM^-1 r_M, assembled once per application.
        rhs_expr = vectors[0] - blocks[0, 1] * inverse * vectors[1]
        # M = A_MM^-1 (r_M - A_Mu u), cell by cell, once per application.
        recovery_expr = inverse * (
            AssembledVector(self._pair_residual.subfunctions[1])
            - blocks[1, 0]
            * AssembledVector(self._pair_solution.subfunctions[0]))

        fcp = self.cxt.fc_params
        self._assemble_condensed_rhs = get_assembler(
            rhs_expr, bcs=self._bcs, form_compiler_parameters=fcp).assemble
        self._assemble_internal_variables = get_assembler(
            recovery_expr, form_compiler_parameters=fcp).assemble

        displacement_assembler = get_assembler(
            S_expr, bcs=self._bcs, form_compiler_parameters=fcp, mat_type="aij",
            options_prefix=prefix, appctx=self.cxt.appctx)
        self.S_uu = displacement_assembler.allocate()
        self._assemble_S_uu = displacement_assembler.assemble

        # -- the three blocks that carry no internal variable --------------
        # The potential rows of the block-0 Jacobian hold no `M` at all (the
        # history field enters the mechanics rows only), so these three are
        # plain sub-blocks of the bilinear form with no Schur correction.
        self._sub_forms = {
            name: splitter.split(self.bilinear_form, indices)
            for name, indices in (
                ("A_upsi", (self.DISPLACEMENT, self.POTENTIAL)),
                ("A_psiu", (self.POTENTIAL, self.DISPLACEMENT)),
                ("A_psipsi", (self.POTENTIAL, self.POTENTIAL)))}
        for name, form in self._sub_forms.items():
            setattr(self, name, fd.assemble(
                form, mat_type="aij", form_compiler_parameters=fcp))
        self._assemble_blocks()

        # The nullspace bases by application-context key, built on the first
        # call of `_set_displacement_nullspaces` and attached again on every
        # operator rebuild.
        self._displacement_nullspaces = {}
        self._set_displacement_nullspaces()

        self._initialise_kept_solve(pc, prefix)

    def _initialise_kept_solve(self, pc, prefix):
        """Build the retained u/psi nest, low-rank potential PC and KSP."""
        # -- the low-rank DtN update, when the solver carries one -----------
        # `SelfGravitatingGIASolver._attach_context` publishes this key on
        # the low-rank representation and never on the multiplier one, so its
        # absence keeps every existing configuration byte for byte.
        #
        # The update lives in the potential rows alone, so it lives in the
        # potential block of the nest and nothing else here changes. It has to
        # go into the PRECONDITIONING matrix and not into a separate operator
        # matrix: PCFieldSplit extracts both the split operator and the split
        # preconditioning matrix from `P` and ignores `A` entirely (measured,
        # `NOTES/team/lowrank-block0/nest_probe2.py`), so a nest handed over as
        # the operator alone would leave the potential split solving a system
        # with no update in it, converging, with nothing in any log to say so.
        self.dtn_operator = self.cxt.appctx.get("dtn_operator")
        if self.dtn_operator is not None:
            self.potential_operator = _LowRankPotentialOperator(
                self.A_psipsi.petscmat, self.dtn_operator)
            potential_block = PETSc.Mat().createPython(
                self.A_psipsi.petscmat.getSizes(), self.potential_operator,
                comm=pc.comm)
            potential_block.setUp()
        else:
            self.potential_operator = None
            potential_block = self.A_psipsi.petscmat

        # -- the nest and its Krylov solve ---------------------------------
        # The fieldsplit takes its index sets from the nest, so this order is
        # the split order: split 0 is the displacement block.
        self.condensed_operator = PETSc.Mat().createNest(
            [[self.S_uu.petscmat, self.A_upsi.petscmat],
             [self.A_psiu.petscmat, potential_block]], comm=pc.comm)
        self.condensed_operator.setUp()
        # The two work vectors are nest vectors over the blocks' own vectors,
        # built explicitly so that the sub-vectors stay reachable: `apply`
        # writes the eliminated right-hand side into them and reads the
        # solution back out of them, field by field.
        self._rhs_blocks = (self.S_uu.petscmat.createVecRight(),
                            self.A_psipsi.petscmat.createVecRight())
        self._solution_blocks = (self.S_uu.petscmat.createVecRight(),
                                 self.A_psipsi.petscmat.createVecRight())
        self._rhs = PETSc.Vec().createNest(list(self._rhs_blocks),
                                           comm=pc.comm)
        self._solution_vec = PETSc.Vec().createNest(
            list(self._solution_blocks), comm=pc.comm)

        ksp = PETSc.KSP().create(comm=pc.comm)
        ksp.incrementTabLevel(1, parent=pc)
        ksp.setOptionsPrefix(prefix)
        ksp.setOperators(self.condensed_operator, self.condensed_operator)
        ksp.setFromOptions()
        self.condensed_ksp = ksp
        self._initialise_projected_operator(pc)

        #: Assemblies of the four blocks, including the one above: a Newtonian
        #: march at fixed `dt` must stay at 1; a state-dependent Jacobian
        #: rebuilds as `gia_rebuild` says.
        self.assembly_count = 1
        #: Eliminations of `M`, one per `apply`. The whole point of the route
        #: is that this counts applications and not inner iterations.
        self.elimination_count = 0
        # The one rebuild rule of the solver (`_RebuildRule.from_options`),
        # the same object type and the same options as the `Real`-block
        # complement on block 1, so the two blocks rebuild at the same solves.
        # Recorded after the build above, which it then describes.
        self._rule = _RebuildRule.from_options(pc)
        self._rule.record(pc)

    def _initialise_projected_operator(self, pc):
        # Keep the operator and PC matrices separate: fieldsplit must see the
        # assembled nest, while Krylov must see the same declared left kernel
        # as the outer augmented operator. A nullspace declaration alone only
        # projects the RHS and cannot repair an approximate curved-mesh kernel.
        self._retained_nullspaces = {}
        for key in ("condensed_field_nullspace", "condensed_field_transpose_nullspace"):
            if key not in self._displacement_nullspaces:
                continue
            _, space = self._displacement_nullspaces[key]
            vectors = []
            modes = list(space.getVecs())
            if space.hasConstant():
                constant = self.S_uu.petscmat.createVecRight()
                constant.set(1.)
                constant.normalize()
                modes.append(constant)
            for u in modes:
                psi = self.A_psipsi.petscmat.createVecRight()
                psi.set(0.)
                vectors.append(PETSc.Vec().createNest([u, psi], comm=pc.comm))
            # Embed any displacement constant as an explicit vector: a
            # retained implicit constant would incorrectly include potential.
            basis = PETSc.NullSpace().create(vectors=vectors, comm=pc.comm)
            self._retained_nullspaces[key] = (vectors, basis)
        self.projected_operator = None
        if not self._retained_nullspaces:
            return
        self.projected_operator = PETSc.Mat().createPython(
            self.condensed_operator.getSizes(),
            _ProjectedRetainedOperator(self.condensed_operator), comm=pc.comm)
        self.projected_operator.setUp()
        for key, setter in (
                ("condensed_field_nullspace", self.projected_operator.setNullSpace),
                ("condensed_field_transpose_nullspace", self.projected_operator.setTransposeNullSpace)):
            if key in self._retained_nullspaces:
                setter(self._retained_nullspaces[key][1])
        self.condensed_ksp.setOperators(self.projected_operator, self.condensed_operator)

    def _assemble_blocks(self):
        """Reassemble the four blocks in place, keeping their `PETSc.Mat`s.

        The nest and the KSP hold references to these matrices, so the
        assembly must write into them rather than build new ones.
        """
        self._assemble_S_uu(tensor=self.S_uu)
        for name, form in self._sub_forms.items():
            fd.assemble(form, tensor=getattr(self, name), mat_type="aij",
                        form_compiler_parameters=self.cxt.fc_params)
        if len(self._constrained_rows):
            # `diag=0.0`: the block is rectangular, so there is no diagonal to
            # write, and the constrained equation lives in `S_uu`'s identity
            # row alone.
            self.A_upsi.petscmat.zeroRows(self._constrained_rows, diag=0.0)
        # The potential block is a symmetric positive-definite Laplacian with
        # the DtN boundary terms; telling PETSc so lets GAMG use its symmetric
        # path (Chebyshev/Jacobi smoothing, no extra transpose products).
        # Both an assembly into the block and an assembly of the enclosing
        # nest clear a `Mat`'s symmetry flags, so the claim is made here,
        # after every reassembly, and not once in `initialize`. It is also
        # marked eternal: the sparsity and the sign structure of the potential
        # Laplacian do not depend on the Jacobian's values, so the claim holds
        # for every rebuild, and PETSc then keeps it across the assemblies
        # that follow. Without this, the first rebuild (which is every Newton
        # iteration of a power law) would silently move GAMG onto its
        # nonsymmetric path.
        self.A_psipsi.petscmat.setOption(PETSc.Mat.Option.SPD, True)
        self.A_psipsi.petscmat.setOption(
            PETSc.Mat.Option.SYMMETRY_ETERNAL, True)

    def _bc_rows(self, bcs):
        """The global row indices the strong conditions own, as a PETSc array.

        Read off a marked `Function` rather than from the boundary condition's
        node lists, because a condition may act on one component of a vector
        space and the node list is then in nodes rather than in degrees of
        freedom. Marking and reading the vector gives the degree-of-freedom
        indices in the matrix's own numbering, with the local offset added.
        """
        if not bcs:
            return np.zeros(0, dtype=PETSc.IntType)
        marker = fd.Function(self.displacement_space)
        for bc in bcs:
            bc.set(marker, 1.0)
        with marker.dat.vec_ro as vec:
            low, _ = vec.getOwnershipRange()
            rows = low + np.flatnonzero(vec.array_r != 0.0)
        return rows.astype(PETSc.IntType)

    def _set_displacement_nullspaces(self):
        """Publish the kernels and the near-nullspace on `S_uu`.

        The condensed displacement operator is the matrix both the Krylov
        solve and GAMG see, so a basis that never reaches it is a basis that
        does nothing. The near-nullspace is what GAMG builds its coarse spaces
        to reproduce: the condensed operator carries the volumetric penalty of
        the internal-variable stress, whose slow modes sit in the
        divergence-free space once the effective bulk/shear ratio
        `bulk_shear_ratio * (1 + dt/tau)` is large, so the rigid modes alone
        leave the smoother nothing to coarsen those modes onto.

        Each basis is built once, on the first call, and the same PETSc
        nullspace is attached again on every later operator rebuild. A
        provider takes the displacement space alone, so its basis does not
        change when the Jacobian changes. A new basis on every rebuild costs
        one interpolation per mode, and inside the full solver the data of
        the replaced modes is never freed: about 13 MB per rank and time
        step at L2 on 4096 ranks, until a node exceeds its memory limit.
        The cached basis keeps the memory constant over the run.
        """
        appctx = self.cxt.appctx
        matrix = self.S_uu.petscmat
        # The `VectorSpaceBasis` is kept with its PETSc nullspace, so the
        # Functions that hold the mode data live as long as this
        # preconditioner does.
        cache = self._displacement_nullspaces
        for key, setter in (
            ("condensed_field_nullspace", matrix.setNullSpace),
            ("condensed_field_transpose_nullspace",
             matrix.setTransposeNullSpace),
            ("condensed_field_near_nullspace", matrix.setNearNullSpace),
        ):
            provider = appctx.get(key)
            if provider is None:
                continue
            if key not in cache:
                basis = provider(self.displacement_space)
                cache[key] = (basis, basis.nullspace())
            # Attach again on every call: the reassembly keeps the matrix
            # object, but attaching does not depend on PETSc keeping it.
            setter(cache[key][1])

    def update(self, pc):
        """Reassemble the four blocks when the rebuild rule says so.

        PETSc calls this on every linear solve, that is at every Newton
        iteration. `_RebuildRule` decides, the same rule the `Real`-block
        complement on block 1 follows (option `gia_rebuild`):

        - a changed integer `operator_version` (a new `dt`, a new coefficient
          of a Jacobian that does not depend on the state) rebuilds at once;
        - on a state-dependent Jacobian (`operator_version = None`: a power
          law or a moving coastline) the default `lagged` rebuilds every
          `gia_rebuild_every` nonlinear solves, at the first Newton iteration
          of the solve, and at once when `dt` changes; `per_solve` rebuilds
          once per solve; `always` at every update.

        The blocks are a preconditioner. The residual and the Jacobian action
        stay exact, so a stale set changes no converged state and costs only
        Krylov iterations. Skipping the reassembly also skips the two GAMG
        setups and, because the potential block does not move, the low-rank
        DtN columns of `LowRankPotentialPC`.

        Args:
          pc: PETSc preconditioner.
        """
        if not self._rule.due(pc):
            return
        self._assemble_blocks()
        self.assembly_count += 1
        # The nullspaces are attached to the matrix object and survive the
        # reassembly. Attaching the cached bases again costs nothing and
        # removes a dependence on PETSc's retention rules.
        self._set_displacement_nullspaces()
        # Bump the nest's object state and hand the operators over again, so
        # that PETSc rebuilds the GAMG hierarchies on the new entries instead
        # of preconditioning with the ones of the previous Jacobian.
        self.condensed_operator.assemble()
        self.condensed_ksp.setOperators(
            self.projected_operator if self.projected_operator is not None else self.condensed_operator,
            self.condensed_operator)

    @PETSc.Log.EventDecorator("CondensedBlockPCApply")
    def apply(self, pc, x, y):
        """One block-0 application: eliminate, solve, back-substitute.

        Args:
          pc: the PETSc preconditioner object.
          x: the block-0 residual, on the mixed `(u, M, psi)` layout.
          y: the output, on the same layout. Not zero on entry.
        """
        with self.residual.dat.vec_wo as residual:
            x.copy(residual)
        # The Slate half works on the `(u, M)` space; move the two fields it
        # reads across, field by field, because the two spaces have the same
        # per-field dof layout and a different mixed one.
        for pair_field, mixed_field in enumerate(
                (self.DISPLACEMENT, self.INTERNAL_VARIABLE)):
            self._pair_residual.subfunctions[pair_field].dat.data_wo[...] = (
                self.residual.subfunctions[mixed_field].dat.data_ro)
        # Undo the multiplicity the cell-wise Slate assembly will reintroduce
        # on the continuous displacement field; see `self.weight`.
        with self._pair_residual.subfunctions[0].dat.vec_rw as r_u, \
                self.weight.dat.vec_ro as weight:
            r_u.pointwiseMult(r_u, weight)

        # 1. The elimination, cell-local and exact.
        self._assemble_condensed_rhs(tensor=self.condensed_rhs)
        self.elimination_count += 1

        u_rhs, psi_rhs = self._rhs_blocks
        with self.condensed_rhs.dat.vec_ro as vec:
            vec.copy(u_rhs)
        with self.residual.subfunctions[self.POTENTIAL].dat.vec_ro as vec:
            vec.copy(psi_rhs)

        # 2. The `(u, psi)` Krylov solve on the assembled condensed system.
        self._solution_vec.set(0.0)
        self.condensed_ksp.solve(self._rhs, self._solution_vec)

        u_out, psi_out = self._solution_blocks
        with self.solution.subfunctions[self.DISPLACEMENT].dat.vec_wo as vec:
            u_out.copy(vec)
        with self.solution.subfunctions[self.POTENTIAL].dat.vec_wo as vec:
            psi_out.copy(vec)

        # 3. The back-substitution, once, on the displacement just computed.
        self._pair_solution.subfunctions[0].dat.data_wo[...] = (
            self.solution.subfunctions[self.DISPLACEMENT].dat.data_ro)
        self._assemble_internal_variables(
            tensor=self._pair_solution.subfunctions[1])
        self.solution.subfunctions[self.INTERNAL_VARIABLE].dat.data_wo[...] = (
            self._pair_solution.subfunctions[1].dat.data_ro)

        with self.solution.dat.vec_ro as solution:
            solution.copy(y)

    def applyTranspose(self, pc, x, y):
        """Refused; the transpose application is not implemented.

        pyadjoint solves `adjoint(J)` with the forward options, so an adjoint
        solve of this system reaches `apply` on the adjoint operator and never
        this method. A silent no-op here would write nothing into the output
        vector and leave PETSc preconditioning with whatever was in that
        memory, so the refusal is explicit.
        """
        raise NotImplementedError(
            "gadopt.CondensedBlockPC has no transpose application. An adjoint "
            "solve reaches the forward apply, because pyadjoint solves "
            "adjoint(J) with the forward solver options.")


class _ProjectedRetainedOperator:
    """Apply a retained MatNest with the outer solver's kernel convention.

    On curved facets a declared rigid rotation can be only an approximate
    kernel. Project the action's output just as AugmentedImplicitMatrixContext
    does, while leaving the assembled nest available to PCFieldSplit.
    """

    def __init__(self, assembled):
        self.assembled = assembled

    def mult(self, mat, x, y):
        from .dtn_coupled import _remove_declared_space
        self.assembled.mult(x, y)
        _remove_declared_space(mat.getTransposeNullSpace(), y)

    def multTranspose(self, mat, x, y):
        from .dtn_coupled import _remove_declared_space
        self.assembled.multTranspose(x, y)
        _remove_declared_space(mat.getNullSpace(), y)


#: A rigid translation counts as part of a declared nullspace of block 0 when
#: the part of it outside that space is below this fraction of its norm
#: (`ReducedGIABlockPC._undeclared_translations`). A translation inside the
#: declared space differs from its projection only by round-off (about 1e-15);
#: a translation outside it keeps a part of order one.
DECLARED_TRANSLATION_RTOL = 1e-6

#: The factor on machine epsilon that sets the round-off level of the scaled
#: coarse matrix of `_TranslationDeflation` (`_TranslationDeflation.check`).
COARSE_ROUNDOFF_FACTOR = 1.0


class _TranslationDeflation:
    r"""Galerkin deflation of the rigid translations of the retained `(u, psi)` system.

    The retained block of `ReducedGIABlockPC` is the exact displacement and
    potential block of the Jacobian. With a fluid core, a rigid translation
    of the mantle together with the potential it induces is a near-null
    direction of that block at every ocean area, and also without a sea
    level: the self-gravitating problem does not change under a translation
    of the whole body, and only the `Real` rows of `CentreOfMass` fix the
    translation in the full system. The block-0 solve inside the Schur
    factorisation does not see those rows, so without deflation it must
    resolve the near-singular directions with Krylov iterations alone.

    Measured on the 1000 km test sphere of the GIAMIP drivers
    (NOTES/design/block0/REPORT.md and REVIEW-FABLE.md): for
    `z_k = (e_k, psi_k)` the fraction of the translation stiffness that is
    left after the potential responds, `z_k^T A z_k / e_k^T S_uu e_k`, is
    6e-4 to 7e-4, with 5 percent and with 95 percent ocean. The weight of the
    ocean column of the sea-level load, `-c B_mu g rho_w (dsigma/dSL)
    (u.n)(w.n)` in the displacement row, is part of this exact block, because
    the sea level depends on `u` through `-u.n`. The ocean couplings in the
    potential rows and columns stiffen the translation, and this displacement
    term cancels that stiffening. Without the term (the Slate complement of
    `CondensedBlockPC`) the fraction is 0.003 to 0.014 at 5 percent ocean and
    0.15 at 95 percent ocean. In the exact block the inner FGMRES finds two
    or three Ritz values near `2e-4` (the others are above `3e-2`), and a
    block-0 solve whose right-hand side has a component along a translation
    stagnates for 10 to 25 iterations before it converges.

    The deflation removes these directions from the Krylov solve exactly.
    With the deflation space `Z = [z_0, ..., z_{m-1}]`,

        z_k = (e_k, psi_k),   psi_k = -(A_psipsi + B)^-1 A_psiu e_k,

    `E = Z^T A Z` (`m` by `m`), the left projector `P = I - A Z E^-1 Z^T` and
    `Q = Z E^-1 Z^T`, the solution of `A x = b` is

        x = Q b + (I - Q A) x~,   P A x~ = P b,

    which holds for any `Z` with an invertible `E` (`A x = A Q b + P A x~ =
    A Q b + P b = b`). The Krylov method only sees `P A`, which maps `Z` to
    zero, so the near-null eigenvalues are gone from its spectrum. The space
    is a choice of the preconditioner; the identity itself is exact, so the
    converged block-0 solution is the same with or without deflation to the
    inner tolerance. The residual of the returned `x` against `b` is the
    residual `P b - P A x~` of the Krylov solve.

    `m` is the dimension `d` minus the translations that lie in a declared
    nullspace of block 0 (`ReducedGIABlockPC._undeclared_translations`): a
    declared translation is removed by the projection already, and its `E`
    entry would hold only the residual of the potential solve.

    `A` is the operator of the inner Krylov solve: the projected operator of
    `CondensedBlockPC._initialise_projected_operator` when rigid rotations
    are declared, so `A Z` holds no component along the declared left kernel
    and the projection keeps the right-hand side free of it.

    `E` is checked at every refresh (`check`). A near-singular `E` is the
    purpose of the deflation and is accepted: the loss of accuracy is
    round-off times the inverse of `E`, which is the conditioning of `A`
    itself along the translations. An `E` that is singular to working
    precision raises an error that names the switch of the deflation.

    Cost. A build solves the `m` potential systems for `psi_k` with the
    potential split's own preconditioner (GMRES with `LowRankPotentialPC`) and
    applies `A` `m` times; `refresh` applies `A` `m` times. One block-0
    application adds one application of `A` (the correction `Q A x~`) and,
    per inner iteration, one reduction of `m` dot products and `m` vector
    updates. Memory: `2 m + 3` vectors of the retained system.

    Args:
      pc: the `ReducedGIABlockPC` whose retained solve is deflated.
      operator: the operator of its inner Krylov solve (`A` above).
      translations: the displacement Functions `e_k` to deflate, each a
        constant unit vector field.
      option: the full name of the option that switches the deflation, for
        the error message of `check`.
    """

    def __init__(self, pc, operator, translations, option):
        self.pc = pc
        self.operator = operator
        self.option = option
        comm = operator.getComm()
        # The rigid translations as Firedrake Functions, so that the
        # component layout of the displacement vector is Firedrake's and not
        # an assumption about interlacing.
        self._translations = list(translations)
        self.Z = []
        for translation in self._translations:
            u = pc.S_uu.petscmat.createVecRight()
            with translation.dat.vec_ro as vec:
                vec.copy(u)
            psi = pc.A_psipsi.petscmat.createVecRight()
            self.Z.append(PETSc.Vec().createNest([u, psi], comm=comm))
        self.AZ = [z.duplicate() for z in self.Z]
        self._psi_rhs = pc.A_psipsi.petscmat.createVecLeft()
        # The potential solve that gives `psi_k`. It shares the PC of the
        # potential split of the inner fieldsplit (`LowRankPotentialPC`), so
        # it needs no preconditioner of its own; `setPC` without
        # `setOperators` keeps that PC's operators, which are the potential
        # block of the nest with the low-rank update. The options sit under
        # the retained solve's prefix plus `deflation_psi_` and default to a
        # GMRES to 1e-8: `psi_k` only shapes the deflation space, so its
        # accuracy changes the iteration count and not the solution.
        self.psi_ksp = PETSc.KSP().create(comm=comm)
        self.psi_ksp.setOptionsPrefix(pc.condensed_ksp.getOptionsPrefix() + "deflation_psi_")
        self.psi_ksp.setType("gmres")
        self.psi_ksp.setTolerances(rtol=1e-8, max_it=200)
        self.psi_ksp.setGMRESRestart(200)
        # Read the options before the shared PC is attached: `setFromOptions`
        # also runs `PCSetFromOptions` on the KSP's PC, and the potential
        # split's PC must keep the options of its own prefix.
        self.psi_ksp.setFromOptions()
        self._potential_pc = None
        #: The global size of the retained system, which sets the round-off
        #: level of the scaled `E` in `check`.
        self._size = operator.getSize()[0]
        #: The smallest singular value of the scaled `E` at the last refresh
        #: (`check`); 1 is a translation as stiff as the operator scale, 0 a
        #: singular `E`.
        self.scaled_smallest_singular_value = None
        self.build_count = 0
        self.build()

    def build(self):
        """Solve for the potential parts `psi_k` and refresh `A Z` and `E`.

        Called after every reassembly of the retained blocks: the potential
        response of a translation depends on the Jacobian.
        """
        pc = self.pc
        # The fieldsplit must be set up on the present nest before its
        # potential split's PC can serve the solve below. The inner solve
        # would run this setup at its next solve anyway. Only the PC is set
        # up, not the KSP: `KSPSetUp` would make the Krylov work vectors now,
        # from the operator alone, as plain vectors where the solve needs
        # nest vectors like its right-hand side.
        fieldsplit = pc.condensed_ksp.getPC()
        fieldsplit.setUp()
        potential_pc = fieldsplit.getFieldSplitSubKSP()[1].getPC()
        if potential_pc is not self._potential_pc:
            self.psi_ksp.setPC(potential_pc)
            self._potential_pc = potential_pc
        for translation, z in zip(self._translations, self.Z):
            u, psi = z.getNestSubVecs()
            with translation.dat.vec_ro as vec:
                vec.copy(u)
            pc.A_psiu.petscmat.mult(u, self._psi_rhs)
            self._psi_rhs.scale(-1.0)
            psi.set(0.0)
            self.psi_ksp.solve(self._psi_rhs, psi)
            reason = self.psi_ksp.getConvergedReason()
            if reason <= 0:
                # A potential solve that stops early gives a poorer `psi_k`.
                # The deflation stays exact for any `Z`, so this costs inner
                # iterations only; the line says where they went.
                log(f"gadopt.ReducedGIABlockPC: the potential solve of the "
                    f"translation deflation stopped with reason {reason} after "
                    f"{self.psi_ksp.getIterationNumber()} iterations "
                    f"(options {self.psi_ksp.getOptionsPrefix()}ksp_*); the "
                    "deflation stays exact and removes the translation less "
                    "completely.")
            z.assemble()
        # The scale of `A` along each `z_k`, from the infinity norms of the
        # two assembled diagonal blocks: `|z^T A z| <= |A| |z|^2`, so `E_kk`
        # divided by this scale is the stiffness of `z_k` as a fraction of
        # the stiffest direction the operator can have. The norms change
        # only at a reassembly, which is when `build` runs.
        norm_type = PETSc.NormType.INFINITY
        scale_uu = pc.S_uu.petscmat.norm(norm_type)
        scale_psi = pc.A_psipsi.petscmat.norm(norm_type)
        self._scale = np.array([
            scale_uu * u.norm() ** 2 + scale_psi * psi.norm() ** 2
            for u, psi in (z.getNestSubVecs() for z in self.Z)])
        self.build_count += 1
        self.refresh()

    def refresh(self):
        """Recompute `A Z` and the coarse matrix `E = Z^T A Z` for the present `A`.

        The deflation is exact only while `A Z` and `E` belong to the operator
        of the Krylov solve. The assembled blocks change at a reassembly, and
        the low-rank DtN prefactor of the potential block is read at every
        application, so `ReducedGIABlockPC.update` calls this at every update
        (`m` applications of `A`).
        """
        for z, az in zip(self.Z, self.AZ):
            self.operator.mult(z, az)
        dim = len(self.Z)
        E = np.empty((dim, dim))
        for i, z in enumerate(self.Z):
            E[i, :] = z.mDot(self.AZ)
        self.E = E
        self.check()
        # `m` is at most 3, so the explicit inverse is the cheapest form to
        # apply.
        self._E_inverse = np.linalg.inv(E)

    def check(self):
        """Refuse an `E` that is singular to working precision.

        `E` is scaled to `E_ij / sqrt(s_i s_j)` with the operator scale `s_k`
        of `build`, so that its singular values are the stiffness of the
        deflation directions as fractions of the operator scale. The floor is
        `COARSE_ROUNDOFF_FACTOR * eps`, independent of the vector length `n`.
        A floor that grows like `eps sqrt(n)` (the worst-case round-off of a
        sum of `n` products) would refuse healthy deflations on fine meshes:
        the scaled stiffness of a translation falls with the cell size like
        `h^2`, while `sqrt(n)` grows, and the measured round-off of `E` on a
        1000 km test sphere was about 7e6 times below the `eps sqrt(n)`
        level. A smallest scaled singular value at or below the floor holds
        no information: one translation, or a combination of them, is then an
        exact kernel of `A` to working precision, and the inverse of `E` would
        amplify round-off. Above it `E` is used as it is, however small: the
        near-null case is the
        purpose of the deflation (an `E` of 4e-10 on the stand-in system of
        the unit tests gives a true residual of 9e-7).

        All inputs are global reductions, so every rank takes the same
        decision.

        Raises:
          RuntimeError: if the scaled `E` is singular to working precision or
            not finite.
        """
        E = self.E
        # A fixed floor relative to the operator scale (see the docstring for
        # why it does not grow with the vector length).
        floor = COARSE_ROUNDOFF_FACTOR * np.finfo(float).eps
        smallest = 0.0
        if np.all(np.isfinite(E)) and np.all(self._scale > 0.0):
            root = np.sqrt(self._scale)
            scaled = E / np.outer(root, root)
            smallest = float(np.linalg.svd(scaled, compute_uv=False).min())
        self.scaled_smallest_singular_value = smallest
        if not smallest > floor:
            raise RuntimeError(
                "gadopt.ReducedGIABlockPC: the coarse matrix E = Z^T A Z of the "
                "translation deflation is singular to working precision "
                f"(smallest scaled singular value {smallest:.3e}, round-off "
                f"level {floor:.3e}; E = {E.tolist()}). A rigid translation is "
                "then an exact kernel of the retained (u, psi) block, and the "
                "deflation cannot invert it. The likely cause is a translation "
                "in the nullspace that the solver was given, along a direction "
                "that is not a coordinate axis, so that it is not recognised "
                "as declared (a declared translation is also refused by the "
                "nullspace check, check_nullspace=True). Switch the deflation "
                f"off with the option -{self.option} 0, or in solver_parameters "
                "with the key dtn_fieldsplit_0_condensed_deflate_translations "
                "(the name under the shipped iterative preset) set to False.")

    def _coefficients(self, vec):
        """`E^-1 Z^T vec`, with one reduction for the `m` dot products."""
        return self._E_inverse @ np.asarray(vec.mDot(self.Z))

    def project(self, vec):
        """`vec <- P vec = vec - A Z E^-1 Z^T vec`, in place."""
        vec.maxpy(-self._coefficients(vec), self.AZ)

    def coarse(self, vec, out):
        """`out <- Q vec = Z E^-1 Z^T vec`."""
        out.set(0.0)
        out.maxpy(self._coefficients(vec), self.Z)


class _DeflatedRetainedOperator:
    """The operator `P A` of the deflated retained solve (`_TranslationDeflation`).

    Args:
      operator: `A`, the operator of the retained solve without deflation.
      deflation: the `_TranslationDeflation` that holds `P`.
    """

    def __init__(self, operator, deflation):
        self.operator = operator
        self.deflation = deflation

    def mult(self, mat, x, y):
        """`y = P A x`."""
        self.operator.mult(x, y)
        self.deflation.project(y)


class ReducedGIABlockPC(CondensedBlockPC):
    r"""Precondition the retained (u, psi) block after material elimination.

    Assemble the four consistent tangent blocks directly, without Slate or
    constitutive derivative-matrix products. Reuse the coupled preconditioner's
    retained-field solve, low-rank potential correction and rebuild rules.
    Adjoint solves supply the transposed UFL form and use this forward apply.

    The displacement block holds the whole consistent tangent, the weight of
    the ocean column of the sea-level load included, so this is the exact
    block 0. With a fluid core a rigid translation of the mantle with its
    induced potential is a near-null direction of block 0, because only the
    `Real` rows of `CentreOfMass` hold it and block 0 does not see them
    (`_TranslationDeflation`). The inner solve therefore deflates the
    translations by default. Without the deflation, a block-0 solve whose
    right-hand side holds a translation stagnates. `CondensedBlockPC` leaves
    the ocean-column term out (`single_domain_slate_form`), which stiffens
    the translation in proportion to the ocean area; with that term left out
    of this block instead, the inner solve converges but the block-0
    preconditioner no longer matches the Jacobian along the translation, and
    the outer solve takes 4 iterations per step against 2 on the 1000 km
    test sphere with 95 percent ocean (NOTES/design/block0/REPORT.md).

    The inner tolerance keeps its meaning with the deflation. The Krylov
    solve works on `P b`, and `|P b|` can exceed `|b|` (`P` is an oblique
    projector; 3.6 times was measured), so its `rtol` is scaled by
    `|b| / |P b|` at every application. The solve then stops when the
    residual of the returned `x` against `b`, which is the Krylov residual
    `P b - P A x~`, is below `rtol |b|`, as without the deflation. The
    scaling is exact for the unpreconditioned residual norm of the shipped
    FGMRES. When `P b` already meets the tolerance, the Krylov solve is
    skipped and `x = Q b`.

    Options under this preconditioner's prefix plus `condensed_`:
    `deflate_translations` (default true) switches the deflation, and
    `deflation_psi_ksp_*` configure the potential solves of its build.
    Under the shipped iterative preset the keys are
    `dtn_fieldsplit_0_condensed_deflate_translations` and
    `dtn_fieldsplit_0_condensed_deflation_psi_ksp_*`. The adjoint and the
    tangent solves of the Quadrature step build their own instance of this
    class from the same `solver_parameters` dictionary as the forward solve,
    under the options prefixes `<name>_quadrature_adj_` and
    `<name>_quadrature_tlm_` (`gadopt.constitutive_integrators`). A key in
    `solver_parameters` or `solver_parameters_extra` therefore reaches the
    forward, adjoint and tangent solves. A command-line option reaches only
    the solve whose prefix it names, as every other option of these solves
    does: to switch the deflation off on the command line for all three, give
    it under each of the three prefixes.
    """

    DISPLACEMENT, POTENTIAL = 0, 1

    def initialize(self, pc):
        from firedrake.formmanipulation import ExtractSubBlock
        from firedrake.matrix_free.operators import ImplicitMatrixContext

        _, P = pc.getOperators()
        self.cxt = P.getPythonContext()
        if not isinstance(self.cxt, ImplicitMatrixContext):
            raise ValueError("ReducedGIABlockPC requires a matrix-free operator")
        self.bilinear_form = self.cxt.a
        W = self.bilinear_form.arguments()[0].function_space()
        if len(W) != 2 or W[0].ufl_element().value_shape() != (W.mesh()[0].geometric_dimension,):
            raise ValueError("ReducedGIABlockPC requires the two-field (displacement, potential) layout")
        self.displacement_space = fd.FunctionSpace(W.mesh()[0], W[0].ufl_element())
        self.potential_space = fd.FunctionSpace(W.mesh()[1], W[1].ufl_element())
        self.residual = fd.Cofunction(W.dual())
        self.solution = fd.Function(W)
        self._bcs = []
        for bc in self.cxt.row_bcs:
            space = bc.function_space()
            component = space.component
            field = space.parent.index if component is not None else space.index
            if field != self.DISPLACEMENT:
                raise NotImplementedError("ReducedGIABlockPC currently supports strong conditions on displacement only")
            target = self.displacement_space if component is None else self.displacement_space.sub(component)
            self._bcs.append(fd.DirichletBC(target, 0, bc.sub_domain))
        self._constrained_rows = self._bc_rows(self._bcs)
        splitter = ExtractSubBlock()
        fcp = self.cxt.fc_params
        u_form = splitter.split(self.bilinear_form, (0, 0))
        assembler = get_assembler(u_form, bcs=self._bcs, mat_type="aij", form_compiler_parameters=fcp)
        self.S_uu = assembler.allocate()
        self._assemble_S_uu = assembler.assemble
        self._sub_forms = {name: splitter.split(self.bilinear_form, indices)
                           for name, indices in (("A_upsi", (0, 1)), ("A_psiu", (1, 0)),
                                                 ("A_psipsi", (1, 1)))}
        for name, form in self._sub_forms.items():
            setattr(self, name, fd.assemble(form, mat_type="aij", form_compiler_parameters=fcp))
        self._assemble_blocks()
        self._displacement_nullspaces = {}
        self._set_displacement_nullspaces()
        prefix = (pc.getOptionsPrefix() or "") + "condensed_"
        self._initialise_kept_solve(pc, prefix)
        self._initialise_deflation(pc, prefix)

    def _retained_operator(self):
        """The operator of the retained solve before deflation."""
        return (self.projected_operator if self.projected_operator is not None
                else self.condensed_operator)

    def _undeclared_translations(self):
        """The rigid translations that no declared nullspace of block 0 holds.

        A translation inside the declared nullspace or transpose nullspace of
        the displacement (`condensed_field_nullspace`,
        `condensed_field_transpose_nullspace`) is removed by the projection of
        the retained solve already. Its deflation entry `z^T A z` would then
        hold only the residual of the potential solve of `build`, and the
        inverse of that noise would enter every application. Such a
        translation is left out, with a log line.

        The test removes the declared space from the translation and compares
        the part that is left with `DECLARED_TRANSLATION_RTOL`. The PETSc
        nullspace objects hold orthonormal vectors (the GIA solver
        orthonormalises every basis it declares), so the removal is the
        orthogonal projection.

        Returns:
          A list of displacement Functions, one constant unit field per
          translation that is not declared, in the order of the components.
        """
        V = self.displacement_space
        dim = V.value_size
        spaces = [self._displacement_nullspaces[key][1]
                  for key in ("condensed_field_nullspace",
                              "condensed_field_transpose_nullspace")
                  if key in self._displacement_nullspaces]
        kept, declared = [], []
        for k in range(dim):
            direction = [0.0] * dim
            direction[k] = 1.0
            translation = fd.Function(V).assign(fd.Constant(direction))
            inside = False
            with translation.dat.vec_ro as vec:
                norm = vec.norm()
                for space in spaces:
                    rest = vec.copy()
                    space.remove(rest)
                    inside = inside or rest.norm() <= DECLARED_TRANSLATION_RTOL * norm
                    rest.destroy()
            if inside:
                declared.append(k)
            else:
                kept.append(translation)
        if declared:
            log(f"gadopt.ReducedGIABlockPC: the translation(s) along axis "
                f"{', '.join(str(k) for k in declared)} lie in a declared "
                "nullspace of block 0; the translation deflation leaves them out"
                + ("." if kept else " and is skipped."))
        return kept

    def _initialise_deflation(self, pc, prefix):
        """Build the translation deflation and hand its operator to the inner KSP.

        The deflated operator carries the declared kernels of the retained
        operator, because the Krylov solve reads them off its operator: the
        transpose nullspace is removed from the right-hand side and the
        nullspace from the preconditioned vectors.
        """
        self.deflation = None
        option = prefix + "deflate_translations"
        if not PETSc.Options().getBool(option, True):
            return
        translations = self._undeclared_translations()
        if not translations:
            return
        operator = self._retained_operator()
        self.deflation = _TranslationDeflation(self, operator, translations, option)
        deflated = PETSc.Mat().createPython(
            operator.getSizes(), _DeflatedRetainedOperator(operator, self.deflation),
            comm=pc.comm)
        deflated.setUp()
        if self.projected_operator is not None:
            for getter, setter in ((operator.getNullSpace, deflated.setNullSpace),
                                   (operator.getTransposeNullSpace,
                                    deflated.setTransposeNullSpace)):
                space = getter()
                if space is not None and space.handle:
                    setter(space)
        self.deflated_operator = deflated
        self.condensed_ksp.setOperators(deflated, self.condensed_operator)
        self._deflation_assembly = self.assembly_count
        #: The relative tolerance of the inner solve as the options give it,
        #: against `|b|`; `apply` scales it to the deflated right-hand side.
        self._inner_rtol = self.condensed_ksp.getTolerances()[0]
        work = self._rhs.duplicate()
        self._deflation_work = (work, work.duplicate(), work.duplicate())

    def update(self, pc):
        """Rebuild as `CondensedBlockPC.update` does, then refresh the deflation.

        After a reassembly the potential parts of the deflation space are
        solved again (`_TranslationDeflation.build`); otherwise only `A Z` and
        `E` are recomputed, which keeps the deflation exact for the operator
        the inner solve sees.
        """
        super().update(pc)
        if self.deflation is None:
            return
        if self.assembly_count != self._deflation_assembly:
            self.deflation.build()
            self._deflation_assembly = self.assembly_count
        else:
            self.deflation.refresh()
        # `CondensedBlockPC.update` hands the undeflated operator to the KSP
        # after a reassembly; the deflated one must stay.
        self.condensed_ksp.setOperators(self.deflated_operator, self.condensed_operator)

    def apply(self, pc, x, y):
        """One block-0 application: the retained solve, deflated by default.

        Without deflation this is one inner Krylov solve on the retained nest.
        With it, the solve is split as in `_TranslationDeflation`:
        `x = Q b + (I - Q A) x~` with `P A x~ = P b`, and the inner `rtol` is
        scaled so that it stays relative to `|b|` (class docstring).

        Args:
          pc: the PETSc preconditioner object.
          x: the block-0 residual on the `(u, psi)` layout.
          y: the output, on the same layout.
        """
        with self.residual.dat.vec_wo as residual:
            x.copy(residual)
        for source, target in zip(self.residual.subfunctions, self._rhs_blocks):
            with source.dat.vec_ro as vector:
                vector.copy(target)
        self._solution_vec.set(0.)
        if self.deflation is None:
            self.condensed_ksp.solve(self._rhs, self._solution_vec)
        else:
            from .dtn_coupled import _remove_declared_space
            operator = self._retained_operator()
            coarse, projected, work = self._deflation_work
            # The Krylov solve would remove the declared left kernel from its
            # right-hand side; it is removed here first, so that the coarse
            # part and the projected right-hand side are built from the same
            # vector the solve works on.
            _remove_declared_space(operator.getTransposeNullSpace(), self._rhs)
            self.deflation.coarse(self._rhs, coarse)
            self._rhs.copy(projected)
            self.deflation.project(projected)
            # The residual of the returned x against b is P b - P A x~, so a
            # stop at `rtol |b|` needs `rtol |b| / |P b|` against the initial
            # residual `|P b|` of the zero start. When `|P b|` is already
            # below `rtol |b|`, the zero start meets the tolerance and the
            # solve is skipped (PETSc refuses an `rtol` of 1 or more).
            stop = self._inner_rtol * self._rhs.norm()
            projected_norm = projected.norm()
            if projected_norm > stop:
                self.condensed_ksp.setTolerances(rtol=stop / projected_norm)
                self.condensed_ksp.solve(projected, self._solution_vec)
                # x = x~ - Q A x~ + Q b.
                operator.mult(self._solution_vec, work)
                self.deflation.coarse(work, projected)
                self._solution_vec.axpy(-1.0, projected)
            self._solution_vec.axpy(1.0, coarse)
        for source, target in zip(self._solution_blocks, self.solution.subfunctions):
            with target.dat.vec_wo as vector:
                source.copy(vector)
        with self.solution.dat.vec_ro as solution:
            solution.copy(y)
