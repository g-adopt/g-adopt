"""The term ``beta/2 a(m - m0, m - m0)`` added to the taped misfit, off the tape.

``RegularisedFunctional`` is a pyadjoint ``AbstractReducedFunctional``, so ROL, TAO
and every class of ``optimisers.py`` use it as they use the taped reduced functional.
It adds the term to the value, its derivative ``beta a(m - m0, .)`` to the derivative
and ``beta a(v, .)`` to every Hessian product, and applies the Riesz map of the
control to the sum. beta and the form can change between stages of a continuation
without a new tape. The plan is NOTES/team/next-ideas/PLAN.md, part 2; the design is
NOTES/team/next-ideas/SEARCH-PYADJOINT.md section 3 with review findings 7 and 11.

Two rules of the design:

- The control value is read from the tape at every call (``tape_value``). ROL's
  ``Revert`` restores the tape without calling the functional, so a value kept in the
  wrapper would be stale; the tape holds the right point.
- The term acts on the control ``m`` itself, and the walls must be pinned. Then
  ``m - m0`` vanishes on the walls (``m0`` carries the wall values), the form without
  conditions equals the Dirichlet metric on such vectors, and the Hessian of the
  term on the free nodes is ``beta A_II``, the operator whose inverse preconditions
  the Krylov solve.

The garbage collection after a Hessian product sits on this object's
``hessian_cb_post``, so that the recorder stops its clock before it, as for the taped
functional of a run without the term.
"""

import gc

from firedrake import Constant, Function, TestFunction, action, assemble, dx, grad, inner
from pyadjoint.enlisting import Enlist
from pyadjoint.reduced_functional import AbstractReducedFunctional


def metric_form(c_d, c_s):
    """``(u, v) -> c_d (u, v) + c_s (grad u, grad v)``, the form of ``make_inner_product``."""
    c_d, c_s = Constant(c_d), Constant(c_s)

    def form(u, v):
        return c_d * inner(u, v) * dx + c_s * inner(grad(u), grad(v)) * dx
    return form


def _collect_after_hessian(*args):
    """Collect the reference cycles that one Hessian product leaves (problem.py)."""
    gc.collect()


class RegularisedFunctional(AbstractReducedFunctional):
    """``J(m) = J_taped(m) + beta/2 a(m - m0, m - m0)``.

    Args:
        taped: the pyadjoint ``ReducedFunctional`` of the misfit (one control, scale 1).
        form_source: a callable that returns the current form ``(u, v) -> UFL form``
            of the term, read at every call, so that a continuation that changes the
            metric of the control changes the term with it.
        m0: the prior mean, a Function in the control space with the wall values.
        beta: the weight.

    The six callback attributes have the pyadjoint signatures; the recorder of
    ``optimisers.py`` replaces them.
    """

    def __init__(self, taped, form_source, m0, beta=0.0):
        if len(taped.controls) != 1:
            raise ValueError("the regularised functional supports one control")
        self.taped = taped
        self.form_source = form_source
        self.m0 = m0
        self.beta = float(beta)
        self.space = m0.function_space()
        self._test = TestFunction(self.space)
        self.eval_cb_pre = lambda *args: None
        self.eval_cb_post = lambda *args: None
        self.derivative_cb_pre = lambda controls, *args: controls
        self.derivative_cb_post = lambda checkpoint, derivatives, values, *args: derivatives
        self.hessian_cb_pre = lambda *args: None
        self.hessian_cb_post = _collect_after_hessian

    # -- the interface of the taped functional -------------------------------------

    @property
    def controls(self):
        return self.taped.controls

    @property
    def tape(self):
        return self.taped.tape

    @property
    def scale(self):
        return self.taped.scale

    @property
    def functional(self):
        return self.taped.functional

    def set_beta(self, beta):
        """Change the weight; the next call uses it."""
        self.beta = float(beta)

    # -- the term ------------------------------------------------------------------

    def _difference(self, m):
        return Function(self.space).assign(m - self.m0)

    def prior_value(self, m):
        """``beta/2 a(m - m0, m - m0)``; exactly 0.0 when beta is zero."""
        if self.beta == 0.0:
            return 0.0
        d = self._difference(m)
        return 0.5 * self.beta * float(assemble(self.form_source()(d, d)))

    def prior_derivative(self, m):
        """``beta a(m - m0, .)``, a Cofunction; None when beta is zero."""
        if self.beta == 0.0:
            return None
        return assemble(self.beta * self.form_source()(self._difference(m), self._test))

    def prior_action(self, v):
        """``beta a(v, .)``, a Cofunction; None when beta is zero."""
        if self.beta == 0.0:
            return None
        return assemble(self.beta * self.form_source()(v, self._test))

    def _value_at_tape(self):
        """J at the current tape point: the taped functional's last value plus the term."""
        m = self.controls[0].tape_value()
        return float(self.taped.functional.block_variable.checkpoint) + self.prior_value(m)

    def _add(self, target, cofunction, factor=1.0):
        if cofunction is not None:
            target.dat.data[:] += factor * cofunction.dat.data_ro

    def _riesz(self, dual):
        control = self.controls[0]
        return control.control._ad_convert_riesz(dual, riesz_map=control.riesz_map)

    def _copy(self, value):
        from firedrake import Cofunction
        out = Cofunction(self.space.dual())
        out.assign(Enlist(value)[0])
        return out

    # -- AbstractReducedFunctional ----------------------------------------------------

    def __call__(self, values):
        values = Enlist(values)
        self.eval_cb_pre(self.controls.delist(values))
        value = float(self.taped(values))
        value += self.prior_value(self.controls[0].tape_value())
        self.eval_cb_post(value, self.controls.delist(values))
        return value

    def derivative(self, adj_input=1.0, apply_riesz=False):
        values = [c.tape_value() for c in self.controls]
        self.derivative_cb_pre(self.controls)
        out = self._copy(self.taped.derivative(adj_input=adj_input, apply_riesz=False))
        self._add(out, self.prior_derivative(values[0]), float(adj_input))
        if apply_riesz:
            out = self._riesz(out)
        derivatives = self.derivative_cb_post(self._value_at_tape(), [out], values)
        return self.controls.delist(derivatives)

    def hessian(self, m_dot, hessian_input=None, evaluate_tlm=True, apply_riesz=False):
        values = [c.tape_value() for c in self.controls]
        self.hessian_cb_pre(self.controls.delist(values))
        out = self._copy(self.taped.hessian(m_dot, hessian_input=hessian_input,
                                            evaluate_tlm=evaluate_tlm, apply_riesz=False))
        factor = 1.0 if hessian_input is None else float(hessian_input)
        self._add(out, self.prior_action(Enlist(m_dot)[0]), factor)
        if apply_riesz:
            out = self._riesz(out)
        self.hessian_cb_post(self._value_at_tape(), out, self.controls.delist(values))
        return out

    def tlm(self, m_dot):
        value = float(self.taped.tlm(m_dot))
        derivative = self.prior_derivative(self.controls[0].tape_value())
        if derivative is not None:
            value += float(assemble(action(derivative, Enlist(m_dot)[0])))
        return value
