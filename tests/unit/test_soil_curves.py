"""Unit tests for the soil curve models of the Richards equation.

Values are checked against literals computed independently from the published
closed forms, on both sides of the water table. The saturated side (h > 0) is
checked to be the exact clamp, with zero derivative. The regularisation at
h = 0 is checked to keep the assembled derivatives finite, and pyadjoint Taylor
tests check the gradients with respect to the head and to a soil parameter.
"""

import contextlib
import io

import firedrake as fd
import numpy as np
import pytest
from gadopt.soil_curves import (
    SoilCurve,
    HaverkampCurve,
    VanGenuchtenCurve,
    ModifiedVanGenuchtenCurve,
    ExponentialCurve,
)

PROPERTIES = ("moisture_content", "hydraulic_conductivity", "specific_moisture_capacity")
FAMILIES = (VanGenuchtenCurve, HaverkampCurve, ExponentialCurve, ModifiedVanGenuchtenCurve)

# Non-integer exponents, alpha != A and beta != gamma, so that a wrong exponent
# or a swapped parameter changes the values.
PARAMS = {
    VanGenuchtenCurve: dict(theta_r=0.08, theta_s=0.43, Ks=2.5, alpha=0.4, n=1.6),
    HaverkampCurve: dict(theta_r=0.075, theta_s=0.287, Ks=3.0, alpha=2.0, beta=1.5, A=3.0, gamma=1.8),
    ExponentialCurve: dict(theta_r=0.15, theta_s=0.45, Ks=2.0, alpha=0.5),
    ModifiedVanGenuchtenCurve: dict(theta_r=0.08, theta_s=0.43, Ks=2.5, alpha=0.4, n=1.15, h_e=-0.2),
}

# Rows of (h, theta, K, C, S_e) with the default reg_eps. The values are the
# published closed forms (van Genuchten 1980 with Mualem's K written in S_e;
# Haverkamp et al. 1977; Gardner 1958; Ippisch et al. 2006 written in S_e and
# S_c) evaluated with mpmath at 40 digits, and C is mpmath.diff of theta from
# below. At h = -1e-7 and 0 the magnitude is the regularised
# sqrt(x^2 + (reg_eps s)^2) of the SoilCurve docstring. The switch is h <= 0,
# so h = 0 is on the unsaturated branch: the exponential C(0) is
# alpha (theta_s - theta_r), not 0.
VALUE_ROWS = {
    VanGenuchtenCurve: [
        (-1.5, 0.38514044008034, 0.2996979328996861, 0.037389789824626436, 0.8718298288009714),
        (-10.0, 0.22655793216527056, 0.0023354258563583756, 0.007930489425358277, 0.41873694904363024),
        (-1e-7, 0.4299999999669893, 2.4987436120417934, 8.437240216374019e-07, 0.9999999999056837),
        (0.0, 0.4299999999670315, 2.498744214406014, 0.0, 0.9999999999058042),
    ],
    HaverkampCurve: [
        (-0.7, 0.2389812152376709, 2.552300137342163, 0.07959075484692439, 0.7734962982909005),
        (-3.0, 0.13392037509684376, 0.8802236580691304, 0.021272426695697136, 0.2779262976266215),
        (-1e-7, 0.28699999978736934, 2.999999999952327, 1.2607348834978222e-05, 0.9999999989970251),
        (0.0, 0.286999999788, 2.999999999952453, 0.0, 0.999999999),
    ],
    ExponentialCurve: [
        (-0.6, 0.3722454662045154, 1.4816364413634358, 0.11112273310225768, 0.7408182206817179),
        (-3.0, 0.21693904804452896, 0.44626032029685964, 0.033469524022264475, 0.22313016014842982),
        (-1e-7, 0.4499999850000004, 1.9999999000000026, 0.14999999250000018, 0.9999999500000013),
        (0.0, 0.45, 2.0, 0.15, 1.0),
    ],
    ModifiedVanGenuchtenCurve: [
        (-1.5, 0.41270040241346795, 0.37553384086010394, 0.011884733046752765, 0.9505725783241942),
        (-10.0, 0.35945204764124933, 0.012375179152563308, 0.003484256742470692, 0.7984344218321409),
        (-1e-7, 0.43, 2.5, 0.0, 1.0),
        (0.0, 0.43, 2.5, 0.0, 1.0),
    ],
}
SATURATED_HEADS = (1e-7, 0.5, 5e3)


def _curve(cls, **overrides):
    return cls(**{**PARAMS[cls], **overrides})


def _head_field(heads):
    """Return a DG0 head field on an interval mesh with one cell per head."""
    h = fd.Function(fd.FunctionSpace(fd.UnitIntervalMesh(len(heads)), "DG", 0))
    h.dat.data[:] = heads
    return h


def _evaluate(model, name, h, derivative=False):
    """Return a property per cell, or the diagonal of its assembled derivative d/dh.

    The derivative is the UFL differentiation that builds the Newton Jacobian
    and the adjoint. The DG0 mass of each cell is 1/N, so the diagonal is
    multiplied by N to give the pointwise derivative.
    """
    expr = getattr(model, name)(h)
    V = h.function_space()
    if not derivative:
        return fd.Function(V).interpolate(expr).dat.data_ro.copy()
    J = fd.assemble(fd.derivative(expr * fd.TestFunction(V) * fd.dx, h))
    return J.M.values.diagonal() * V.dim()


@pytest.mark.parametrize("cls,overrides,match", [
    (VanGenuchtenCurve, {"n": 1.0}, "n must be > 1"),
    (VanGenuchtenCurve, {"alpha": -0.4}, "alpha must be > 0"),
    (HaverkampCurve, {"alpha": -1.0}, "alpha must be > 0"),
    (HaverkampCurve, {"beta": -1.0}, "beta must be > 0"),
    (HaverkampCurve, {"A": 0.0}, "A must be > 0"),
    (HaverkampCurve, {"gamma": 0.0}, "gamma must be > 0"),
    (ExponentialCurve, {"alpha": -0.5}, "alpha must be > 0"),
    (ExponentialCurve, {"Ks": -1.0}, "Ks must be > 0"),
    (ExponentialCurve, {"Ss": -1e-3}, "Ss must be >= 0"),
    (ExponentialCurve, {"theta_r": -0.1}, r"theta_r must be in \[0, 1\)"),
    (ExponentialCurve, {"theta_s": 1.2}, r"theta_s must be in \(0, 1\]"),
    (ExponentialCurve, {"theta_r": 0.45, "theta_s": 0.15}, "theta_s must be greater than theta_r"),
    (ExponentialCurve, {"reg_eps": -1e-6}, "reg_eps must be >= 0"),
    (ModifiedVanGenuchtenCurve, {"h_e": 0.0}, "h_e must be < 0"),
    (ModifiedVanGenuchtenCurve, {"h_e": 1.0}, "h_e must be < 0"),
])
def test_out_of_range_parameter_raises(cls, overrides, match):
    with pytest.raises(ValueError, match=match):
        _curve(cls, **overrides)


def test_valid_boundary_values_accepted():
    _curve(VanGenuchtenCurve, n=1.0001)
    _curve(ExponentialCurve, theta_r=0.0, theta_s=1.0, Ss=0.0, reg_eps=0.0)
    _curve(ModifiedVanGenuchtenCurve, h_e=-1e-12)


def test_positional_arguments_rejected():
    with pytest.raises(TypeError):
        ExponentialCurve(0.15, 0.45, 1e-5, 0.5)


def test_parameter_kinds():
    """Numbers become Constants, Constants and Functions are kept by reference, and only known values are checked."""
    model = _curve(VanGenuchtenCurve, n=np.float32(1.6), reg_eps=np.float32(1e-4))
    for value in (model.theta_r, model.theta_s, model.Ks, model.alpha, model.n, model.Ss):
        assert isinstance(value, fd.Constant)
    assert float(model.Ss) == 0.0
    assert type(model.reg_eps) is float and model.reg_eps == pytest.approx(1e-4)

    n_constant = fd.Constant(1.6)
    assert _curve(VanGenuchtenCurve, n=n_constant).n is n_constant
    with pytest.raises(ValueError, match="n must be > 1"):
        _curve(VanGenuchtenCurve, n=fd.Constant(0.5))

    mesh = fd.UnitIntervalMesh(2)
    R = fd.FunctionSpace(mesh, "R", 0)
    Ss = fd.Function(R).assign(0.02)
    assert _curve(VanGenuchtenCurve, Ss=Ss).Ss is Ss
    with pytest.raises(ValueError, match="n must be > 1"):
        _curve(VanGenuchtenCurve, n=fd.Function(R).assign(0.5))

    # Out of range, but a spatially varying field has no single value to check.
    n_field = fd.Function(fd.FunctionSpace(mesh, "CG", 1)).assign(0.5)
    assert _curve(VanGenuchtenCurve, n=n_field).n is n_field

    with pytest.raises(ValueError, match="n must be a scalar"):
        _curve(VanGenuchtenCurve, n=np.array([2.0, 0.5]))


@pytest.mark.parametrize("cls", FAMILIES)
def test_values(cls):
    rows = np.array(VALUE_ROWS[cls])
    model = _curve(cls)
    h = _head_field(rows[:, 0])
    for name, expected in zip(PROPERTIES + ("effective_saturation",), rows[:, 1:].T):
        np.testing.assert_allclose(_evaluate(model, name, h), expected, rtol=1e-11, err_msg=name)


@pytest.mark.parametrize("cls,reg_eps", [(cls, SoilCurve.DEFAULT_REG_EPS) for cls in FAMILIES]
                         + [(VanGenuchtenCurve, 0.0), (HaverkampCurve, 0.0)])
def test_saturated_side_is_exact(cls, reg_eps):
    """For h > 0 the values are exactly theta_s, Ks, 0 and 1, with zero derivatives."""
    expected = {
        "moisture_content": PARAMS[cls]["theta_s"],
        "hydraulic_conductivity": PARAMS[cls]["Ks"],
        "specific_moisture_capacity": 0.0,
    }
    model = _curve(cls, reg_eps=reg_eps)
    h = _head_field(SATURATED_HEADS)
    assert np.all(_evaluate(model, "effective_saturation", h) == 1.0)
    for name, value in expected.items():
        assert np.all(_evaluate(model, name, h) == value), name
        assert np.all(_evaluate(model, name, h, derivative=True) == 0.0), name


def test_regularisation_is_relative_to_the_head_scale():
    """At h = 0 the Haverkamp offsets are reg_eps times alpha^(1/beta) and A^(1/gamma).

    Then theta(0) = theta_r + (theta_s - theta_r)/(1 + eps^beta) and
    K(0) = Ks/(1 + eps^gamma), whatever the units of alpha and A. In the
    Haverkamp sand (h in cm) alpha and A are about 1e6, so an offset that
    ignored the scale would give values close to theta_s and Ks.
    """
    eps = 0.1
    p = dict(theta_r=0.075, theta_s=0.287, Ks=34.0, alpha=1.611e6, beta=3.96, A=1.175e6, gamma=4.74)
    model = HaverkampCurve(**p, reg_eps=eps)
    h = _head_field([0.0])
    theta0 = p["theta_r"] + (p["theta_s"] - p["theta_r"]) / (1.0 + eps ** p["beta"])
    np.testing.assert_allclose(_evaluate(model, "moisture_content", h), theta0, rtol=1e-12)
    np.testing.assert_allclose(_evaluate(model, "hydraulic_conductivity", h), p["Ks"] / (1.0 + eps ** p["gamma"]), rtol=1e-12)


@pytest.mark.parametrize("cls,n", [
    (VanGenuchtenCurve, 1.01), (VanGenuchtenCurve, 1.5),
    (HaverkampCurve, 1.01), (HaverkampCurve, 1.5),
    (ModifiedVanGenuchtenCurve, 1.01),
])
def test_finite_at_water_table(cls, n):
    """Values and assembled derivatives are finite at and around h = 0.

    With reg_eps = 0, van Genuchten and Haverkamp are singular at h = 0, which
    shows that the regularisation is what keeps them finite. The modified model
    needs no regularisation, so it is checked with reg_eps = 0.
    """
    exponents = {"beta": n, "gamma": n + 0.3} if cls is HaverkampCurve else {"n": n}
    heads = (-1e3, -1.0, -0.2, 0.0, 0.5, 1e3)
    h = _head_field(heads)
    reg_eps = 0.0 if cls is ModifiedVanGenuchtenCurve else SoilCurve.DEFAULT_REG_EPS
    model = _curve(cls, reg_eps=reg_eps, **exponents)
    for name in PROPERTIES:
        for derivative in (False, True):
            assert np.all(np.isfinite(_evaluate(model, name, h, derivative))), (name, derivative)

    if cls is not ModifiedVanGenuchtenCurve:
        exact = _curve(cls, reg_eps=0.0, **exponents)
        at_zero = [_evaluate(exact, name, h, derivative)[heads.index(0.0)]
                   for name in PROPERTIES for derivative in (False, True)]
        assert not np.all(np.isfinite(at_zero))


def test_modified_van_genuchten_is_continuous_at_air_entry():
    p = PARAMS[ModifiedVanGenuchtenCurve]
    model = _curve(ModifiedVanGenuchtenCurve)
    h = _head_field([p["h_e"] - 1e-9, p["h_e"]])
    np.testing.assert_allclose(_evaluate(model, "moisture_content", h), p["theta_s"], rtol=1e-8)
    np.testing.assert_allclose(_evaluate(model, "hydraulic_conductivity", h), p["Ks"], rtol=1e-8)
    C = _evaluate(model, "specific_moisture_capacity", h)
    assert C[0] > 0.0 and C[1] == 0.0


def test_modified_van_genuchten_approaches_van_genuchten():
    # K differs from the van Genuchten K by a factor 1 + O(|alpha h_e|^(n-1)),
    # about 7e-8 here.
    modified = _curve(ModifiedVanGenuchtenCurve, n=1.6, h_e=-1e-12)
    standard = _curve(VanGenuchtenCurve)
    h = _head_field([-0.5, -2.0, -10.0, -100.0])
    for name in PROPERTIES:
        np.testing.assert_allclose(_evaluate(modified, name, h), _evaluate(standard, name, h), rtol=1e-6, err_msg=name)


def test_spatially_varying_parameter():
    """A field alpha makes the Haverkamp regularisation scale a UFL expression."""
    h = _head_field([-1.0, -1.0, -1.0, 0.0])
    x, = fd.SpatialCoordinate(h.function_space().mesh())
    alpha = fd.Function(fd.FunctionSpace(h.function_space().mesh(), "CG", 1)).interpolate(1.5 + x)
    model = _curve(HaverkampCurve, alpha=alpha)
    assert np.ptp(_evaluate(model, "moisture_content", h)[:3]) > 0.0
    for name in PROPERTIES:
        assert np.all(np.isfinite(_evaluate(model, name, h, derivative=True))), name


def _functional(model, h):
    # A fixed quadrature degree: with automatic selection the functional and
    # its derivative are integrated at different degrees, and the Taylor
    # remainder stops converging at second order.
    return fd.assemble((model.moisture_content(h) + model.hydraulic_conductivity(h) / model.Ks
                        + model.specific_moisture_capacity(h)) * fd.dx(degree=8))


def _taylor_rate(build_functional, control, perturbation):
    """Tape a functional and return the smallest Taylor rate.

    The Taylor test only compares the tape with its own derivative. A
    dependency that the tape misses (for example a parameter converted to a
    float) is caught by comparing a replay at a perturbed control with an
    untaped evaluation there.
    """
    from firedrake.adjoint import (
        continue_annotation, pause_annotation, Control,
        ReducedFunctional, taylor_test, get_working_tape,
    )

    tape = get_working_tape()
    tape.clear_tape()
    continue_annotation()
    try:
        rf = ReducedFunctional(build_functional(), Control(control))
    finally:
        pause_annotation()
    try:
        nominal = control.copy(deepcopy=True)
        perturbed = control.copy(deepcopy=True).assign(control + 0.01 * perturbation)
        control.assign(perturbed)
        J_perturbed = build_functional()
        control.assign(nominal)
        np.testing.assert_allclose(rf(perturbed), J_perturbed, rtol=1e-12)
        with contextlib.redirect_stdout(io.StringIO()):
            return taylor_test(rf, control, perturbation)
    finally:
        tape.clear_tape()


def _crossing_head():
    """Head h = 0.4 - x that crosses h = 0 at x = 0.4 and h_e = -0.2 at x = 0.6.

    The nearest degree-8 quadrature points are 0.025 from both crossings,
    10 times the largest Taylor perturbation (0.01 max|dh| = 0.0025). A
    quadrature point that changes branch during the perturbation breaks
    second-order convergence even with a correct gradient.
    """
    V = fd.FunctionSpace(fd.UnitIntervalMesh(4), "CG", 1)
    x, = fd.SpatialCoordinate(V.mesh())
    return fd.Function(V).interpolate(0.4 - x), fd.Function(V).interpolate(0.1 * (fd.cos(7.0 * x) + 1.5))


@pytest.mark.parametrize("cls", FAMILIES)
def test_taylor_head_control(cls):
    h, dh = _crossing_head()
    model = _curve(cls)
    assert _taylor_rate(lambda: _functional(model, h), h, dh) > 1.9


@pytest.mark.parametrize("cls,parameter", [
    (VanGenuchtenCurve, "n"),
    (HaverkampCurve, "beta"),
    (ExponentialCurve, "alpha"),
    (ModifiedVanGenuchtenCurve, "h_e"),
])
def test_taylor_parameter_control(cls, parameter):
    h, _ = _crossing_head()
    R = fd.FunctionSpace(h.function_space().mesh(), "R", 0)
    nominal = PARAMS[cls][parameter]
    control = fd.Function(R).assign(nominal)
    rate = _taylor_rate(lambda: _functional(_curve(cls, **{parameter: control}), h), control,
                        fd.Function(R).assign(0.1 * nominal))
    assert rate > 1.9
