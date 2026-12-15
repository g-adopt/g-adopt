"""Tests for the OutputStrategy subclasses and their building blocks.

No reconstruction data is needed: every test builds its interpolated channels
directly and checks the field that an output makes from them.
"""

import numpy as np
import pytest
from scipy.special import erf

from gadopt.gplates import (
    InterpolatedBaseDepth,
    MembershipCorrectedBaseDepth,
    FixedBaseDepth,
    HalfSpaceCoolingGeotherm,
    LinearGeotherm,
    LayerIndicator,
    MembershipField,
    BoundedLinearGeotherm,
    BoundedLayerIndicator,
    MembershipLateralWeight,
    MeshConfig,
    UniformLateralWeight,
    GlobalLayerIndicator,
    RadialQuinticTransition,
    SourceLateralWeight,
    MappedMembershipWeight,
    continental_linear,
    ocean_erf_normalized,
    radial_quintic_step,
)
# Not part of the public gadopt.gplates API, so imported from its module.
from gadopt.gplates.outputs import MEMBERSHIP_FLOOR, SECONDS_PER_MYR

MESH = MeshConfig()


def radius(depth_km):
    """Return the mesh radius at a depth below the surface, in km."""
    return MESH.r_outer - np.asarray(depth_km, dtype=float) / MESH.depth_scale


def masked(membership, thickness_km):
    """Return the channels of a bounded source for a membership and thickness."""
    m = np.asarray(membership, dtype=float)
    return {"membership": m, "masked_thickness": m * np.asarray(thickness_km, dtype=float)}


# ---------------------------------------------------------------------------
# Geotherm profiles
# ---------------------------------------------------------------------------

Z_LAB_M = 100e3
KAPPA_M2_PER_S = 1e-6


@pytest.mark.parametrize("age_myr", [0.0, 5.0, 200.0])
def test_ocean_erf_normalized_bounds(age_myr):
    depth = np.linspace(0.0, 2 * Z_LAB_M, 101)
    T = ocean_erf_normalized(depth, Z_LAB_M, age_myr, KAPPA_M2_PER_S)
    assert T[0] == 0.0
    np.testing.assert_allclose(T[depth >= Z_LAB_M], 1.0)
    assert np.all(np.diff(T) >= 0.0)


def test_ocean_erf_normalized_values():
    def T(depth_m, age_myr):
        return ocean_erf_normalized(depth_m, Z_LAB_M, age_myr, KAPPA_M2_PER_S)

    # At this age the cooling length 2 * sqrt(kappa * t) equals z_lab.
    age_myr = Z_LAB_M ** 2 / (4 * KAPPA_M2_PER_S) / SECONDS_PER_MYR
    np.testing.assert_allclose(T(Z_LAB_M / 2, age_myr), erf(0.5) / erf(1.0), rtol=1e-12)
    np.testing.assert_allclose(T(Z_LAB_M / 4, age_myr), erf(0.25) / erf(1.0), rtol=1e-12)
    # erf(50 km / a) / erf(100 km / a) with a = 2 * sqrt(1e-6 m^2/s * 80 Myr) and
    # 365-day years.
    np.testing.assert_allclose(T(50e3, 80.0), 0.6166712547762864, rtol=1e-9)
    # At 1e5 Myr the cooling length is about 35 z_lab, and erf is linear for
    # small arguments, so the profile is z / z_lab to about 2e-4.
    np.testing.assert_allclose(T(Z_LAB_M / 2, 1e5), 0.5, rtol=1e-3)
    # At 1 Myr the cooling length is about 11 km, so erf(z / a) is within 1e-9
    # of one at half the plate depth.
    np.testing.assert_allclose(T(Z_LAB_M / 2, 1.0), 1.0, atol=1e-8)


def test_continental_linear():
    depth = np.array([0.0, 100e3, 200e3, 400e3])
    np.testing.assert_allclose(continental_linear(depth, np.full(4, 200e3)), [0.0, 0.5, 1.0, 1.0])


@pytest.mark.parametrize(
    "profile",
    [
        continental_linear,
        lambda depth, z_lab: ocean_erf_normalized(depth, z_lab, 50.0, 1e-6),
    ],
    ids=["linear", "erf"],
)
def test_zero_base_depth_is_the_thin_layer_limit(profile):
    # No layer: surface temperature at the surface, mantle temperature below.
    # The second node is a surface node one rounding step inside r_outer,
    # converted to metres the way the outputs do it.
    surface_round_off = (MESH.r_outer - np.nextafter(MESH.r_outer, 0.0)) * MESH.depth_scale * 1e3
    depth = np.array([0.0, surface_round_off, 5e3, 50e3, 500e3])
    expected = [0.0, 0.0, 1.0, 1.0, 1.0]
    np.testing.assert_array_equal(profile(depth, np.zeros(5)), expected)
    np.testing.assert_allclose(profile(depth, np.full(5, 1.0)), expected, atol=1e-8)
    # A base depth far below the tolerance must not turn the round-off depth
    # into a full plate depth.
    np.testing.assert_array_equal(profile(depth[:2], np.full(2, 1e-9)), 0.0)


def test_zero_fallback_geotherm_is_zero_at_a_round_off_surface_node():
    r_target = np.array([np.nextafter(MESH.r_outer, 0.0), MESH.r_outer])
    result = LinearGeotherm(fallback_thickness_km=0.0).compute(
        {"thickness": np.full(2, 100.0)}, r_target, np.ones(2, bool), MESH
    )
    np.testing.assert_array_equal(result, 0.0)


# ---------------------------------------------------------------------------
# radial_quintic_step
# ---------------------------------------------------------------------------

class TestRadialQuinticStep:
    """Test the radial transition properties that the indicators use.

    The result is one at and above the base, zero at and below the bottom of
    the transition band, and monotone in between. The base radius can be
    scalar or node-dependent. The ``step`` fixture supplies the transition
    function, so a different one-sided kernel is tested by adding it to the
    fixture parameters.
    """

    @pytest.fixture(params=[radial_quintic_step], ids=["quintic"])
    def step(self, request):
        return request.param

    def test_exact_plateaus_and_monotone_band(self, step):
        base_r = 2.0
        width = 0.01
        assert step(base_r, base_r, width) == 1.0
        assert step(base_r + 0.05, base_r, width) == 1.0
        assert step(base_r - width, base_r, width) == 0.0
        assert step(base_r - 0.05, base_r, width) == 0.0
        rs = np.linspace(base_r - width, base_r, 50)
        assert np.all(np.diff(step(rs, base_r, width)) > 0)

    def test_scalar_and_array_base_broadcast(self, step):
        # Scalar base_r and a per-node array base_r both broadcast against an
        # array r_target. A constant array base must reproduce the scalar case.
        r = np.array([2.0, 2.05, 2.1])
        width = 0.02
        scalar = step(r, 2.05, width)
        array = step(r, np.full_like(r, 2.05), width)
        np.testing.assert_allclose(scalar, array, rtol=1e-12)
        # A genuinely per-node base shifts each band independently: each node
        # sitting exactly on its own base reads exactly 1.
        per_node_base = r.copy()
        np.testing.assert_array_equal(
            step(r, per_node_base, width), 1.0
        )


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

class TestGlobalIndicatorRadialColumns:
    """Check indicator columns against their base depths.

    Three columns read their own thickness and a fourth is out of range, so it
    takes the 100 km fallback. Each column is one down to its base, one half at
    half a band width below it, and zero below the band.
    """

    WIDTH = 10.0
    BASE = np.array([75.0, 200.0, 300.0, 100.0])
    INTERP = {"thickness": np.array([75.0, 200.0, 300.0, 999.0])}
    OUTSIDE_SOURCE_RANGE = np.array([False, False, False, True])

    @pytest.mark.parametrize(
        "depth_km, expected",
        [
            (np.zeros(4), 1.0),
            (BASE, 1.0),
            (BASE + WIDTH / 2, 0.5),
            (BASE + WIDTH, 0.0),
            (np.full(4, 400.0), 0.0),
        ],
        ids=["surface", "base", "half-band", "band-bottom", "deep"],
    )
    def test_column_values(self, depth_km, expected):
        # The preset matches the composition it stands for.
        preset = GlobalLayerIndicator(base_transition_width_km=self.WIDTH)
        composed = LayerIndicator(
            RadialQuinticTransition(self.WIDTH), InterpolatedBaseDepth(), UniformLateralWeight()
        )
        r_target = radius(depth_km)
        result = preset.compute(self.INTERP, r_target, self.OUTSIDE_SOURCE_RANGE, MESH)
        np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(
            composed.compute(self.INTERP, r_target, self.OUTSIDE_SOURCE_RANGE, MESH), result
        )

    def test_fixed_base_ignores_the_thickness(self):
        fixed = GlobalLayerIndicator(base_transition_width_km=self.WIDTH, fixed_base_depth_km=50.0)
        r_target = radius(np.full(4, 50.0 + self.WIDTH / 2))
        np.testing.assert_allclose(
            fixed.compute(self.INTERP, r_target, self.OUTSIDE_SOURCE_RANGE, MESH), 0.5
        )


def test_zero_thickness_surface_skin():
    # A layer thinner than the transition band is scaled by its thickness over
    # the band width, so a zero thickness gives no layer at any depth and the
    # surface value grows with the thickness up to the band width.
    out = GlobalLayerIndicator(base_transition_width_km=10.0)
    depth_km = np.array([0.0, 5.0, 50.0, 500.0])
    no_layer = out.compute({"thickness": np.zeros(4)}, radius(depth_km), np.zeros(4, bool), MESH)
    np.testing.assert_array_equal(no_layer, 0.0)

    thickness = np.array([2.5, 5.0, 10.0, 20.0])
    surface = out.compute({"thickness": thickness}, radius(np.zeros(4)), np.zeros(4, bool), MESH)
    np.testing.assert_allclose(surface, [0.25, 0.5, 1.0, 1.0])


@pytest.mark.parametrize(
    "indicator, interp",
    [
        (GlobalLayerIndicator, {"thickness": np.full(2, 300.0)}),
        (BoundedLayerIndicator, masked([1.0, 1.0], 300.0)),
    ],
    ids=["global", "bounded"],
)
def test_fixed_base_thinner_than_the_band_is_scaled(indicator, interp):
    # A 5 km fixed base under a 10 km band is half a band thick, so the layer
    # reads one half at the surface and at its base, whatever the data says.
    out = indicator(base_transition_width_km=10.0, fixed_base_depth_km=5.0)
    result = out.compute(interp, radius([0.0, 5.0]), np.zeros(2, bool), MESH)
    np.testing.assert_allclose(result, 0.5)


def test_global_indicator_fallback_thickness():
    # The default fallback is a 100 km layer. A zero fallback means no layer.
    r_target = radius([0.0, 5.0, 50.0, 500.0])
    interp = {"thickness": np.full(4, 200.0)}  # ignored outside the source range
    outside_source_range = np.ones(4, bool)
    default = GlobalLayerIndicator().compute(interp, r_target, outside_source_range, MESH)
    np.testing.assert_array_equal(default, [1.0, 1.0, 1.0, 0.0])
    no_layer = GlobalLayerIndicator(fallback_thickness_km=0.0).compute(
        interp, r_target, outside_source_range, MESH
    )
    np.testing.assert_array_equal(no_layer, 0.0)


def test_source_lateral_weight():
    # The channel is clipped to [0, 1], a node out of range takes full weight,
    # and the indicator is the radial step times the weight.
    weight = np.array([-0.2, 0.05, 0.5, 1.5, 0.3])
    outside_source_range = np.array([False, False, False, False, True])
    expected = [0.0, 0.05, 0.5, 1.0, 1.0]
    np.testing.assert_array_equal(
        SourceLateralWeight().weight({"lateral_weight": weight}, outside_source_range), expected
    )
    out = GlobalLayerIndicator(lateral_weight=SourceLateralWeight())
    interp = {"thickness": np.full(5, 100.0), "lateral_weight": weight}
    np.testing.assert_allclose(
        out.compute(interp, radius(np.full(5, 5.0)), outside_source_range, MESH), expected
    )


class TestBoundedIndicatorMembershipByDepth:
    """Check bounded indicator columns of distinct membership and thickness.

    Membership sets the lateral weight, and the thickness recovered from
    masked_thickness sets the base whatever the membership is. The
    out-of-range column and the columns at or below the membership floor are
    zero.
    """

    WIDTH = 20.0
    MEMBERSHIP = np.array([1.0, 0.6, 0.35, 0.9, 1.0, MEMBERSHIP_FLOOR / 2, 0.0])
    THICKNESS = np.array([150.0, 200.0, 275.0, 350.0, 200.0, 200.0, 200.0])
    OUTSIDE_SOURCE_RANGE = np.array([False, False, False, False, True, False, False])

    @pytest.mark.parametrize(
        "depth_km, factor",
        [
            (np.zeros(7), 1.0),
            (THICKNESS - 10.0, 1.0),
            (THICKNESS, 1.0),
            (THICKNESS + WIDTH / 2, 0.5),
            (THICKNESS + WIDTH, 0.0),
        ],
        ids=["surface", "above-base", "base", "half-band", "band-bottom"],
    )
    def test_column_values(self, depth_km, factor):
        m = self.MEMBERSHIP
        present = np.where(self.OUTSIDE_SOURCE_RANGE | (m <= MEMBERSHIP_FLOOR), 0.0, m)
        interp = masked(m, self.THICKNESS)
        preset = BoundedLayerIndicator(base_transition_width_km=self.WIDTH)
        composed = LayerIndicator(
            RadialQuinticTransition(self.WIDTH), MembershipCorrectedBaseDepth(), MembershipLateralWeight()
        )
        r_target = radius(depth_km)
        result = preset.compute(interp, r_target, self.OUTSIDE_SOURCE_RANGE, MESH)
        np.testing.assert_allclose(result, factor * present, rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(
            composed.compute(interp, r_target, self.OUTSIDE_SOURCE_RANGE, MESH), result
        )

    def test_fixed_base_ignores_the_recovered_thickness(self):
        fixed = BoundedLayerIndicator(base_transition_width_km=10.0, fixed_base_depth_km=50.0)
        interp = masked(self.MEMBERSHIP, self.THICKNESS)
        np.testing.assert_array_equal(
            fixed.compute(interp, radius(np.full(7, 70.0)), self.OUTSIDE_SOURCE_RANGE, MESH), 0.0
        )


@pytest.mark.parametrize("depth_km", [0.0, 100.0, 199.0, 210.0])
def test_bounded_indicator_is_bounded_and_monotone_through_the_floor(depth_km):
    out = BoundedLayerIndicator(base_transition_width_km=20.0)
    m = np.concatenate([
        np.geomspace(1.0, MEMBERSHIP_FLOOR, 60),
        np.geomspace(MEMBERSHIP_FLOOR, 1e-12, 40),
        np.array([0.0]),
    ])
    result = out.compute(masked(m, 200.0), radius(np.full(m.size, depth_km)), np.zeros(m.size, bool), MESH)
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0) and np.all(result <= 1.0)
    assert np.all(np.diff(result) <= 1e-12)


def test_mapped_membership_weight():
    # At the surface the radial step is one, so the field is the mapped membership.
    m = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    out = LayerIndicator(
        RadialQuinticTransition(20.0), MembershipCorrectedBaseDepth(),
        MappedMembershipWeight(lambda x: x ** 2),
    )
    result = out.compute(masked(m, 200.0), radius(np.zeros(5)), np.zeros(5, bool), MESH)
    np.testing.assert_allclose(result, m ** 2, rtol=1e-12)


# ---------------------------------------------------------------------------
# Geotherms and the membership field
# ---------------------------------------------------------------------------

class TestHalfSpaceCoolingGeotherm:
    def test_surface_is_zero_lab_is_one(self):
        interp = {"thickness": np.full(2, 100.0), "age": np.full(2, 80.0)}
        result = HalfSpaceCoolingGeotherm().compute(
            interp, radius([0.0, 100.0]), np.zeros(2, bool), MESH
        )
        assert result[0] < 1e-6
        assert result[1] > 1.0 - 1e-3

    def test_outside_source_range_uses_fallback_age_and_thickness(self):
        out = HalfSpaceCoolingGeotherm(fallback_thickness_km=120.0, fallback_age_myr=300.0)
        interp = {"thickness": np.array([999.0]), "age": np.array([12345.0])}
        result = out.compute(interp, radius([50.0]), np.array([True]), MESH)
        expected = ocean_erf_normalized(50e3, 120e3, 300.0, out.thermal_diffusivity_m2_per_s)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_zero_fallback_thickness_is_mantle_below_the_surface(self):
        interp = {"thickness": np.full(2, 100.0), "age": np.full(2, 80.0)}
        result = HalfSpaceCoolingGeotherm(fallback_thickness_km=0.0).compute(
            interp, radius([0.0, 50.0]), np.ones(2, bool), MESH
        )
        np.testing.assert_array_equal(result, [0.0, 1.0])


def test_linear_geotherm():
    # In range the profile is z / z_lab. Out of range it uses the fallback
    # thickness: 100 km by default, and no plate for a fallback of zero.
    r_target = radius([0.0, 50.0, 50.0, 0.0, 50.0])
    interp = {"thickness": np.array([100.0, 100.0, 400.0, 400.0, 400.0])}
    outside_source_range = np.array([False, False, True, True, True])
    np.testing.assert_allclose(
        LinearGeotherm().compute(interp, r_target, outside_source_range, MESH),
        [0.0, 0.5, 0.5, 0.0, 0.5],
    )
    np.testing.assert_allclose(
        LinearGeotherm(fallback_thickness_km=0.0).compute(interp, r_target, outside_source_range, MESH),
        [0.0, 0.5, 1.0, 0.0, 1.0],
    )


class TestBoundedLinearGeotherm:
    def test_blends_the_plate_profile_with_mantle_by_membership(self):
        # A 100 km plate reads 0.5 at 50 km depth, so the field is
        # m * 0.5 + (1 - m) in range and one elsewhere.
        m = np.array([1.0, 0.5, 0.25, 1.0, MEMBERSHIP_FLOOR / 2])
        outside_source_range = np.array([False, False, False, True, False])
        result = BoundedLinearGeotherm().compute(
            masked(m, 100.0), radius(np.full(5, 50.0)), outside_source_range, MESH
        )
        np.testing.assert_allclose(result, [0.5, 0.75, 0.875, 1.0, 1.0], rtol=1e-12)

    def test_continuous_across_the_membership_floor(self):
        m = MEMBERSHIP_FLOOR * np.array([1.0 + 1e-9, 1.0 - 1e-9])
        above, below = BoundedLinearGeotherm().compute(
            masked(m, 100.0), radius(np.full(2, 50.0)), np.zeros(2, bool), MESH
        )
        assert abs(above - below) <= MEMBERSHIP_FLOOR

    @pytest.mark.parametrize("depth_km", [0.0, 50.0, 150.0, 250.0])
    def test_bounded_and_finite_through_the_floor(self, depth_km):
        m = np.concatenate([
            np.geomspace(1.0, MEMBERSHIP_FLOOR, 50),
            np.geomspace(MEMBERSHIP_FLOOR, 1e-12, 50),
            np.array([0.0]),
        ])
        result = BoundedLinearGeotherm().compute(
            masked(m, 200.0), radius(np.full(m.size, depth_km)), np.zeros(m.size, bool), MESH
        )
        assert np.all(np.isfinite(result))
        assert np.all(result >= 0.0) and np.all(result <= 1.0)


@pytest.mark.parametrize("depth_km", [0.0, 1000.0])
def test_membership_field(depth_km):
    # Membership clipped to [0, 1], zero out of range, the same at every depth.
    interp = {"membership": np.array([-0.3, 0.0, 0.37, 1.0, 5.0, 0.9])}
    outside_source_range = np.array([False, False, False, False, False, True])
    result = MembershipField().compute(
        interp, radius(np.full(6, depth_km)), outside_source_range, MESH
    )
    np.testing.assert_allclose(result, [0.0, 0.0, 0.37, 1.0, 1.0, 0.0])


# ---------------------------------------------------------------------------
# Contracts shared by every output
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "output, interp",
    [
        (GlobalLayerIndicator(), {"thickness": np.array([999.0, 10.0])}),
        (GlobalLayerIndicator(lateral_weight=SourceLateralWeight()),
         {"thickness": np.array([999.0, 10.0]), "lateral_weight": np.array([0.2, 1.4])}),
        (BoundedLayerIndicator(), masked([0.5, 1.0], 200.0)),
        (BoundedLinearGeotherm(), masked([0.5, 1.0], 200.0)),
        (MembershipField(), {"membership": np.array([-0.3, 5.0])}),
    ],
    ids=["global", "source-weight", "bounded", "bounded-geotherm", "membership"],
)
def test_does_not_mutate_input(output, interp):
    before = {k: v.copy() for k, v in interp.items()}
    output.compute(interp, radius([0.0, 50.0]), np.array([True, False]), MESH)
    for k, v in before.items():
        np.testing.assert_array_equal(interp[k], v)


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: MeshConfig(r_outer=0.0), "r_outer must be positive"),
        (lambda: MeshConfig(depth_scale=0.0), "depth_scale must be positive"),
        (lambda: GlobalLayerIndicator(base_transition_width_km=-1.0),
         "base_transition_width_km must be positive"),
        (lambda: GlobalLayerIndicator(fixed_base_depth_km=0.0), "fixed_base_depth_km must be positive"),
        (lambda: GlobalLayerIndicator(fallback_thickness_km=-1.0),
         "fallback_thickness_km must be non-negative"),
        (lambda: BoundedLayerIndicator(base_transition_width_km=0.0),
         "base_transition_width_km must be positive"),
        (lambda: BoundedLayerIndicator(fixed_base_depth_km=0.0), "fixed_base_depth_km must be positive"),
        (lambda: HalfSpaceCoolingGeotherm(thermal_diffusivity_m2_per_s=0.0),
         "thermal_diffusivity_m2_per_s must be positive"),
        (lambda: HalfSpaceCoolingGeotherm(fallback_thickness_km=-1.0),
         "fallback_thickness_km must be non-negative"),
        (lambda: HalfSpaceCoolingGeotherm(fallback_age_myr=0.0), "fallback_age_myr must be positive"),
        (lambda: LinearGeotherm(fallback_thickness_km=-1.0),
         "fallback_thickness_km must be non-negative"),
    ],
)
def test_rejects_invalid_parameters(build, message):
    with pytest.raises(ValueError, match=message):
        build()


@pytest.mark.parametrize(
    "output, expected",
    [
        (GlobalLayerIndicator(), {"thickness"}),
        (GlobalLayerIndicator(fixed_base_depth_km=50.0), {"thickness"}),
        (GlobalLayerIndicator(lateral_weight=SourceLateralWeight()), {"thickness", "lateral_weight"}),
        (BoundedLayerIndicator(), {"masked_thickness", "membership"}),
        (BoundedLayerIndicator(fixed_base_depth_km=50.0), {"masked_thickness", "membership"}),
        (HalfSpaceCoolingGeotherm(), {"thickness", "age"}),
        (LinearGeotherm(), {"thickness"}),
        (BoundedLinearGeotherm(), {"masked_thickness", "membership"}),
        (MembershipField(), {"membership"}),
        (LayerIndicator(RadialQuinticTransition(), FixedBaseDepth(50.0), UniformLateralWeight()), set()),
        (LayerIndicator(RadialQuinticTransition(), FixedBaseDepth(50.0), MembershipLateralWeight()),
         {"membership"}),
        (LayerIndicator(RadialQuinticTransition(), MembershipCorrectedBaseDepth(), MembershipLateralWeight()),
         {"masked_thickness", "membership"}),
    ],
)
def test_requires(output, expected):
    # The presets keep their channels when a fixed base stops reading them, so
    # a fixed base does not change what the paired source must provide.
    assert output.requires == frozenset(expected)
