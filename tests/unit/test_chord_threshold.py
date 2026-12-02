"""Test the interpolation geometry: the source-range threshold and the kernel weights.

`max_source_separation_rad` is a great-circle angle, but `cKDTree` returns chord
distances. The difference scales with the cube of the angle and can change the
`outside_source_range` value near the configured limit.

The tests use synthetic geometry with known angular separations and call
`SphericalKNNInterpolator.geometry` directly.
"""

import numpy as np
import pytest

from gadopt.gplates import InterpolationConfig, SphericalKNNInterpolator
from gadopt.gplates.interpolation import _angle_to_chord, gather

NORTH_POLE = np.array([0.0, 0.0, 1.0])

# These distant source points exercise the multi-neighbour branch. They are not
# the nearest source point for any target in these tests.
SOUTHERN_DECOYS = np.array([
    [0.10, 0.00, -0.99],
    [0.00, 0.10, -0.99],
    [-0.10, 0.00, -0.99],
])

# This fixed pair is nearly antipodal. Floating-point normalisation places
# their measured chord within 1e-12 of the theoretical limit of 2.0, on either
# side of it.
ANTIPODAL_SEED = np.array([-2.013482844627813, -0.48239538641784946, 1.5224601960339834])
ANTIPODAL_TARGET = np.array([3.1728399750360494, 0.7601571425767154, -2.399088019680025])


def point_at_angle(theta):
    """Return the unit point at great-circle angle ``theta`` from the north pole."""
    return np.array([np.sin(theta), 0.0, np.cos(theta)])


def outside_source_range(source_xyz, targets, max_source_separation_rad):
    """Return the ``outside_source_range`` mask of the geometry."""
    interpolator = SphericalKNNInterpolator(
        InterpolationConfig(max_source_separation_rad=max_source_separation_rad)
    )
    return interpolator.geometry(source_xyz, targets)["outside_source_range"]


def test_angle_to_chord():
    assert _angle_to_chord(0.5) == pytest.approx(2.0 * np.sin(0.25))
    assert _angle_to_chord(0.02) == pytest.approx(2.0 * np.sin(0.01))
    # Infinity avoids a floating-point comparison at the antipodal limit.
    assert _angle_to_chord(np.pi) == np.inf


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"max_source_separation_rad": 0.0}, "must be positive"),
        ({"max_source_separation_rad": -0.1}, "must be positive"),
        # Beyond pi, a larger angle gives a smaller chord threshold.
        ({"max_source_separation_rad": np.pi + 1e-9}, "at most pi"),
        ({"gaussian_width_rad": np.pi + 1e-9}, "at most pi radians"),
    ],
)
def test_rejects_invalid_angles(kwargs, message):
    with pytest.raises(ValueError, match=message):
        InterpolationConfig(**kwargs)


@pytest.mark.parametrize(
    "source_xyz",
    [NORTH_POLE[None, :], np.vstack([NORTH_POLE[None, :], SOUTHERN_DECOYS])],
    ids=["single-neighbour", "multiple-neighbours"],
)
def test_threshold_is_an_angle(source_xyz):
    # The nodes sit in the window where the chord and the angle disagree.
    targets = np.array([point_at_angle(t) for t in (0.497, 0.503, 0.51)])
    np.testing.assert_array_equal(
        outside_source_range(source_xyz, targets, 0.5), [False, True, True], strict=True
    )


@pytest.mark.parametrize(
    "cloud",
    [
        ANTIPODAL_SEED[None, :],
        np.vstack([ANTIPODAL_SEED, ANTIPODAL_SEED + np.array([1e-3, -1e-3, 1e-3])]),
    ],
    ids=["single-neighbour", "multiple-neighbours"],
)
def test_pi_disables_the_threshold(cloud):
    assert not outside_source_range(cloud, ANTIPODAL_TARGET[None, :], np.pi).any()
    # A smaller angle restores the finite limit.
    assert outside_source_range(cloud, ANTIPODAL_TARGET[None, :], 3.0).all()


class TestKernelWeights:
    """Check the kernel weights at the edges of their range."""

    # Two source points at the pole and at 0.05 rad from it, with distinct values.
    SOURCE = np.array([NORTH_POLE, point_at_angle(-0.05)])
    VALUES = np.array([100.0, 20.0])

    def interpolate(self, thetas, values=VALUES, **config):
        interpolator = SphericalKNNInterpolator(InterpolationConfig(neighbor_count=2, **config))
        targets = np.array([point_at_angle(t) for t in thetas])
        return gather(interpolator.geometry(self.SOURCE, targets), values)

    def test_gaussian_width_is_an_angle(self):
        width_rad = 0.5
        (result,) = self.interpolate([0.0], gaussian_width_rad=width_rad)
        weight = np.exp(-_angle_to_chord(0.05)**2 / (2.0 * _angle_to_chord(width_rad)**2))
        np.testing.assert_allclose(result, (100.0 + 20.0 * weight) / (1.0 + weight))

    def test_gaussian_weights_sum_to_one_far_from_the_cloud(self):
        # The default width is about 0.04 rad, so the unnormalised Gaussian
        # weights at 0.3 and 0.4 rad underflow towards zero.
        result = self.interpolate([0.3, 0.4], np.full(2, 100.0), max_source_separation_rad=0.5)
        np.testing.assert_allclose(result, 100.0, rtol=1e-12)

    def test_gaussian_is_continuous_at_a_source_point(self):
        # The field has a slope of order 1e3 per radian here, so a step of
        # 1e-6 rad moves it by about 1e-3.
        on_point, near_point = self.interpolate([0.0, 1e-6])
        assert abs(on_point - near_point) < 1e-2
        assert on_point < self.VALUES[0]

    def test_idw_takes_the_value_of_a_coincident_source_point(self):
        (on_point,) = self.interpolate([0.0], kernel="idw")
        assert on_point == self.VALUES[0]
