"""Tests for ScalarFieldConnector and the connector factories.

These tests need no plate reconstruction. A PointCloudSource around a Mock
gtrack producer stands in for a real source, and a Mock source stands in where
the connector never asks for data. The regression against a real
reconstruction is in tests/gplates_connectors.
"""

import gc
from unittest.mock import Mock

import firedrake as fd
import numpy as np
import pytest
from mpi4py import MPI

from gadopt.gplates import (
    BoundedLayerIndicator,
    BoundedLinearGeotherm,
    ConnectorFactory,
    GlobalLayerIndicator,
    GplatesScalarFunction,
    HalfSpaceCoolingGeotherm,
    InterpolationConfig,
    LinearGeotherm,
    LithosphereConnectorFactory,
    MembershipCorrectedBaseDepth,
    MeshConfig,
    OutputStrategy,
    PointCloudSource,
    PolygonConnectorFactory,
    ScalarFieldConnector,
    Source,
    SourceLateralWeight,
    UniformLateralWeight,
    pyGplatesConnector,
)
# Not part of the public gadopt.gplates API, so imported from its module.
from gadopt.gplates.outputs import FALLBACK_THICKNESS_KM, MEMBERSHIP_FLOOR
from gtrack import PointCloud
from gtrack.age_sources import AgeCloudSource

# Window, in Myr, within which a source or connector reuses its cached result.
DELTA_T = 1.0


def point_cloud_source(xyz, channels, comm=MPI.COMM_WORLD):
    """Wrap a fixed cloud in a PointCloudSource with a Mock producer and plate model.

    The producer returns the same cloud at every age. Ages and non-dimensional
    times are equal, and the plate model accepts ages up to 200 Ma.
    """
    producer = Mock(spec=AgeCloudSource)
    producer.provides = frozenset(channels)
    producer.monotonic_backward = False
    producer.at_age.return_value = Mock(
        spec=PointCloud, xyz=xyz, get_property=Mock(side_effect=channels.__getitem__)
    )
    plate_model = Mock(
        spec=pyGplatesConnector, oldest_age=200.0, delta_t=DELTA_T,
        ndtime2age=Mock(side_effect=float), age2ndtime=Mock(side_effect=float),
    )
    return PointCloudSource(producer, plate_model, comm=comm)


def mock_source(provides, comm=MPI.COMM_WORLD):
    """Return a Mock source for a connector that never asks for data."""
    return Mock(spec=Source, provides=frozenset(provides), comm=comm)


def random_source():
    """Return a source of 20 random points with thickness and membership."""
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(20, 3))
    return point_cloud_source(
        6.371e6 * xyz / np.linalg.norm(xyz, axis=1, keepdims=True),
        {"thickness": rng.uniform(50.0, 200.0, 20), "membership": rng.uniform(0.0, 1.0, 20)},
    )


def target_coords(sign=1.0):
    """Return 15 random target nodes on a sphere of radius 2."""
    xyz = np.random.default_rng(1).normal(size=(15, 3))
    return sign * 2.0 * xyz / np.linalg.norm(xyz, axis=1, keepdims=True)


def fibonacci_directions(n):
    """Return ``n`` quasi-uniform unit vectors."""
    i = np.arange(n, dtype=float) + 0.5
    polar = np.arccos(np.clip(1.0 - 2.0 * i / n, -1.0, 1.0))
    azimuth = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([
        np.cos(azimuth) * np.sin(polar),
        np.sin(azimuth) * np.sin(polar),
        np.cos(polar),
    ])


# A constant-depth polar cap on a quasi-uniform cloud. Inside the cap the
# membership is one and the thickness is CAP_DEPTH_KM; outside both are zero.
# Linear interpolation preserves masked_thickness = CAP_DEPTH_KM * membership,
# so dividing by a nonzero membership must recover the depth for any width.
CAP_RADIUS_RAD = 0.5
CAP_DEPTH_KM = 200.0


def cap_source():
    """Return the bounded source of the polar cap, 20000 points."""
    directions = fibonacci_directions(20000)
    inside = (np.arccos(np.clip(directions[:, 2], -1.0, 1.0)) < CAP_RADIUS_RAD).astype(float)
    return point_cloud_source(
        6.371e6 * directions,
        {"membership": inside, "masked_thickness": CAP_DEPTH_KM * inside},
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "provides, output, missing",
    [
        ({"thickness", "age"}, GlobalLayerIndicator(), None),
        ({"thickness", "age"}, HalfSpaceCoolingGeotherm(), None),
        ({"thickness", "membership"}, LinearGeotherm(), None),
        ({"masked_thickness", "membership"}, BoundedLayerIndicator(), None),
        ({"masked_thickness", "membership"}, BoundedLinearGeotherm(), None),
        ({"thickness", "membership"}, HalfSpaceCoolingGeotherm(), r"requires \['age'\]"),
        # A bounded source carries masked_thickness, which an unbounded output
        # must not read as a physical thickness.
        ({"masked_thickness", "membership"}, GlobalLayerIndicator(), r"requires \['thickness'\]"),
        ({"masked_thickness", "membership"}, LinearGeotherm(), r"requires \['thickness'\]"),
    ],
)
def test_requires_provides_contract(provides, output, missing):
    if missing is None:
        ScalarFieldConnector(mock_source(provides), output)
    else:
        with pytest.raises(ValueError, match=missing):
            ScalarFieldConnector(mock_source(provides), output)


def test_gc_collect_frequency_validated():
    with pytest.raises(ValueError, match="gc_collect_frequency"):
        ScalarFieldConnector(mock_source({"thickness"}), GlobalLayerIndicator(), gc_collect_frequency=0)


@pytest.fixture(scope="module")
def tiny_mesh():
    """Return the cheapest mesh that GplatesScalarFunction accepts."""
    return fd.UnitIntervalMesh(1)


def test_vector_space_rejected(tiny_mesh):
    conn = ScalarFieldConnector(mock_source({"thickness"}), GlobalLayerIndicator())
    with pytest.raises(TypeError, match="scalar function space"):
        GplatesScalarFunction(fd.VectorFunctionSpace(tiny_mesh, "CG", 1), indicator_connector=conn)


def test_different_communicator_rejected(tiny_mesh):
    # One rank cannot hold two communicators with different processes, so a
    # Mock communicator reports the comparison result.
    comm = Mock(spec=MPI.Comm, rank=0)
    comm.Compare.return_value = MPI.UNEQUAL
    conn = ScalarFieldConnector(mock_source({"thickness"}, comm=comm), GlobalLayerIndicator())
    with pytest.raises(ValueError, match="different communicators"):
        GplatesScalarFunction(fd.FunctionSpace(tiny_mesh, "CG", 1), indicator_connector=conn)


# ---------------------------------------------------------------------------
# Evaluation and caches
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("frequency, n_calls, expected", [(3, 9, 3), (None, 5, 0), (1, 4, 4)])
def test_collect_cadence(monkeypatch, frequency, n_calls, expected):
    collect = Mock()
    monkeypatch.setattr("gadopt.gplates.connectors.gc.collect", collect)
    conn = ScalarFieldConnector(random_source(), GlobalLayerIndicator(), gc_collect_frequency=frequency)
    target = target_coords()
    # Ages DELTA_T or more apart, so every call computes a new result.
    for age in range(90, 90 - 10 * n_calls, -10):
        conn.get_indicator(target, float(age))
    assert collect.call_count == expected


def test_result_cache():
    # The result cache is keyed on the identity of the target array, so a copy
    # with the same values misses, and on the age to within DELTA_T.
    output = Mock(spec=OutputStrategy, requires=frozenset({"thickness"}))
    conn = ScalarFieldConnector(random_source(), output)
    target = target_coords()

    first = conn.get_indicator(target, 10.0)
    assert conn.get_indicator(target, 10.0 + 0.5 * DELTA_T) is first
    assert output.compute.call_count == 1
    conn.get_indicator(target.copy(), 10.0)
    assert output.compute.call_count == 2
    conn.get_indicator(target, 10.0 + DELTA_T)
    assert output.compute.call_count == 3

    # The cache holds the target array through a weak reference. Once that
    # array is released, the next request misses without raising.
    released = target_coords()
    conn.get_indicator(released, 20.0)
    del released
    gc.collect()
    assert conn._cached_coords_ref() is None
    conn.get_indicator(target_coords(), 20.0)
    assert output.compute.call_count == 5


def test_geometry_cache(monkeypatch):
    # One source at one age computes its cloud once and builds one cKDTree for
    # each distinct set of target values and interpolation settings, whichever
    # connector asks. A new age recomputes the cloud and builds again.
    from gadopt.gplates import interpolation

    tree = Mock(wraps=interpolation.cKDTree)
    monkeypatch.setattr(interpolation, "cKDTree", tree)
    src = random_source()
    target = target_coords()

    def connector(**config):
        return ScalarFieldConnector(src, GlobalLayerIndicator(), interpolation=InterpolationConfig(**config))

    first = connector(neighbor_count=4)
    out = first.get_indicator(target, 50.0)
    # A second connector with equal settings shares the build.
    np.testing.assert_array_equal(connector(neighbor_count=4).get_indicator(target, 50.0), out)
    assert tree.call_count == 1
    # So does a geotherm on the same source, which reads the same cloud.
    ScalarFieldConnector(src, LinearGeotherm(), interpolation=InterpolationConfig(neighbor_count=4)).get_indicator(
        target, 50.0
    )
    assert tree.call_count == 1
    # A different neighbour count, a different kernel alone, or different
    # target values each build their own geometry.
    connector(neighbor_count=5).get_indicator(target, 50.0)
    connector(neighbor_count=4, kernel="idw").get_indicator(target, 50.0)
    first.get_indicator(target_coords(sign=-1.0), 50.0)
    assert tree.call_count == 4
    # Those entries do not evict the first one: a new connector with the first
    # settings at the same age finds its geometry.
    connector(neighbor_count=4).get_indicator(target, 50.0)
    assert tree.call_count == 4
    assert src.producer.at_age.call_count == 1

    first.get_indicator(target, 50.0 - DELTA_T)
    assert tree.call_count == 5
    assert src.producer.at_age.call_count == 2


def test_empty_cloud_leaves_every_node_to_the_output():
    # With no source point, the output receives zeros for each channel it
    # requires and an outside_source_range mask that is True everywhere.
    src = point_cloud_source(np.empty((0, 3)), {"thickness": np.empty(0)})
    output = Mock(spec=OutputStrategy, requires=frozenset({"thickness"}))
    target = target_coords()
    result = ScalarFieldConnector(src, output).get_indicator(target, 50.0)

    (interpolated, _, outside_source_range, _), _ = output.compute.call_args
    np.testing.assert_array_equal(interpolated["thickness"], np.zeros(len(target)))
    assert outside_source_range.all()
    assert result is output.compute.return_value


@pytest.fixture(scope="module")
def src():
    """Return the polar-cap source, shared because its cloud is large."""
    return cap_source()


class TestMembershipDoesNotContaminateDepth:
    """Keep regional membership separate from physical thickness.

    If one channel contains their product, interpolation changes both the
    recovered depth and the lateral weight. Separate channels allow the kernel
    width to control spatial smoothing without changing a constant depth.

    A variable depth field still depends on kernel width because interpolation
    smooths that field. These tests isolate membership contamination by using a
    constant physical depth.

    The target nodes differ from the source points, so every value comes from
    a weighted sum over several source points.
    """

    # 2.5x apart, both comfortably above the ~0.025 rad seed spacing so
    # neither degenerates into nearest-neighbour lookup.
    SIGMAS = (0.03, 0.075)
    # Large enough that the Gaussian is not truncated by the kNN cutoff:
    # sqrt(400/pi) * 0.025 ~ 0.28 rad, about 3.7 sigma at the wider setting.
    K = 400

    def field(self, src, sigma, polar_angles, depth_km):
        mesh = MeshConfig()
        cfg = InterpolationConfig(
            kernel="gaussian",
            gaussian_width_rad=sigma,
            neighbor_count=self.K,
            max_source_separation_rad=1.0,
        )
        conn = ScalarFieldConnector(
            src, BoundedLayerIndicator(base_transition_width_km=20.0), mesh=mesh, interpolation=cfg
        )
        azimuth = np.linspace(0.0, 2.0 * np.pi, len(polar_angles), endpoint=False)
        directions = np.column_stack([
            np.cos(azimuth) * np.sin(polar_angles),
            np.sin(azimuth) * np.sin(polar_angles),
            np.cos(polar_angles),
        ])
        return conn.get_indicator(directions * (mesh.r_outer - depth_km / mesh.depth_scale), 0.0)

    def test_recovered_depth_is_uncontaminated_across_the_edge(self, src):
        """Compare the surface and deep fields across the cap boundary.

        At 190 km depth, each covered node remains above the 200 km base.
        Its value must equal its surface membership for every kernel width.
        A base computed from `membership * thickness` fails this comparison.
        """
        polar = np.linspace(0.30, 0.70, 40)  # cap edge is at 0.5 rad

        for sigma in self.SIGMAS:
            surface = self.field(src, sigma, polar, 0.0)
            above_base = self.field(src, sigma, polar, 190.0)

            # Where the region is present at all, the two agree to round-off.
            covered = surface > MEMBERSHIP_FLOOR
            # The compared nodes must lie on both sides of the cap edge, so
            # the comparison includes the transition and not only the interior.
            assert covered[polar < CAP_RADIUS_RAD].any() and covered[polar > CAP_RADIUS_RAD].any()
            np.testing.assert_allclose(
                above_base[covered], surface[covered], rtol=1e-12, atol=1e-14,
                err_msg=f"base depth contaminated by membership at sigma={sigma}",
            )
            # Below the floor, the correction rejects a depth recovered from
            # division by vanishing membership.
            np.testing.assert_array_equal(above_base[~covered], 0.0)
            assert np.all(surface[~covered] <= MEMBERSHIP_FLOOR)

    def test_interior_weight_is_uncontaminated(self, src):
        """Keep the interior weight independent of depth and kernel width."""
        polar = np.linspace(0.0, 0.15, 12)  # >= 4.7 sigma clear of the edge
        for sigma in self.SIGMAS:
            np.testing.assert_allclose(self.field(src, sigma, polar, 0.0), 1.0, atol=1e-6)

    def test_bandwidth_still_controls_the_transition_width(self, src):
        """Confirm that kernel width still controls the membership transition."""
        polar = np.linspace(0.30, 0.70, 40)
        narrow = self.field(src, self.SIGMAS[0], polar, 0.0)
        wide = self.field(src, self.SIGMAS[1], polar, 0.0)

        # Measure the angular span between membership values of 0.9 and 0.1.
        def span(field):
            return polar[field <= 0.1].min() - polar[field >= 0.9].max()

        assert span(wide) > span(narrow)


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "slot, create, class_keyword, cls",
    [
        ("source", "create_source", "source_class", PointCloudSource),
        ("output", "create_indicator_output", "output_class", GlobalLayerIndicator),
        ("geotherm_output", "create_geotherm_output", "geotherm_output_class", HalfSpaceCoolingGeotherm),
    ],
)
def test_factory_slot(slot, create, class_keyword, cls):
    # A slot is filled once, either by its create method or by assignment.
    with pytest.raises(TypeError, match="class is not configured"):
        getattr(ConnectorFactory(), create)()

    def args():
        if cls is PointCloudSource:
            return (Mock(spec=AgeCloudSource, provides=frozenset({"thickness"})), Mock(spec=pyGplatesConnector))
        return ()

    created = ConnectorFactory(**{class_keyword: cls})
    getattr(created, create)(*args())
    assert type(getattr(created, slot)) is cls

    assigned = ConnectorFactory()
    value = cls(*args())
    setattr(assigned, slot, value)
    assert getattr(assigned, slot) is value
    with pytest.raises(RuntimeError, match="already has"):
        setattr(assigned, slot, cls(*args()))


def test_factory_connectors_share_the_source_and_settings():
    mesh = MeshConfig(r_outer=2.22)
    interpolation = InterpolationConfig(neighbor_count=8)
    factory = LithosphereConnectorFactory(mesh=mesh, interpolation=interpolation, gc_collect_frequency=3)

    with pytest.raises(RuntimeError, match="A source must be created"):
        _ = factory.indicator
    factory.source = mock_source({"thickness", "age"})
    with pytest.raises(RuntimeError, match="The indicator output must be created"):
        _ = factory.indicator
    with pytest.raises(RuntimeError, match="The geotherm output must be created"):
        _ = factory.geotherm

    factory.create_indicator_output()
    factory.create_geotherm_output()
    indicator, geotherm = factory.indicator, factory.geotherm
    assert indicator.source is geotherm.source is factory.source
    assert isinstance(indicator.output, GlobalLayerIndicator)
    assert isinstance(geotherm.output, HalfSpaceCoolingGeotherm)
    for conn in (indicator, geotherm):
        assert conn.mesh is mesh
        assert conn.interpolation is interpolation
        assert conn.gc_collect_frequency == 3


@pytest.mark.parametrize(
    "factory_class", [ConnectorFactory, LithosphereConnectorFactory, PolygonConnectorFactory]
)
def test_factory_rejects_an_unknown_connector_keyword(factory_class):
    with pytest.raises(TypeError, match="interpolaton"):
        factory_class(interpolaton=InterpolationConfig())


def test_factory_forwards_output_arguments():
    factory = LithosphereConnectorFactory()
    lateral_weight = SourceLateralWeight()
    factory.create_indicator_output(lateral_weight=lateral_weight)
    assert factory.output.lateral_weight is lateral_weight
    assert factory.output.requires == frozenset({"thickness", "lateral_weight"})


def test_factory_outputs_have_the_class_defaults():
    # The presets add no defaults of their own, so the outputs they build carry
    # the defaults of the output classes.
    lithosphere = LithosphereConnectorFactory()
    lithosphere.create_indicator_output()
    lithosphere.create_geotherm_output()
    assert lithosphere.output.radial_transition.base_transition_width_km == 10.0
    assert lithosphere.output.base_depth.fallback_thickness_km == FALLBACK_THICKNESS_KM
    assert isinstance(lithosphere.output.lateral_weight, UniformLateralWeight)
    geotherm = lithosphere.geotherm_output
    assert geotherm.thermal_diffusivity_m2_per_s == 1e-6
    assert geotherm.fallback_thickness_km == FALLBACK_THICKNESS_KM
    assert geotherm.fallback_age_myr == 500.0

    polygon = PolygonConnectorFactory()
    polygon.create_indicator_output()
    assert polygon.output.radial_transition.base_transition_width_km == 10.0
    assert isinstance(polygon.output.base_depth, MembershipCorrectedBaseDepth)
