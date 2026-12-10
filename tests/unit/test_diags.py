import gc
import tempfile
import weakref
from numbers import Number
from unittest.mock import Mock, patch

import firedrake as fd
import gmsh
import numpy as np
import pytest

import gadopt

takes_boundary_id = ["min", "max", "integral", "l1norm", "l2norm"]
takes_dim = ["min", "max"]
# (diag, boundary, expected_value)
square_2by2_mesh_diag_params = [
    ("min", None, 0),
    ("max", None, 4),
    ("integral", None, 8),
    ("l1norm", None, 8),
    ("l2norm", None, np.sqrt(56 / 3)),
    ("rms", None, np.sqrt(14 / 3)),
    ("min", 1, 0),
    ("min", 2, 2),
    ("min", 3, 0),
    ("min", 4, 2),
    ("max", 1, 2),
    ("max", 2, 4),
    ("max", 3, 2),
    ("max", 4, 4),
    ("integral", 1, 2),
    ("integral", 2, 6),
    ("integral", 3, 2),
    ("integral", 4, 6),
    ("l1norm", 1, 2),
    ("l1norm", 2, 6),
    ("l1norm", 3, 2),
    ("l1norm", 4, 6),
    ("l2norm", 1, np.sqrt(8 / 3)),
    ("l2norm", 2, np.sqrt(56 / 3)),
    ("l2norm", 3, np.sqrt(8 / 3)),
    ("l2norm", 4, np.sqrt(56 / 3)),
]

# Translate the Firedrake square mesh boundary id to the tuples set by the
# "multiple_boundary" gmsh mesh.
equivalent_boundaries = {1: (11, 21), 2: (31, 41), 3: (71, 81), 4: (51, 61), None: None}

annulus_mesh_diag_params = [
    ("min", None, -np.sqrt(8)),
    ("max", None, np.sqrt(8)),
    ("integral", None, 0),
    ("l1norm", None, 28 * np.sqrt(2) / 3),
    ("l2norm", None, np.sqrt(15 * np.pi / 2)),
    ("rms", None, np.sqrt(5 / 2)),
    ("min", "top", -np.sqrt(8)),
    ("min", "bottom", -np.sqrt(2)),
    ("max", "top", np.sqrt(8)),
    ("max", "bottom", np.sqrt(2)),
    ("integral", "top", 0),
    ("integral", "bottom", 0),
    ("l1norm", "top", 4 * np.sqrt(32)),
    ("l1norm", "bottom", np.sqrt(32)),
    ("l2norm", "top", np.sqrt(16 * np.pi)),
    ("l2norm", "bottom", np.sqrt(2 * np.pi)),
]

scalar_diags = []
vector_diags = []
for diag in square_2by2_mesh_diag_params:
    scalar_diags.append(("square_mesh",) + diag)
    scalar_diags.append(
        ("multiple_boundary_mesh", diag[0], equivalent_boundaries[diag[1]], diag[2])
    )
    if diag[0] in takes_dim:
        vector_diags.append(("square_mesh",) + diag)
        vector_diags.append(
            ("multiple_boundary_mesh", diag[0], equivalent_boundaries[diag[1]], diag[2])
        )
for diag in annulus_mesh_diag_params:
    scalar_diags.append(("large_annulus_mesh",) + diag)
    if diag[0] in takes_dim:
        vector_diags.append(("large_annulus_mesh",) + diag)


@pytest.fixture(scope="module")
def square_mesh():
    mesh = fd.SquareMesh(10, 10, 2)
    mesh.cartesian = True
    return mesh


@pytest.fixture(scope="module")
def large_annulus_mesh():
    mesh1d = fd.CircleManifoldMesh(2048, radius=1, degree=2)
    mesh = fd.ExtrudedMesh(mesh1d, layers=256, extrusion_type="radial")
    mesh.cartesian = False
    return mesh


@pytest.fixture(scope="module")
def small_annulus_mesh():
    mesh1d = fd.CircleManifoldMesh(64, radius=1, degree=2)
    mesh = fd.ExtrudedMesh(mesh1d, layers=8, extrusion_type="radial")
    mesh.cartesian = False
    return mesh


@pytest.fixture(scope="module")
def multiple_boundary_mesh():
    gmsh.initialize()
    L = 2
    lc = L / 10
    gmsh.model.geo.addPoint(0, 0, 0, lc, 1)
    gmsh.model.geo.addPoint(L / 2, 0, 0, lc, 2)
    gmsh.model.geo.addPoint(L, 0, 0, lc, 3)
    gmsh.model.geo.addPoint(L, L / 2, 0, lc, 4)
    gmsh.model.geo.addPoint(L, L, 0, lc, 5)
    gmsh.model.geo.addPoint(L / 2, L, 0, lc, 6)
    gmsh.model.geo.addPoint(0, L, 0, lc, 7)
    gmsh.model.geo.addPoint(0, L / 2, 0, lc, 8)
    for i in range(1, 9):
        gmsh.model.geo.addLine(i, (i) % 8 + 1, i)
    gmsh.model.geo.addCurveLoop([1, 2, 3, 4, 5, 6, 7, 8], 9)
    gmsh.model.geo.addPlaneSurface([9], 10)
    for i in range(1, 9):
        gmsh.model.geo.addPhysicalGroup(1, [i], 10 * i + 1)
    gmsh.model.geo.addPhysicalGroup(2, [10], 91)
    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(2)
    with tempfile.NamedTemporaryFile(suffix=".msh") as f:
        gmsh.write(f.name)
        gmsh.finalize()
        mesh = fd.Mesh(f.name)
    mesh.cartesian = True
    return mesh


def test_unregistered_function(square_mesh):
    """
    Ensure that a function that has not been registered with a diagnostic object
    raises a Key Error if diagnostics are requested on that function.
    """
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    g = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    with pytest.raises(KeyError):
        diags.integral(g)


def test_mixed_function(square_mesh):
    """
    Ensure that, if a mixed function is passed to a diagnostic object, the
    subfunctions are stored with the correct <name>_<index> attribute name and that
    attempting to access the mixed function raises an AttributeError
    """
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    G = fd.FunctionSpace(mesh, "CG", 1)
    FG = fd.MixedFunctionSpace((F, G))
    fg = fd.Function(FG)
    diags = gadopt.BaseDiagnostics(quad_degree=4, fg=fg)
    assert hasattr(diags, "fg_0")
    assert hasattr(diags, "fg_1")
    with pytest.raises(AttributeError):
        diags.fg


def test_component_of_scalar(square_mesh):
    """
    Ensure that a attempting to retrieve a component of a scalar function raises a
    TypeError
    """
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    with pytest.raises(TypeError):
        diags._check_dim_valid(f)


@pytest.mark.parametrize(
    "mesh,boundary_id",
    [("square_mesh", "top"), ("small_annulus_mesh", 1), ("multiple_boundary_mesh", 1)],
)
def test_unknown_boundary(mesh: str, boundary_id: int | str, request):
    """
    Ensure that a KeyError is raised when diagnostics are requested on a non-existent
    boundary ID.

    Args:
        mesh_type: The mesh type to use (`square`, `annulus` or `multiple_boundary`)
        boundary_id: The boundary ID to test - note, should not exist on the mesh
    """
    mesh = request.getfixturevalue(mesh)
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    with pytest.raises(KeyError):
        diags._check_boundary_id(f, boundary_id)


def test_function_extraction(small_annulus_mesh):
    """
    Test the ability of _extract_functions to extract the base Firedrake function
    from an arbitrary UFL Form.
    """
    mesh = small_annulus_mesh
    F = fd.VectorFunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    vc = gadopt.utility.vertical_component(f)
    assert gadopt.diagnostics.extract_functions(vc) == {f}


@pytest.mark.parametrize(
    "mesh,bottom_id,top_id",
    [
        ("square_mesh", 3, 4),
        ("small_annulus_mesh", "bottom", "top"),
    ],
)
def test_u_vertical_matches_upward_component(
    mesh: str, bottom_id: int | str, top_id: int | str, request: pytest.FixtureRequest
):
    """
    Test that GeodynamicalDiagnostics.u_vertical returns the velocity
    component parallel to the upward normal.

    On a Cartesian mesh this is the vertical component. On an annulus mesh
    this is the radial component.
    """
    # mesh = get_mesh(mesh_type, L=2)
    mesh = request.getfixturevalue(mesh)
    V = fd.VectorFunctionSpace(mesh, "CG", 2)
    W = fd.FunctionSpace(mesh, "CG", 1)
    Z = V * W

    z = fd.Function(Z)
    u, _ = z.subfunctions

    X, Y = fd.SpatialCoordinate(mesh)
    u.interpolate(fd.as_vector([X + Y, 2.0 * Y - X]))

    diags = gadopt.GeodynamicalDiagnostics(z, None, bottom_id, top_id)

    u_vertical = diags.u_vertical()
    expected = gadopt.utility.vertical_component(u)

    error = fd.assemble((u_vertical - expected) ** 2 * fd.dx)

    assert error < 1.0e-12


@pytest.mark.parametrize(
    "mesh,bottom_id,top_id",
    [
        ("square_mesh", 3, 4),
        ("small_annulus_mesh", "bottom", "top"),
    ],
)
def test_u_vertical_and_u_horizontal_decompose_velocity(
    mesh: str, bottom_id: str | int, top_id: str | int, request: pytest.FixtureRequest
):
    """
    Test that the vertical and horizontal velocity components decompose
    the full velocity magnitude.

    On a Cartesian mesh the vertical component is the y/upward component.
    On an annulus mesh it is the radial component.
    """
    # mesh = get_mesh(mesh_type, L=2)
    mesh = request.getfixturevalue(mesh)
    V = fd.VectorFunctionSpace(mesh, "CG", 2)
    W = fd.FunctionSpace(mesh, "CG", 1)
    Z = V * W

    z = fd.Function(Z)
    u, _ = z.subfunctions

    X, Y = fd.SpatialCoordinate(mesh)
    u.interpolate(fd.as_vector([X + Y, 2.0 * Y - X]))

    diags = gadopt.GeodynamicalDiagnostics(z, None, bottom_id, top_id)

    u_vertical = diags.u_vertical()
    u_horizontal = diags.u_horizontal()

    error = fd.assemble(
        (fd.inner(u, u) - u_vertical**2 - fd.inner(u_horizontal, u_horizontal)) ** 2
        * fd.dx
    )

    assert error < 1.0e-12


def test_eta_free_surface_diagnostics(square_mesh):
    """The third component of the Stokes space states the free-surface diagnostics."""
    mesh = square_mesh
    V = fd.VectorFunctionSpace(mesh, "CG", 2)
    W = fd.FunctionSpace(mesh, "CG", 1)
    z = fd.Function(V * W * W)
    eta = z.subfunctions[2]
    X, Y = fd.SpatialCoordinate(mesh)
    eta.interpolate(X)

    # The four edges, one of which states the largest coordinate, the right one
    means = {}
    for marker in (1, 2, 3, 4):
        ds = fd.ds(domain=mesh, subdomain_id=marker)
        means[marker] = fd.assemble(X * ds) / fd.assemble(fd.Constant(1) * ds)
    top_id = max(means, key=means.get)

    diags = gadopt.GeodynamicalDiagnostics(z, top_id=top_id)

    # Every method defaults to the top boundary, along which the field is constant
    assert np.isclose(diags.eta_min(), means[top_id])
    assert np.isclose(diags.eta_max(), means[top_id])
    # The mean divides the integral the boundary states by its area alone
    assert np.isclose(diags.eta_mean(), means[top_id])
    assert np.isclose(diags.eta_mean(1), means[1])


def test_cache_outside_base_diagnostics():
    @gadopt.diagnostics.InstanceCacheMixin.ts_cache
    def func():
        return 1

    with pytest.raises(TypeError):
        func()


def test_cache_missing_attr(square_mesh):
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    decorator_factory = gadopt.diagnostics.InstanceCacheMixin.ts_cache(input_funcs="g")
    decorator = decorator_factory(diags.integral)
    with pytest.raises(AttributeError):
        decorator(diags, f)


def test_cache_not_a_function(square_mesh):
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    decorator_factory = gadopt.diagnostics.InstanceCacheMixin.ts_cache(
        input_funcs="integral"
    )
    decorator = decorator_factory(gadopt.BaseDiagnostics.integral)
    with pytest.raises(TypeError):
        decorator(diags, f)


def test_cache_declared_functions_cannot_grow(square_mesh):
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    g = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f, g=g)
    names = ["f"]
    decorator_factory = gadopt.diagnostics.InstanceCacheMixin.ts_cache(
        input_funcs=names
    )
    decorator = decorator_factory(gadopt.BaseDiagnostics.integral)
    decorator(diags, f)
    # Every entry states the set the first call did, so a set that has grown since
    # cannot state a different one
    names.append("g")
    with pytest.raises(ValueError, match="cannot also track"):
        decorator(diags, f)


def test_cache_declared_functions_read_again(square_mesh):
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    # A one-shot container states nothing on its second read, which asks for no
    # function the first did not
    decorator_factory = gadopt.diagnostics.InstanceCacheMixin.ts_cache(
        input_funcs=iter(("f",))
    )
    decorator = decorator_factory(gadopt.BaseDiagnostics.integral)
    decorator(diags, f)
    decorator(diags, f)


def test_cache_declared_functions_must_be_registered(square_mesh):
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    names = ["f"]
    decorator_factory = gadopt.diagnostics.InstanceCacheMixin.ts_cache(
        input_funcs=names
    )
    decorator = decorator_factory(gadopt.BaseDiagnostics.integral)
    decorator(diags, f)
    # A name the object does not hold is the more useful complaint, so it is stated
    # rather than the growth of the set
    names.append("g")
    with pytest.raises(AttributeError, match="No function named g"):
        decorator(diags, f)


def test_cache_is_used(square_mesh):
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    decorator_factory = gadopt.diagnostics.InstanceCacheMixin.ts_cache()
    mock = Mock(wraps=gadopt.BaseDiagnostics.integral)
    decorator = decorator_factory(mock)
    decorator(diags, f, None)
    decorator(diags, f, None)
    mock.assert_called_once()


def test_cache_references_dropped(square_mesh, small_annulus_mesh):
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    X, Y = fd.SpatialCoordinate(mesh)
    f.interpolate(X + Y)
    diags.max(f)
    # Store a reference to the existing diags object
    ref = weakref.ref(diags)
    # Invalidate all existing references created by this test
    mesh = small_annulus_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    X, Y = fd.SpatialCoordinate(mesh)
    f.interpolate(X + Y)
    diags.max(f)
    # Check the original diags object is dead
    assert ref() is None


def test_weak_func_op_cache_references_dropped(small_annulus_mesh):
    mesh = small_annulus_mesh
    F = fd.VectorFunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    vc = gadopt.utility.vertical_component(f)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    X, Y = fd.SpatialCoordinate(mesh)
    f.interpolate(fd.as_vector([X * Y, X + Y]))
    _ = diags.integral(vc)
    refs = [
        ref for ref in gadopt.diagnostics._weak_func_op_cache.keyrefs() if ref() is vc
    ]
    # One reference to vc in the _weak_func_op_cache
    assert len(refs) == 1
    ref = refs[0]
    # remove the only strong references to vc and diags
    vc = None
    diags = None
    # Firedrake caches the assembler of a form on the form itself, which the assembler
    # refers back to, so the form leaves a cycle for the collector to free
    gc.collect()
    # Check the ref from _weak_func_op_cache is dead
    assert ref() is None
    # Check the entry has been removed from the dict
    assert ref not in gadopt.diagnostics._weak_func_op_cache.keyrefs()


def test_no_functions_never_cached(square_mesh):
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    with patch.object(
        gadopt.BaseDiagnostics, "no_func_diag", return_value=1, create=True
    ) as mock_method:
        diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
        decorator_factory = gadopt.diagnostics.InstanceCacheMixin.ts_cache()
        decorator = decorator_factory(gadopt.BaseDiagnostics.no_func_diag)
        decorator(diags)
        decorator(diags)
        assert mock_method.call_count == 2


def test_cache_invalidated(square_mesh):
    mesh = square_mesh
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    X, Y = fd.SpatialCoordinate(mesh)
    f.interpolate(X + Y)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    decorator_factory = gadopt.diagnostics.InstanceCacheMixin.ts_cache()
    mock = Mock(wraps=gadopt.BaseDiagnostics.integral)
    decorator = decorator_factory(mock)
    decorator(diags, f, None)
    f.assign(-f)
    decorator(diags, f, None)
    assert mock.call_count == 2


@pytest.mark.parametrize(
    "mesh,diag_name,boundary_id,analytical_soln",
    scalar_diags,
    ids=["_".join([str(j) for j in i[:3]]) for i in scalar_diags],
)
def test_analytical_scalar(
    mesh: str,
    diag_name: str,
    boundary_id: tuple[int, int] | int | str,
    analytical_soln: Number,
    request: pytest.FixtureRequest,
):
    """
    Test the diagnostic function `diag_name` on the domain described by `mesh_name`
    on the boundary `boundary_id`. The output of the diagnostic function is compared
    to the analytical solution for that diagnostic on the function:

    $$
        f(x,y) = x + y
    $$

    Args:
        mesh_type: The mesh type to use (`square`, `annulus` or `multiple_boundary`)
        diag_name: The diagnostic to check.
        boundary_id: The boundary ID to test, where `None` indicates the entire domain
        analytical_soln: The expected solution for the diagnostic tested
    """
    mesh = request.getfixturevalue(mesh)
    F = fd.FunctionSpace(mesh, "CG", 1)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    X, Y = fd.SpatialCoordinate(mesh)
    f.interpolate(X + Y)
    diag = getattr(diags, diag_name)
    # Tolerances need to be a bit slacker for the annulus mesh
    if mesh.cartesian:
        # square and multiple boundary
        rtol = 1e-8
        atol = 1e-11
    else:
        # annulus
        rtol = 1e-6
        atol = 1e-5
    if diag_name in takes_boundary_id:
        np.testing.assert_allclose(
            diag(f, boundary_id), analytical_soln, rtol=rtol, atol=atol
        )
    else:
        np.testing.assert_allclose(diag(f), analytical_soln, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "mesh,diag_name,boundary_id,analytical_soln",
    vector_diags,
    ids=["_".join([str(j) for j in i[:3]]) for i in vector_diags],
)
def test_analytical_vector(
    mesh: str,
    diag_name: str,
    boundary_id: tuple[int, int] | int | str,
    analytical_soln: Number,
    request: pytest.FixtureRequest,
):
    """
    Test the diagnostic function `diag_name` on the domain described by `mesh_name`
    on the boundary `boundary_id` for the y component of a vector function. The vector
    function is defined as

    $$
        f(x,y) = [ xy, x + y ]
    $$

    Args:
        mesh_type: The mesh type to use (`square`, `annulus` or `multiple_boundary`)
        diag_name: The diagnostic to check.
        boundary_id: The boundary ID to test, where `None` indicates the entire domain
        analytical_soln: The expected solution for the diagnostic tested
    """
    # mesh = get_mesh(mesh_type, L=2)
    mesh = request.getfixturevalue(mesh)
    F = fd.VectorFunctionSpace(mesh, "CG", 2)
    f = fd.Function(F)
    diags = gadopt.BaseDiagnostics(quad_degree=4, f=f)
    X, Y = fd.SpatialCoordinate(mesh)
    f.interpolate(fd.as_vector([X * Y, X + Y]))
    diag = getattr(diags, diag_name)
    # Tolerances need to be a bit slacker for the annulus mesh
    if mesh.cartesian:
        rtol = 1e-8
        atol = 1e-11
    else:
        rtol = 1e-6
        atol = 1e-5
    if diag_name in takes_boundary_id:
        np.testing.assert_allclose(
            diag(f, boundary_id, dim=1), analytical_soln, rtol=rtol, atol=atol
        )
    else:
        np.testing.assert_allclose(
            diag(f, dim=1), analytical_soln, rtol=rtol, atol=atol
        )
