from itertools import groupby

import firedrake as fd
import numpy as np
from ufl.core.expr import Expr


def clip_expression(expr: Expr, minimum: float | Expr, maximum: float | Expr) -> Expr:
    """Clamps an expression to an interval.

    Args:
      expr:
        The expression to clamp
      minimum:
        The lower bound, applied first
      maximum:
        The upper bound

    Returns:
      The expression restricted to the interval its bounds delimit
    """
    return fd.min_value(fd.max_value(expr, minimum), maximum)


def generate_mesh(
    domain_dims: tuple[float, float], mesh_layers: dict[str, float | list[float]]
) -> None:
    """Writes a layered triangulation of a rectangular domain with Gmsh.

    The domain is built upwards from its base, one extrusion per layer, so that the
    first thickness and vertical resolution describe the bottom layer. Gmsh is imported
    here, rather than with the other imports, so that a run generating its mesh with
    Firedrake does not require it. The mesh is written to `mesh.msh`, in the working
    directory.

    Args:
      domain_dims:
        The width and height of the domain
      mesh_layers:
        The layer thicknesses and vertical resolutions, bottom layer first, and the
        horizontal resolution, all in the units of `domain_dims`

    Raises:
      ValueError: The layer lists differ in length or are empty, or a thickness or a
        resolution is not positive
      RuntimeError: Gmsh does not return the entities an extrusion creates
    """
    import gmsh

    thicknesses = mesh_layers["thickness"]
    vertical_resolutions = mesh_layers["vertical_resolution"]
    if len(thicknesses) != len(vertical_resolutions):
        raise ValueError(
            f"The mesh states {len(thicknesses)} layer thicknesses and "
            f"{len(vertical_resolutions)} vertical resolutions, and the two must state "
            "one of each per layer."
        )
    if not thicknesses:
        raise ValueError("The mesh states no layer, and must state at least one.")
    if min(thicknesses) <= 0.0:
        raise ValueError(
            f"The mesh states a layer thickness of {min(thicknesses)}, and every "
            "thickness must be positive."
        )
    if min(vertical_resolutions) <= 0.0:
        raise ValueError(
            f"The mesh states a vertical resolution of {min(vertical_resolutions)}"
            ", and every resolution must be positive."
        )
    horizontal_resolution = mesh_layers["horizontal_resolution"]
    if horizontal_resolution <= 0.0:
        raise ValueError(
            f"The mesh states a horizontal resolution of {horizontal_resolution}, and "
            "it must be positive."
        )

    gmsh.initialize()
    gmsh.model.add("mesh")

    point_1 = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, horizontal_resolution)
    point_2 = gmsh.model.geo.addPoint(domain_dims[0], 0.0, 0.0, horizontal_resolution)

    line_1 = gmsh.model.geo.addLine(point_1, point_2)

    top_curve = line_1
    side_curves = []
    layer_surfaces = []
    for layer_thickness, layer_resolution in zip(thicknesses, vertical_resolutions):
        extruded_entities = gmsh.model.geo.extrude(
            [(1, top_curve)],
            0.0,
            layer_thickness,
            0.0,
            numElements=[round(layer_thickness / layer_resolution)],
            recombine=False,
        )
        surfaces = [tag for dim, tag in extruded_entities if dim == 2]
        curves = [tag for dim, tag in extruded_entities if dim == 1]
        if not surfaces or len(curves) < 3:
            raise RuntimeError("Gmsh extrusion did not return the expected entities.")

        # Gmsh returns the new top curve before the two lateral curves.
        top_curve = curves[0]
        side_curves.extend(curves[1:])
        layer_surfaces.extend(surfaces)

    gmsh.model.geo.synchronize()

    gmsh.model.addPhysicalGroup(1, [line_1], tag=1)
    gmsh.model.addPhysicalGroup(1, [top_curve], tag=2)
    gmsh.model.addPhysicalGroup(1, side_curves[::2], tag=3)
    gmsh.model.addPhysicalGroup(1, side_curves[1::2], tag=4)

    gmsh.model.addPhysicalGroup(2, layer_surfaces, tag=1)

    gmsh.model.mesh.generate(2)

    gmsh.write("mesh.msh")
    gmsh.finalize()


def longest_run(flags: np.ndarray) -> tuple[int, int]:
    """Locates the longest cyclic run of True entries in a boolean array.

    The array is treated as circular, so a run may wrap from its end to its start.
    Scanning it twice makes every wrapping run appear whole, at the cost of seeing each
    run that does not wrap twice, which leaves the longest run unaffected.

    Args:
      flags:
        The boolean array to scan

    Returns:
      The index of the first entry of the longest run and the number of entries it holds
    """
    n_entries = len(flags)
    best_start, best_length = 0, 0
    position = 0
    for is_true, run in groupby(np.concatenate([flags, flags])):
        length = len(list(run))
        if is_true:
            # An array of nothing but True entries gives a single run spanning both
            # copies, which the clip brings back to the length of the array
            run_length = min(length, n_entries)
            if run_length > best_length:
                best_start, best_length = position % n_entries, run_length
        position += length

    return best_start, best_length


def tensor_second_invariant(tensor: Expr, regularisation: float = 0.0) -> Expr:
    """Evaluates the second invariant of a tensor, bounded away from zero.

    Args:
      tensor:
        The tensor whose second invariant is taken
      regularisation:
        A value in the units of the invariant that floors the result, so that a rheology
        dividing by it never divides by zero

    Returns:
      The square root of the sum of half the double contraction of the tensor with
      itself and the square of `regularisation`
    """
    return fd.sqrt(fd.inner(tensor, tensor) / 2.0 + regularisation**2.0)
