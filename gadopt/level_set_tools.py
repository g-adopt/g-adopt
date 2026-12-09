"""This module provides a set of classes and functions enabling multi-material
capabilities. Users initialise level-set fields using the `interface_thickness` and
`assign_level_set_values` functions. Given the level-set function(s), users can define
material-dependent physical properties via the `material_field` function. To evolve
level-set fields, users instantiate the `LevelSetSolver` class, choosing if they require
advection, reinitialisation, or both, and then call the `solve` method to request a
solver update. Finally, they may call the `material_entrainment` and `min_max_height`
functions to calculate useful simulation diagnostics.

"""

import operator
import re
from collections.abc import Callable
from math import prod
from typing import Any

import firedrake as fd
import numpy as np
import shapely as sl
from mpi4py import MPI
from numpy.testing import assert_allclose
from ufl.core.expr import Expr
from ufl.indexed import Indexed

from .equations import Equation
from .scalar_equation import mass_term
from .solver_options_manager import ConfigType, SolverConfigurationMixin
from .time_stepper import eSSPRKs3p3, eSSPRKs10p3
from .transport_solver import GenericTransportSolver
from .utility import (
    INFO,
    CombinedSurfaceMeasure,
    is_cartesian,
    log,
    node_coordinates,
    vertical_component,
)

__all__ = [
    "LevelSetSolver",
    "assign_level_set_values",
    "interface_thickness",
    "material_entrainment",
    "material_field",
    "material_phase_weights",
    "min_max_height",
]

# Default parameters for level-set advection
adv_params_default = {
    "time_integrator": eSSPRKs10p3,
    "bcs": {},
    "subcycles": 1,
}

# Default parameters for level-set reinitialisation
reini_params_default = {
    "timestep": 0.02,
    "time_integrator": eSSPRKs3p3,
    "steps": 1,
    "frequency": 1,
    "formulation": "parameswaran",
    "gradient": "projected",
    "gradient_floor": 1e-3,
    "flux": "upwind",
    "direction": "iterate",
    "limiter": "none",
    "diffusion": "sip",
    "penalty": 10.0,
    "ddg_beta0": 4.0,
    "ddg_beta1": 0.25,
    "quad_degree": None,
}
solver_params_default = {
    "adv": {"pc_type": "bjacobi", "sub_pc_type": "ilu"},
    # The gradient solve inverts a mass matrix, which Firedrake sends to a direct
    # solver of its own choosing unless the caller states otherwise here
    "grad": {},
    "reini": {"pc_type": "bjacobi", "sub_pc_type": "ilu"},
}


def clip(expression: Expr, lower: float = 0.0, upper: float = 1.0) -> Expr:
    """Bounds an expression between a lower and an upper value.

    A level set states the fraction of a point its phase holds, so a value outside
    [0, 1] is a numerical excursion rather than a state: the forms of this module bound
    the field before they read it.

    Args:
      expression:
        The expression to bound
      lower:
        The lower bound
      upper:
        The upper bound

    Returns:
      The expression bounded between `lower` and `upper`

    Raises:
      ValueError: The lower bound exceeds the upper one
    """
    if lower > upper:
        raise ValueError("The lower bound must not exceed the upper one")

    return fd.max_value(fd.min_value(expression, upper), lower)


def interface_thickness(
    level_set_space: fd.functionspaceimpl.WithGeometry,
    *,
    scale: float = 0.35,
    min_cell_edge_length: bool = False,
) -> fd.Function:
    """Default strategy for the thickness of the conservative-level-set profile.

    The interface thickness must not exceed the local minimum edge length to ensure
    materials remain immiscible. In practice, there exists a tradeoff between interface
    thickness and solution accuracy, for example, in terms of interface location and
    material conservation.

    UFL's `MinCellEdgeLength` can be used to recover locally the minimum edge length.
    This class, however, is not compatible with extruded meshes or meshes for which the
    polynomial degree of the coordinate function space exceeds 1. As a result, the
    default strategy implemented here is to approximate the local minimum edge length as
    the quotient of the `cell_sizes` mesh attribute and the square root of the mesh's
    geometric dimension. If dealing with a compatible mesh, `MinCellEdgeLength` can be
    used instead by providing a value of `True` for the `min_cell_edge_length` argument.
    The local minimum edge length is then multiplied by a scaling factor, with a default
    value of 0.35 that can be modified via the `scale` argument.

    **Note**: The two different formulations implemented here are not equivalent and
    will result in measurable changes for an otherwise identical simulation setup.

    Args:
      level_set_space:
        The Firedrake function space of the level-set field
      scale:
        A float to control interface thickness values relative to cell sizes
      min_cell_edge_length:
        A boolean to determine if `MinCellEdgeLength` is used

    Returns:
      A Firedrake function holding the interface thickness values
    """
    epsilon = fd.Function(level_set_space, name="Interface thickness")

    if not min_cell_edge_length:
        scale /= fd.sqrt(level_set_space.mesh().geometric_dimension)
        epsilon.interpolate(scale * level_set_space.mesh().cell_sizes)
    else:
        if level_set_space.extruded:
            raise ValueError("MinCellEdgeLength does not handle extruded meshes.")

        epsilon.interpolate(scale * fd.MinCellEdgeLength(level_set_space))

    return epsilon


def assign_level_set_values(
    level_set: fd.Function,
    epsilon: float | fd.Function,
    /,
    signed_distance: fd.Function | Expr | None = None,
    interface_geometry: str | None = None,
    *,
    interface: sl.LineString | sl.Polygon | None = None,
    interface_coordinates: list[tuple[float, float]]
    | tuple[tuple[float, float], float]
    | None = None,
    interface_callable: Callable | str | None = None,
    interface_args: tuple[Any, ...] = (),
    boundary_coordinates: list[tuple[float, float]] | None = None,
) -> None:
    """Updates level-set field given interface thickness and signed-distance function.

    Generates signed-distance function values at level-set nodes and overwrites
    level-set data according to the conservative level-set method using the provided
    interface thickness. By convention, the 1-side of the conservative level set lies
    inside the geometrical object outlined by the interface alone or extended with
    domain boundary segments (to form a closed loop).

    In the most simple case, the signed-distance function can be expressed via Firedrake
    objects, such as mesh coordinates. When this scenario is possible, providing
    `signed_distance` as the only optional argument is sufficient to populate the
    conservative level-set field.

    When the above is not possible, this function uses `Shapely` to generate a
    geometrical representation of the interface. It handles simple base scenarios for
    which the interface can be described by a plane curve, a polygonal chain (open or
    closed), or a circle. In these cases, a mathematical description of the latter
    geometrical objects is sufficient to generate the interface. For more complex
    objects, users should set up their own geometrical representation via `Shapely` and
    provide it to this function.

    Currently implemented base scenarios to generate the signed-distance function:
    - The material interface is a plane curve described by a parametric equation of the
      form `(x, y) = (x(t), y(t))`. In this case, `interface_geometry` should be `curve`
      and `interface_callable` must be provided along with any `interface_args` to
      implement the parametric equation. `interface_callable` can be a user-defined
      `Callable` or a `str` matching an implemented preset. Additionally, if the curve
      is not closed, `boundary_coordinates` must be supplied as a `list` of coordinates
      along domain boundaries to ensure the desired material gets attributed the 1-side
      of the conservative level set.
    - The material interface is a polygonal chain, and `interface_geometry` takes the
      value `polygon`. If the polygonal chain is closed, either `interface_coordinates`
      or `interface_callable` must be provided. The former is a `list` of vertex
      coordinates (first and last coordinates must match to ensure a closed chain),
      whilst the latter is a `str` matching one of the implemented presets. If the
      polygonal chain is open, `interface_coordinates` remains a `list` of vertex
      coordinates, but first and last coordinates differ, and `boundary_coordinates`
      must be supplied as a `list` of coordinates along domain boundaries to enclose the
      1-side of the conservative level set.
    - The material interface is a circle, and `interface_geometry` takes the value
      `circle`. In this case, `interface_coordinates` must be provided as a `tuple`
      holding the coordinates of the circle's centre and the circle's radius.

    Implemented interface geometry presets and associated arguments:
    | Interface |                     Arguments                      |
    | :-------- | :------------------------------------------------: |
    | line      | slope, intercept                                   |
    | cosine    | amplitude, wavelength, vertical_shift, phase_shift |
    | rectangle | ref_vertex_coords, edge_sizes                      |

    If the desired interface geometry cannot be generated using a base scenario,
    `interface_geometry` takes the value `shapely` and `interface` must be provided,
    either as a `shapely.LineString` or `shapely.Polygon`. In the former case,
    `boundary_coordinates` must also be supplied as a `list` of coordinates along domain
    boundaries to enclose the 1-side of the conservative level set.

    Args:
      level_set:
        A Firedrake function for the targeted level-set field
      epsilon:
        A float or Firedrake function representing the interface thickness
      signed_distance:
        A Firedrake function or UFL expression representing the signed-distance function
      interface_geometry:
        A string specifying the geometry to create
      interface:
        A Shapely LineString or Polygon describing the interface
      interface_coordinates:
        A sequence or an array-like with shape (N, 2) of coordinates defining the
        interface or a sequence containing a circle's centre coordinates and radius
      interface_callable:
        A callable implementing the parametric equation describing the interface or a
        string matching an implemented callable preset
      interface_args:
        A tuple of arguments provided to the interface callable
      boundary_coordinates:
        A sequence or an array-like with shape (N, 2) of coordinates along boundaries
    """

    def line(t: np.ndarray, slope: float, intercept: float) -> np.ndarray:
        """Straight line."""
        return np.column_stack((t, slope * t + intercept))

    def cosine(
        t: np.ndarray,
        amplitude: float,
        wavelength: float,
        vertical_shift: float,
        phase_shift: float = 0.0,
    ) -> np.ndarray:
        """Cosine curve with an amplitude and a vertical shift."""
        cosine = np.cos(2 * np.pi / wavelength * t + phase_shift)

        return np.column_stack((t, amplitude * cosine + vertical_shift))

    def rectangle(
        ref_vertex_coords: tuple[float, float], edge_sizes: tuple[float, float]
    ) -> list[tuple[float, float]]:
        """Material interface defined by a rectangle.

        Edges are aligned with Cartesian directions and do not overlap domain
        boundaries.

        Args:
          ref_vertex_coords:
            A tuple holding the coordinates of the lower-left vertex
          edge_sizes:
            A tuple holding the edge sizes

        Returns:
          A list of tuples representing the coordinates of the rectangle's vertices
        """
        interface_coords = [
            (ref_vertex_coords[0], ref_vertex_coords[1]),
            (ref_vertex_coords[0] + edge_sizes[0], ref_vertex_coords[1]),
            (
                ref_vertex_coords[0] + edge_sizes[0],
                ref_vertex_coords[1] + edge_sizes[1],
            ),
            (ref_vertex_coords[0], ref_vertex_coords[1] + edge_sizes[1]),
            (ref_vertex_coords[0], ref_vertex_coords[1]),
        ]

        return interface_coords

    def sgn_dist_closed_itf(
        interface: sl.Polygon, level_set: fd.Function
    ) -> list[float]:
        sl.prepare(interface)

        return [
            (1 if interface.contains(sl.Point(x, y)) else -1)
            * interface.boundary.distance(sl.Point(x, y))
            for x, y in node_coordinates(level_set).dat.data
        ]

    def sgn_dist_open_itf(
        interface: sl.LineString, enclosed_side: sl.Polygon, level_set: fd.Function
    ) -> list[float]:
        sl.prepare(enclosed_side)

        return [
            (1 if enclosed_side.intersects(sl.Point(x, y)) else -1)
            * interface.distance(sl.Point(x, y))
            for x, y in node_coordinates(level_set).dat.data
        ]

    if signed_distance is not None:
        level_set.interpolate((1 + fd.tanh(signed_distance / 2 / epsilon)) / 2)

        return
    elif interface_geometry is None:
        raise ValueError(
            "Either 'signed_distance' or 'interface_geometry' must be provided"
        )

    if interface is not None and interface_geometry != "shapely":
        raise ValueError(
            "'interface_geometry' must be 'shapely' when providing 'interface'"
        )

    callable_presets = {"cosine": cosine, "line": line, "rectangle": rectangle}
    if isinstance(interface_callable, str):
        interface_callable = callable_presets[interface_callable]

    if interface_callable is not None:
        interface_coordinates = interface_callable(*interface_args)
    elif interface_coordinates is None and interface_geometry != "shapely":
        raise ValueError(
            "Either 'interface_coordinates' or 'interface_geometry' must be provided "
            "when 'interface_geometry' is not 'shapely'"
        )

    match interface_geometry:
        case "curve":
            interface = sl.LineString(interface_coordinates)

            if interface.is_closed:
                if boundary_coordinates is not None:
                    raise ValueError(
                        "'boundary_coordinates' must be omitted when the provided "
                        "curve is closed"
                    )

                signed_distance = sgn_dist_closed_itf(sl.Polygon(interface), level_set)
            else:
                if boundary_coordinates is None:
                    raise ValueError(
                        "'boundary_coordinates' must be supplied when the provided "
                        "curve is open"
                    )

                enclosed_side = sl.Polygon(
                    np.vstack((interface_coordinates, boundary_coordinates))
                )
                signed_distance = sgn_dist_open_itf(interface, enclosed_side, level_set)
        case "polygon":
            if boundary_coordinates is None:
                interface = sl.Polygon(interface_coordinates)

                signed_distance = sgn_dist_closed_itf(interface, level_set)
            else:
                interface = sl.LineString(interface_coordinates)
                enclosed_side = sl.Polygon(
                    np.vstack((interface_coordinates, boundary_coordinates))
                )

                signed_distance = sgn_dist_open_itf(interface, enclosed_side, level_set)
        case "circle":
            if interface_callable is not None:
                raise ValueError(
                    "'interface_callable' must not be provided when "
                    "'interface_geometry' is 'circle'"
                )
            if boundary_coordinates is not None:
                raise ValueError(
                    "'boundary_coordinates' must not be provided when "
                    "'interface_geometry' is 'circle'"
                )

            centre, radius = interface_coordinates
            interface = sl.Point(centre).buffer(radius)

            signed_distance = sgn_dist_closed_itf(interface, level_set)
        case "shapely":
            if interface is None:
                raise ValueError(
                    "'interface' must be provided when 'interface_geometry' is "
                    "'shapely'"
                )

            if isinstance(interface, sl.Polygon):
                signed_distance = sgn_dist_closed_itf(interface, level_set)
            elif boundary_coordinates is None:
                raise ValueError(
                    "'boundary_coordinates' must be provided when 'interface_geometry' "
                    "is 'shapely' and `interface` is a shapely.LineString object"
                )
            else:
                enclosed_side = sl.Polygon(
                    np.vstack((interface.coords, boundary_coordinates))
                )

                signed_distance = sgn_dist_open_itf(interface, enclosed_side, level_set)
        case _:
            raise ValueError(
                "'interface_geometry' must be 'curve', 'polygon', 'circle', or "
                "'shapely'"
            )

    if isinstance(epsilon, fd.Function):
        epsilon = epsilon.dat.data

    level_set.dat.data[:] = (1 + np.tanh(np.asarray(signed_distance) / 2 / epsilon)) / 2


def _gradient_magnitude(grad: Expr, floor: float | Expr) -> tuple[Expr, Expr]:
    """Returns the magnitude of a gradient rounded over a floor, and its direction.

    The magnitude has a corner where the gradient vanishes, which is every cell the
    field saturates: a form that reads it states a derivative of `0 / 0` there, and the
    reinitialisation solve fails before its first iteration. Rounding the magnitude over
    `floor`, `sqrt(|grad|^2 + floor^2) - floor`, keeps it at zero where the gradient
    vanishes, so no term reads a source in the region the field saturates, and gives it
    a derivative of zero there. The direction, `grad / sqrt(|grad|^2 + floor^2)`, is the
    unit normal where the gradient dominates the floor and vanishes where it does not,
    which keeps a division by zero out of a flux that reads it.

    Args:
      grad:
        The gradient of the level set
      floor:
        The magnitude below which the magnitude of the gradient is rounded, in the units
        of the gradient

    Returns:
      The magnitude of the gradient, then its direction
    """
    rounded = fd.sqrt(fd.inner(grad, grad) + floor**2)

    return rounded - floor, grad / rounded


def reinitialisation_term(
    eq: Equation, trial: fd.Argument | Indexed | fd.Function
) -> fd.Form:
    """Term for the conservative level set reinitialisation equation.

    Implements terms of Equation 17 from Parameswaran and Mandal (2023) as expressed on
    the left-hand side. The balance term reads the magnitude of the level-set gradient
    rounded over `eq.gradient_floor`; the value stays that of the magnitude wherever the
    gradient dominates the floor, and the rounding states the derivative the solve needs
    where the field saturates and the magnitude has a corner.

    With `projected`, the term reads the continuous gradient field the solver refreshes
    by a mass solve before each pseudo-time step, which smooths the gradient across the
    faces of the discontinuous space in which the level set lives. With `local`, it
    reads the derivative of the iterate itself: exact within a cell, discontinuous
    across the faces, and needing no solve.

    Parameswaran, S., & Mandal, J. C. (2023).
    A stable interface-preserving reinitialization equation for conservative level set
    method.
    European Journal of Mechanics-B/Fluids, 98, 40-63.
    """
    # The gradient the balance term reads, which the solver projects onto a continuous
    # field when the caller asks for it and reads from the cell otherwise
    grad = fd.grad(trial) if eq.gradient == "local" else eq.level_set_grad
    magnitude, _ = _gradient_magnitude(grad, eq.gradient_floor)
    sharpen_term = trial * (1 - trial) * (1 - 2 * trial) * eq.test * eq.dx
    balance_term = -eq.epsilon * (1 - 2 * trial) * magnitude * eq.test * eq.dx

    return sharpen_term + balance_term


def _average_along_normal(field: Expr, normal: Expr) -> Expr:
    """Averages a field's component along one normal over the cells a face joins.

    A discontinuous field states its derivative cell by cell, so averaging the component
    of a flux along the normal needs the same normal on both sides of the face. UFL
    restricts an unrestricted `FacetNormal` to each side as it restricts the term, so
    `avg(dot(flux, n))` states `(flux . n+ + flux . n-)/2`: the two outward normals
    oppose, a smooth field states the same component on both sides, and the average
    cancels. The consistency term of an interior penalty then vanishes in silence, and
    what remains is the penalty alone, which is not consistent and not dissipative on a
    mesh whose facets are not aligned with the axes.

    Args:
      field:
        The field or flux whose component along the normal is averaged, tensor or vector
        in the spaces of the cells
      normal:
        The facet normal, which this function restricts itself

    Returns:
      The average of the component, stated with the normal of the first cell
    """
    return 0.5 * (fd.dot(field("+"), normal("+")) + fd.dot(field("-"), normal("+")))


def conservative_reinitialisation_term(
    eq: Equation, trial: fd.Argument | Indexed | fd.Function
) -> fd.Form:
    """Term for the stabilised conservative level set reinitialisation equation.

    Implements Equations 19 and 21 of Shervani-Tabar and Vasilyev (2018) as one
    conservation law. The paper states a compressive flux `psi (1 - psi) m` and a
    diffusion `epsilon ((m . grad(psi)) m + (1 - |m|^2) grad(psi))`; `m` is parallel to
    the gradient, so the brackets sum to `grad(psi)` and the equation reads

    `d psi / d tau + div(psi (1 - psi) m - epsilon grad(psi)) = 0`,

    whose stationary profile in one dimension is the `(1 + tanh(x / 2 epsilon)) / 2`
    that `assign_level_set_values` prescribes. This term integrates that flux by parts
    within each cell, states the compressive part with a numerical flux across the
    interior facets and the diffusive part with a symmetric interior penalty, and lets
    no flux through the boundary, where the field is saturated. Every face then states
    one flux that the two cells sharing it read with opposite signs, so the integral of
    the level set moves only by what the boundary admits, whatever the cell holds.

    The compressive flux reads the unit direction of the gradient, rounded over
    `gradient_floor` where the gradient vanishes. The paper's filtered `m` is not
    carried: it cancels between the two diffusion fluxes of their Eq. 21, so what it
    states is a damping of the compression, and measurements over the circle, the
    square, and the vortex state that damping to widen the interface in every one of
    them.

    The numerical flux of the compressive part is `eq.flux`. `upwind` reads the speed
    and the state the direction flows from, both from the cell it flows from; `central`
    averages the two states, which is the flux Melvin and Mandal (2025) state for their
    finite volume cells; `averaged` reads the state of the upwind cell at the speed the
    two share, which smooths a face where the gradient reverses; `rusanov` averages the
    two states and adds half the jump, weighted by the larger of the two speeds, as
    diffusion.

    The diffusive part of the flux is `eq.diffusion`. `sip` states it with the
    symmetric interior penalty, whose `eq.penalty`, scaled by `epsilon / h`, is large
    enough to keep the flux single valued across the face and small enough to leave the
    pseudo-step the explicit integrator takes. `ddg` states the direct flux of Liu and
    Yan: it averages the normal derivative as the symmetric one does, and replaces the
    penalty and the symmetry term with two jumps, the field scaled by `eq.ddg_beta0 / h`
    and its second normal derivative scaled by `eq.ddg_beta1 h`, which a polynomial of
    degree two states within a cell and a polynomial of degree one states as zero, so
    the direct flux states nothing below degree two.

    Chen, Huang and Yan (2021) state `beta_0 >= 3 / 2 - 4 beta_1` with `beta_1` between
    `1 / 8` and `1 / 4` for a quadratic to keep the maximum principle. The flux reads
    each jump in the sense that absorbs it, so that the two corrections reduce the
    average they accompany. Read the other way round, they grow the jump rather than
    absorb it, and every pair of constants overflows within a few sweeps: with `beta_0`
    2 and `beta_1` 1 / 8 the circle reaches a range of [-8.2, 7.0] over twenty sweeps of
    a fixed pseudo-time, where the sense stated here holds [-0.06, 1.02].

    Chen, Z., Huang, H., & Yan, J. (2021).
    Third order maximum-principle-satisfying direct discontinuous Galerkin methods for
    time dependent convection diffusion equations on unstructured triangular meshes.
    Journal of Scientific Computing, 87(2), 45.

    **Note**: The interior facet integral is available on simplex and tensor-product
    cells alike in UFL, but TSFC cannot integrate it over the tensor-product cells of
    an extruded mesh, so the formulation is unavailable there.

    Shervani-Tabar, N., & Vasilyev, O. V. (2018).
    Stabilized conservative level set method.
    Journal of Computational Physics, 375, 1033-1044.

    Args:
      eq:
        The equation the term belongs to
      trial:
        The level-set iterate the term states

    Returns:
      The reinitialisation term on the left-hand side of the equation
    """
    n = eq.n
    # The gradient of the cell itself: this formulation states its flux across the faces
    # the cell shares, so it reads what the cell holds rather than a projection of it
    grad = fd.grad(trial)
    if eq.direction == "frozen":
        # The direction the sweep started from, which states the compressive flux as a
        # field the iterate only scales
        direction = eq.frozen_direction
    else:
        _, direction = _gradient_magnitude(grad, eq.gradient_floor)

    # The flux sharpens where the field sits between zero and one and would invert
    # outside it, which advection alone can reach, so the flux reads a bounded field
    bounded = clip(trial)
    compressive = bounded * (1.0 - bounded) * direction
    flux = compressive - eq.epsilon * grad

    volume = -fd.inner(flux, fd.grad(eq.test)) * eq.dx

    if eq.flux == "upwind":
        velocity = _average_along_normal(direction, n)
        numerical = fd.conditional(
            velocity > 0,
            fd.dot(compressive("+"), n("+")),
            fd.dot(compressive("-"), n("+")),
        )
    elif eq.flux == "central":
        numerical = _average_along_normal(compressive, n)
    elif eq.flux == "averaged":
        velocity = _average_along_normal(direction, n)
        numerical = fd.conditional(
            velocity > 0,
            bounded("+") * (1.0 - bounded("+")) * velocity,
            bounded("-") * (1.0 - bounded("-")) * velocity,
        )
    else:
        speed = fd.max_value(
            abs(fd.dot(direction("+"), n("+"))),
            abs(fd.dot(direction("-"), n("+"))),
        )
        numerical = _average_along_normal(compressive, n) - 0.5 * speed * fd.jump(trial)

    thickness = fd.avg(eq.epsilon)
    # The length a cell states across the face, taken as twice its volume over the area
    # of its facets, and combined over the two cells as their harmonic mean. The
    # diameter of the cell, which `CellSize` states, is the length of its longest
    # direction: an adapted mesh states thin cells beside thick ones, and a sliver has a
    # diameter the size of its neighbour while its volume is orders of magnitude below
    # it, which leaves the penalty too weak to hold the flux single valued and overflows
    # within a few sweeps
    across = 2.0 * fd.CellVolume(eq.mesh) / fd.FacetArea(eq.mesh)
    plus, minus = across("+"), across("-")
    spacing = 2.0 * plus * minus / (plus + minus)
    if eq.diffusion == "ddg":
        # The direct flux of Liu and Yan: the normal derivative, averaged over the
        # face, reduced by two corrections that carry the sign the dissipation requires,
        # one scaling the jump of the field by the length the two cells the face joins
        # state together, and one the jump of its second normal derivative, which a
        # quadratic states within a cell and a linear polynomial states as zero
        hessian = fd.grad(fd.grad(trial))
        n_plus, n_minus = n("+"), n("-")
        second = fd.dot(fd.dot(hessian("+"), n_plus), n_plus) - fd.dot(
            fd.dot(hessian("-"), n_minus), n_minus
        )
        corrections = (
            eq.ddg_beta0 / spacing * fd.jump(trial) + eq.ddg_beta1 * spacing * second
        )
        averaged = _average_along_normal(grad, n)

        return (
            volume
            + (numerical - thickness * (averaged - corrections))
            * fd.jump(eq.test)
            * fd.dS
        )

    facet = (
        (numerical - thickness * _average_along_normal(grad, n)) * fd.jump(eq.test)
        - thickness * _average_along_normal(fd.grad(eq.test), n) * fd.jump(trial)
        + eq.penalty * thickness / spacing * fd.jump(trial) * fd.jump(eq.test)
    ) * fd.dS

    return volume + facet


class LevelSetSolver(SolverConfigurationMixin):
    """Solver for the conservative level-set approach.

    Advects and reinitialises a level-set field.

    Attributes:
      solution:
        The Firedrake function holding level-set values
      solution_grad:
        The Firedrake function holding level-set gradient values
      solution_space:
        The Firedrake function space where the level set lives
      mesh:
        The Firedrake mesh representing the numerical domain
      advection:
        A boolean specifying whether advection is set up
      reinitialisation:
        A boolean specifying whether reinitialisation is set up
      adv_kwargs:
        A dictionary holding the parameters used to set up advection
      reini_kwargs:
        A dictionary holding the parameters used to set up reinitialisation
      adv_solver:
        A G-ADOPT GenericTransportSolver tackling advection
      gradient_solver:
        A Firedrake LinearVariationalSolver to calculate the level-set gradient
      reini_integrator:
        A G-ADOPT time integrator tackling reinitialisation
      step:
        An integer representing the number of advection steps already made
    """

    def __init__(
        self,
        level_set: fd.Function,
        /,
        *,
        adv_kwargs: dict[str, Any] | None = None,
        reini_kwargs: dict[str, Any] | None = None,
        solver_parameters_extra: ConfigType | None = None,
    ) -> None:
        """Initialises the solver instance.

        Valid keys for `adv_kwargs`:
        |    Argument     | Required |                   Description                   |
        | :-------------- | :------: | :---------------------------------------------: |
        | u               | True     | Velocity field (`Function`)                     |
        | timestep        | True     | Integration time step (`Constant`)              |
        | time_integrator | False    | Time integrator (class in `time_stepper.py`)    |
        | bcs             | False    | Boundary conditions (`dict`, G-ADOPT API)       |
        | solver_params   | False    | Solver parameters (`dict`, PETSc API)           |
        | subcycles       | False    | Advection iterations in one time step (`int`)   |

        Valid keys for `reini_kwargs`:
        |    Argument     | Required |                   Description                   |
        | :-------------- | :------: | :---------------------------------------------: |
        | epsilon         | True     | Interface thickness (`float` or `Function`)     |
        | timestep        | False    | Integration step in pseudo-time (`float`)       |
        | time_integrator | False    | Time integrator (class in `time_stepper.py`)    |
        | solver_params   | False    | Solver parameters (`dict`, PETSc API)           |
        | steps           | False    | Pseudo-time integration steps (`int`)           |
        | frequency       | False    | Advection steps before reinitialisation (`int`) |
        | formulation     | False    | Equation: `parameswaran` or `scls_dg`           |
        | gradient        | False    | Gradient it reads: `projected` or `local`       |
        | gradient_floor  | False    | Gradient floor: fraction of `1 / epsilon`       |
        | flux            | False    | Numerical flux (see the note below)             |
        | direction       | False    | Compressive direction: `iterate` or `frozen`    |
        | limiter         | False    | Bound the field: `none` or `scaling`            |
        | diffusion       | False    | Diffusive flux: `sip` or `ddg`                  |
        | ddg_beta0       | False    | Jump weight of the direct flux (`float`)        |
        | ddg_beta1       | False    | Curvature weight of the direct flux (`float`)   |
        | penalty         | False    | Interior penalty of `scls_dg` (`float`)         |
        | quad_degree     | False    | Quadrature degree of the forms (`int`)          |

        Note:
          The `scls_dg` equation is stiffer than the `parameswaran` one: its compressive
          and diffusive fluxes scale with the inverse interface thickness, so a
          pseudo-time step expressed in the units of the domain diverges. When the
          caller states no `timestep`, `scls_dg` therefore takes the smaller of two
          steps: the pseudo-time of `0.05 epsilon`, which the formulation integrates per
          call, and the step of `h^2 / (8 kappa epsilon)` that the explicit diffusion of
          the smallest cell of the mesh admits. A uniform mesh lets that be the first,
          while an adapted mesh, whose cells beside the interface are as thin as the
          interface, states the second, and the step it states is the one an explicit
          scheme can take. `steps` then defaults to the number of steps that pseudo-time
          takes, so the pseudo-time integrated is the same on any mesh, at the cost of
          the sweeps. `parameswaran` keeps the default of 0.02 and the single step.
          `scls_dg` states its flux across the faces of the cell, which the `local`
          gradient supplies cell by cell, so its `gradient` is `local`, and it is
          unavailable on extruded meshes, whose tensor-product cells admit no interior
          facet integral. Its `flux` states the numerical flux of the compressive part,
          `upwind` by default, with `central`, `averaged`, and `rusanov` beside it, all
          three of which diffuse far less and hold a resolved interface far better, at
          the cost of oscillation where the interface is thinner than the mesh. Its
          `direction` states whether the compressive flux reads the iterate, `iterate`,
          or the field the step started from, `frozen`, which makes the flux linear in
          the iterate of that step, and its `limiter` states whether the Zhang-Shu
          scaling limiter bounds to [0, 1] the field each stage states, `scaling`, both
          the transported field and the result of every pseudo-step, or leaves them as
          the stages state them, `none`. Its `diffusion` states whether the diffusive
          flux is the symmetric interior penalty, `sip`, or the direct flux of Liu and
          Yan, `ddg`, whose constants are `ddg_beta0` and `ddg_beta1` and which needs a
          level set of degree two or more. The interior penalty answers to the
          pseudo-step as well as to the diffusion: `penalty` 100 diverges unless the
          step falls a few times below the default, and `penalty` 1 leaves the diffusive
          flux double valued. Every option reads the level set on a discontinuous space
          of any degree: the fluxes state the gradient of the cell, and the limiter
          bounds the values the nodes of that space hold.

        Args:
          level_set:
            The Firedrake function holding the level-set field
          adv_kwargs:
            A dictionary with parameters used to set up advection
          reini_kwargs:
            A dictionary with parameters used to set up reinitialisation
          solver_parameters_extra:
            A dictionary of solver parameters added on top of the defaults, keyed by
            `adv`, `grad`, or `reini`
        """
        self.solution = level_set
        self.solution_old = fd.Function(self.solution)
        self.solution_space = level_set.function_space()
        self.mesh = self.solution.ufl_domain()
        self.advection = False
        self.reinitialisation = False
        self.frozen_direction = None
        # Whether the pseudo-step and the steps are the defaults of the formulation,
        # which every mesh states again rather than the mesh of construction alone
        self.refresh_step = False
        self.refresh_steps = False

        solver_extra = {}
        if isinstance(adv_kwargs, dict):
            if not all(param in adv_kwargs for param in ["u", "timestep"]):
                raise KeyError("'u' and 'timestep' must be present in 'adv_kwargs'")

            self.advection = True
            self.adv_kwargs = adv_params_default | adv_kwargs
            solver_extra["adv"] = adv_kwargs.get("solver_params", {})

        if isinstance(reini_kwargs, dict):
            if "epsilon" not in reini_kwargs:
                raise KeyError("'epsilon' must be present in 'reini_kwargs'")

            self.reinitialisation = True
            self.reini_kwargs = reini_params_default | reini_kwargs
            solver_extra["reini"] = reini_kwargs.get("solver_params", {})
            # The values each option takes, checked before the combination of them is
            choices = {
                "formulation": ("parameswaran", "scls_dg"),
                "gradient": ("projected", "local"),
                "direction": ("iterate", "frozen"),
                "limiter": ("none", "scaling"),
                "flux": ("upwind", "central", "averaged", "rusanov"),
                "diffusion": ("sip", "ddg"),
            }
            for option, allowed in choices.items():
                stated = self.reini_kwargs[option]
                if stated not in allowed:
                    raise ValueError(
                        f"'{option}' must be one of {allowed}, not '{stated}'"
                    )
            if self.reini_kwargs["formulation"] == "scls_dg":
                if self.solution_space.extruded:
                    # Its facet terms are interior facet integrals, which TSFC cannot
                    # integrate over the tensor-product cells an extruded mesh holds
                    raise ValueError(
                        "The 'scls_dg' formulation is unavailable on extruded meshes"
                    )
                if self.reini_kwargs["diffusion"] == "ddg" and self.degree() < 2:
                    # The flux of the direct formulation corrects the average of the
                    # normal derivative with the jump of the second one, which a linear
                    # polynomial states as zero and which its flux then lacks
                    raise ValueError(
                        "The 'ddg' diffusion needs a level set of degree two or more"
                    )
                if self.reini_kwargs["gradient"] != "local":
                    # A flux stated across the faces reads the direction of the cell,
                    # and a projection of it states a direction no cell holds
                    raise ValueError(
                        "The 'scls_dg' formulation reads 'local' gradients only"
                    )
            self.refresh_step = (
                self.reini_kwargs["formulation"] == "scls_dg"
                and "timestep" not in reini_kwargs
            )
            self.refresh_steps = self.refresh_step and "steps" not in reini_kwargs
            if self.refresh_step:
                self.set_default_pseudo_step()

        if not any([self.advection, self.reinitialisation]):
            raise ValueError("Advection or reinitialisation must be initialised")

        # The gradient solver reads its parameters from the configuration, so the
        # configuration is complete before it is built
        self.add_to_solver_config(solver_params_default)
        self.add_to_solver_config(solver_extra)
        self.add_to_solver_config(solver_parameters_extra)
        self.set_gradient_solver()
        self.register_update_callback(self.set_up_solvers)
        self.set_up_solvers()

    def degree(self) -> int:
        """Returns the polynomial degree of the level-set space."""
        degree = self.solution_space.ufl_element().degree()

        return degree if isinstance(degree, int) else max(degree)

    def set_default_pseudo_step(self) -> None:
        """States the pseudo-step of `scls_dg`, and the steps that cover a call.

        The compressive and diffusive fluxes of the equation scale with the inverse
        interface thickness, so a pseudo-time step stated in the units of the domain
        diverges: the step follows the thickness, and 0.05 is the largest fraction of it
        over which the band of a circle holds its width in the tests. The diffusion
        bounds the step far more tightly the smaller the cell, since an explicit step
        for it admits `h^2 / (8 kappa epsilon)` for the constant `kappa` of the inverse
        inequality a polynomial of this degree states. The `h` of that bound is the
        width of a cell rather than its diameter, which is what `mesh.cell_sizes` holds
        and what this step read before: the diameter overstates the width by the square
        root of the geometric dimension on the right triangles of a structured mesh, and
        by more on a sliver, so the bound it stated sat above the admissible one and a
        band of `epsilon = h` overflowed within ten calls of the benchmarks, which are
        the runs the flux form is wanted for. `interface_thickness` divides the same
        diameter by the same factor to state a minimum edge length.

        A step at that bound is not enough either. `kappa` is stated at twice the value
        the inequality alone carries, because a step at the bound leaves the band with
        an undershoot of a few thousandths in the tests, where half of it holds the band
        to rounding. The step is the smaller of the bound and the `0.05 epsilon` of
        pseudo-time the formulation integrates per call, and `steps` the number of them
        that covers it, so a mesh refined under the interface costs sweeps in
        proportion: `14.4 (epsilon / h)^2` of them at degree one, and
        `28.8 (epsilon / h)^2` at degree two.

        The mesh states both, so an adaptation states them again: the step follows the
        cells the solve runs on rather than the cells it started from.
        """
        thickness = self.reini_kwargs["epsilon"]
        if isinstance(thickness, fd.Function):
            thickness = self.mesh.comm.allreduce(thickness.dat.data.min(), MPI.MIN)
        thickness = float(thickness)
        total = 0.05 * thickness
        # The width of a cell, which the diameter overstates: `interface_thickness`
        # divides it by the same factor to state a minimum edge length
        aspect = np.sqrt(self.mesh.geometric_dimension)
        smallest = self.mesh.comm.allreduce(
            (self.mesh.cell_sizes.dat.data_ro / aspect).min(), MPI.MIN
        )
        # The constant of the inverse inequality a polynomial of this degree states,
        # doubled for the margin the explicit step needs inside it
        kappa = 6.0 * (self.degree() + 1) * (self.degree() + 2)
        self.reini_kwargs["timestep"] = min(
            total, smallest**2 / (8.0 * kappa * thickness)
        )
        if self.refresh_steps:
            self.reini_kwargs["steps"] = max(
                1, int(np.ceil(total / self.reini_kwargs["timestep"]))
            )

    def set_gradient_solver(self) -> None:
        """Constructs a solver to determine the level-set gradient.

        The weak form is derived through integration by parts and includes a term
        accounting for boundary flux. The solve inverts a mass matrix, which the `grad`
        key of the configuration decides how to factorise, since Firedrake otherwise
        sends it to the direct solver it defaults to.
        """
        grad_name = "Level-set gradient"
        if number_match := re.search(r"\s#\d+$", self.solution.name()):
            grad_name += number_match.group()

        grad_space_degree = self.degree()
        gradient_space = fd.VectorFunctionSpace(self.mesh, "CG", grad_space_degree)
        self.solution_grad = fd.Function(gradient_space, name=grad_name)

        quad_degree = 2 * grad_space_degree + 1
        dx = fd.dx(degree=quad_degree)
        if gradient_space.extruded:
            ds = CombinedSurfaceMeasure(domain=self.mesh, degree=quad_degree)
        else:
            ds = fd.ds(degree=quad_degree)

        test = fd.TestFunction(gradient_space)
        trial = fd.TrialFunction(gradient_space)

        bilinear_form = fd.inner(test, trial) * dx
        ibp_element = -self.solution * fd.div(test) * dx
        ibp_boundary = self.solution * fd.dot(test, fd.FacetNormal(self.mesh)) * ds
        linear_form = ibp_element + ibp_boundary

        problem = fd.LinearVariationalProblem(
            bilinear_form, linear_form, self.solution_grad
        )
        self.gradient_solver = fd.LinearVariationalSolver(
            problem, solver_parameters=self.solver_parameters["grad"]
        )

    def set_up_solvers(self) -> None:
        """Sets up time integrators for advection and reinitialisation as required."""
        if self.reinitialisation and self.refresh_step:
            # An adaptation states a mesh of another cell size, and the step follows it
            self.set_default_pseudo_step()

        if self.advection:
            self.adv_solver = GenericTransportSolver(
                ["advection", "mass"],
                self.solution,
                self.adv_kwargs["timestep"] / self.adv_kwargs["subcycles"],
                self.adv_kwargs["time_integrator"],
                solution_old=self.solution_old,
                eq_attrs={"u": self.adv_kwargs["u"]},
                bcs=self.adv_kwargs["bcs"],
                solver_parameters=self.solver_parameters["adv"],
            )

        if self.reinitialisation and self.reini_kwargs["formulation"] == "scls_dg":
            self.frozen_direction = fd.Function(
                fd.VectorFunctionSpace(self.mesh, "DG", self.degree()),
                name="Compressive direction",
            )

        if self.reinitialisation:
            formulations = {
                "parameswaran": reinitialisation_term,
                "scls_dg": conservative_reinitialisation_term,
            }
            # The floor states the gradient magnitude below which the length the terms
            # read is rounded, as a fraction of the interface gradient
            self.gradient_floor = (
                self.reini_kwargs["gradient_floor"] / self.reini_kwargs["epsilon"]
            )
            reinitialisation_equation = Equation(
                fd.TestFunction(self.solution_space),
                self.solution_space,
                quad_degree=self.reini_kwargs["quad_degree"],
                residual_terms=[
                    mass_term,
                    formulations[self.reini_kwargs["formulation"]],
                ],
                eq_attrs={
                    "level_set_grad": self.solution_grad,
                    "epsilon": self.reini_kwargs["epsilon"],
                    "gradient": self.reini_kwargs["gradient"],
                    "gradient_floor": self.gradient_floor,
                    **(
                        {
                            "flux": self.reini_kwargs["flux"],
                            "direction": self.reini_kwargs["direction"],
                            "frozen_direction": self.frozen_direction,
                            "diffusion": self.reini_kwargs["diffusion"],
                            "penalty": self.reini_kwargs["penalty"],
                            "ddg_beta0": self.reini_kwargs["ddg_beta0"],
                            "ddg_beta1": self.reini_kwargs["ddg_beta1"],
                        }
                        if self.reini_kwargs["formulation"] == "scls_dg"
                        else {}
                    ),
                },
            )

            self.reini_integrator = self.reini_kwargs["time_integrator"](
                reinitialisation_equation,
                self.solution,
                self.reini_kwargs["timestep"],
                solution_old=self.solution_old,
                solver_parameters=self.solver_parameters["reini"],
            )

        if self.bounded():
            # The integral of each basis function over its cell and the volume of that
            # cell, which the limiter divides to reach the mean of a cell's polynomial
            self.cell_weights = fd.assemble(
                fd.TestFunction(self.solution_space) * fd.dx
            ).dat.data_ro
            self.cell_volumes = fd.assemble(
                fd.TestFunction(fd.FunctionSpace(self.mesh, "DG", 0)) * fd.dx
            ).dat.data_ro

        self.step = 0

    def update_gradient(self) -> None:
        """Calls the gradient solver to update the level-set gradient."""
        self.gradient_solver.solve()

    def update_direction(self) -> None:
        """States the compressive direction from the current level set.

        The direction the flux of the next step reads, evaluated once rather than at
        every stage of that step: it rounds the local gradient over the floor, exactly
        as the term states it when it reads the iterate.
        """
        _, direction = _gradient_magnitude(fd.grad(self.solution), self.gradient_floor)

        self.frozen_direction.interpolate(direction)

    def bounded(self) -> bool:
        """States whether the field is bounded after every stage that changes it."""
        return self.reinitialisation and self.reini_kwargs["limiter"] == "scaling"

    def limit_solution(self) -> None:
        """Bounds the level set to [0, 1] without moving the mean of a cell.

        The scaling limiter of Zhang and Shu: where a cell's polynomial leaves [0, 1],
        its deviation from the cell mean is scaled by the largest factor that keeps it
        inside, which leaves the mean where it was and the field within the bounds. A
        mean that has itself left [0, 1], which a stage the limiter did not see can
        leave, is the one case the scale cannot repair: the field then holds that mean
        rather than the bounds, since moving it would move the integral the level set
        states.

        The extrema the scale reads are those of the polynomial at the nodes of its
        space, which a discontinuous Lagrange space places at a point of the cell each:
        the vertices at degree one, the vertices and the edge midpoints at degree two.
        Zhang and Shu state that a quadratic staying inside the bounds at those six
        points stays inside them over the triangle, and a cubic reaches its extrema
        between them, where this reads no value.

        The mean is the integral of the polynomial over the cell divided by the volume
        of the cell, which the dofs state through the integrals of their own basis
        functions: at degree two the vertex functions integrate to zero and the edge
        ones to a third of the cell each, so their arithmetic mean is not the mean of
        the polynomial.

        The whole scheme bounds the field over its stages, which the time integrator
        does not expose, so this bounds the step instead: the field the next step starts
        from holds no excursion, whatever the stages of the step it just took held.
        """
        nodes = self.solution_space.cell_node_map().values
        data = self.solution.dat.data
        cells = data[nodes]
        integral = np.einsum("ij,ij->i", cells, self.cell_weights[nodes])
        mean = integral / self.cell_volumes
        upper = cells.max(axis=1) - mean
        lower = mean - cells.min(axis=1)
        scale = np.ones_like(mean)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.minimum(
                scale, np.where(upper > 0.0, (1.0 - mean) / upper, np.inf)
            )
            scale = np.minimum(scale, np.where(lower > 0.0, mean / lower, np.inf))
        scale = np.clip(scale, 0.0, 1.0)
        data[nodes] = mean[:, None] + scale[:, None] * (cells - mean[:, None])

    def reinitialise(self) -> None:
        """Performs reinitialisation steps.

        Note:
            The gradient of the level-set function is updated between reinitialisation
            steps by explicitly calling `update_gradient()` before each advance, and so
            is the compressive direction, which follows the field each step starts from.
        """
        for _ in range(self.reini_kwargs["steps"]):
            # The projected gradient follows the current solution, while the local one
            # is the derivative of the iterate the step states
            if self.reini_kwargs["gradient"] == "projected":
                self.update_gradient()
            if (
                self.reini_kwargs["formulation"] == "scls_dg"
                and self.reini_kwargs["direction"] == "frozen"
            ):
                # The compressive flux of this step is linear in the iterate it states,
                # which leaves the direction a field the step starts from rather than
                # the field the call started from: a call that takes several steps
                # states one direction each, since the field the last of them reads is
                # not the field the first of them sharpened
                self.update_direction()
            # Advance one reinitialisation step
            self.reini_integrator.advance()
            if self.bounded():
                self.limit_solution()

    def solve(
        self,
        disable_advection: bool = False,
        disable_reinitialisation: bool = False,
    ) -> None:
        """Updates the level-set function by means of advection and reinitialisation.

        Args:
          disable_advection:
            A boolean to disable the advection solve.
          disable_reinitialisation:
            A boolean to disable the reinitialisation solve.

        Note:
            The solve names the level set in the log, at the level `GADOPT_LOGLEVEL`
            enables, since neither the advection nor the reinitialisation solver prints
            anything of its own: the name states which field a run was evolving when
            something interrupts it.
        """
        # Absent from the solvers below, the name is the only trace of this stage
        log(self.solution.name(), level=INFO)

        apply_reinitialisation = self.reinitialisation and not disable_reinitialisation

        if self.advection and not disable_advection:
            for _ in range(self.adv_kwargs["subcycles"]):
                self.adv_solver.solve()
                self.step += 1
                if self.bounded():
                    # The transport states a polynomial whose nodes need not sit inside
                    # the bounds, and the reinitialisation that follows starts from what
                    # it states, so the limiter bounds this stage as well
                    self.limit_solution()

                if (
                    apply_reinitialisation
                    and self.step % self.reini_kwargs["frequency"] == 0
                ):
                    self.reinitialise()

        elif apply_reinitialisation and self.step % self.reini_kwargs["frequency"] == 0:
            self.reinitialise()


def material_phase_weights(level_set: list[fd.Function]) -> list[Expr]:
    """Evaluates the weight each phase holds of a point, the background first.

    A level set encloses its material: a field reads one well inside its phase, zero
    everywhere else, and one half at the interface that bounds it. Away from an
    interface the fields therefore sum to one inside an enclosed phase and to zero
    inside the background; at an interface between two enclosed phases, where the two
    fields read one half each, the sum is again one; at an interface between an enclosed
    phase and the background, where a single field reads one half, it is one half; and
    at a junction of `n` enclosed materials it is `n / 2`. The part of a point the
    enclosed phases leave, `max(0, 1 - sum)`, states the background in all of those
    configurations except at an interface where at least three materials meet, one of
    them the background. The phases are rescaled where the sum exceeds one, which leaves
    the weights summing to one wherever they are read.

    An interface where at least three materials meet, one of them the background, is the
    one configuration the level sets do not resolve: two fields read one half and the
    rest zero, which is the same as at an interface between two enclosed phases, so no
    rule that reads the fields alone can tell the two apart. Around such a junction,
    over the few interface thicknesses in which the fields meeting there are partway to
    their saturated values, the background is under-attributed: the rule gives it its
    share of a point outside that neighbourhood and less inside it, down to zero at the
    junction itself. Integrated over a disc thirty interface thicknesses wide around a
    symmetric triple junction, it gives the background 0.305 of the disc against the
    0.333 the background holds, where the product of the complements gives 0.320 but
    leaves 0.021 along a shared interface the background does not touch, and
    `1 - max(field)` gives 0.335 but leaves 0.029 there. Exactness would need a level
    set for the background as well, which would enter the same rule with the same
    weight as the other phases.

    Args:
      level_set:
        The level-set fields, one per enclosed material phase

    Returns:
      The weight of the background phase, then the weight of each phase in the order of
      `level_set`
    """
    clipped = [clip(field) for field in level_set]
    claimed = sum(clipped)

    background = fd.max_value(1.0 - claimed, 0.0)
    others = [share / fd.max_value(claimed, 1.0) for share in clipped]

    return [background] + others


def _sharp_step(gap: Expr, *, algebraic: bool) -> Expr:
    """States whether the gap between two weights is positive.

    The conditional form reads the sign of the gap directly. Both branches are constants
    as far as the level sets are concerned, so the derivative of a form built on the
    result holds no argument at all, and pyadjoint raises `IndexError` when it contracts
    that derivative with an adjoint solution. The algebraic form states the same
    indicator through `|gap|`, which differentiates to a vanishing expression rather
    than to none, so a tape survives it; both read zero at every point but the
    interface, where the level sets tie and the phase choice is arbitrary. The algebraic
    form divides by zero where the gap vanishes, so the guard returns zero there, which
    selects the phase stated later, as the conditional does.

    Args:
      gap:
        The difference between the weight under test and the largest weight after it
      algebraic:
        A boolean stating whether the result must survive an adjoint tape

    Returns:
      One where the gap is positive, zero elsewhere
    """
    if not algebraic:
        return fd.conditional(gap > 0, 1.0, 0.0)

    heaviside = (gap + abs(gap)) / (2 * gap)
    guard = abs(gap) > 1e-12

    return fd.conditional(guard, heaviside, 0.0)


def _sharp_field(
    field_values: list[float | Expr], weights: list[Expr], *, algebraic: bool = False
) -> Expr:
    """Selects the phase that holds most of a point.

    The phase holding the largest weight is the one whose value the point takes, and the
    background phase competes on the same weights: a point two fields have reached four
    tenths of is mostly enclosed material, while one whose fields have not left zero is
    entirely background. A phase that ties with another keeps the value of the phase
    stated later, as the chain of conditionals this replaces did.

    A phase weight is its clipped field scaled by `1 / max(1, sum)`, a factor common to
    every phase and positive, so comparing weights among themselves selects what
    comparing the clipped fields selects. Comparing a phase with the background does
    need the weights, since the background holds `max(0, 1 - sum)` of the point, which
    no single field states.

    Args:
      field_values:
        The value of each phase, the background phase first
      weights:
        The weight of each phase, from `material_phase_weights`
      algebraic:
        A boolean stating whether the comparison is stated through `_sharp_step` in its
        algebraic form, which an adjoint tape survives

    Returns:
      The value of the phase that holds most of the point
    """
    selected = field_values[0]
    largest = weights[0]
    for value, weight in zip(reversed(field_values[1:]), reversed(weights[1:])):
        step = _sharp_step(weight - largest, algebraic=algebraic)
        selected = step * value + (1 - step) * selected
        largest = fd.max_value(weight, largest)

    return selected


def _smooth_field(
    field_values: list[float | Expr], weights: list[Expr], sharpness: float
) -> Expr:
    """Blends the phases through an exponential of their weights.

    A phase holds the share `exp(kappa * weight) / sum(exp(kappa * weight))`, which is
    the blend of the phases by their weights that `arithmetic` states, amplified so that
    the phase holding the largest weight takes the point: where two weights differ by
    `delta`, their shares differ by `exp(kappa * delta)`. The selection is the one
    `sharp` makes, spread over the band in which the weights are within about
    `1 / kappa` of each other, a small fraction of an interface thickness. The band is
    smooth, where `sharp` is not, and it carries the derivative with which an
    optimisation moves the interface.

    Args:
      field_values:
        The value of each phase, the background phase first
      weights:
        The weight of each phase, from `material_phase_weights`
      sharpness:
        How quickly a phase overtakes the others, in inverse weight

    Returns:
      The value of the phase that holds most of the point, blended with the others where
      their weights are close
    """
    amplified = [fd.exp(sharpness * weight) for weight in weights]
    total = sum(amplified)

    return sum(value * term for value, term in zip(field_values, amplified)) / total


def material_field(
    level_set: fd.Function | list[fd.Function],
    field_values: list[float],
    interface: str,
    *,
    sharpness: float = 20.0,
) -> Expr:
    """Generates UFL algebra describing a physical property across the domain.

    Ordering of `field_values` must be consistent with `level_set`: the first element
    holds the value of the background phase, which no level set encloses, and the others
    follow the level sets in order, so that the last element holds the value on the
    1-side of the last level-set function.

    Every interface draws its weights from `material_phase_weights`, which states what
    the level sets say about a point and the one configuration they do not resolve. The
    weighted interfaces, `arithmetic`, `geometric`, and `harmonic`, blend the values by
    those weights. The sharp interfaces select the phase that holds the largest weight,
    the background competing on equal terms, and they state that selection in three
    ways. `sharp` states it as a conditional, the cheapest of the three.
    `sharp_adjoint` states it through the algebraic Heaviside `(gap + |gap|) / 2 / gap`,
    whose derivative is a vanishing expression rather than none, so that a solve whose
    coefficient is the resulting field records a block an adjoint tape can process; the
    two agree in value to round-off. `sharp_smooth` blends the phases by the exponential
    of their weights, so that the phase holding the largest weight takes the point
    everywhere but the band in which the weights are within about `1 / sharpness` of
    each other.

    **Note**: An adjoint workflow distinguishes the three. `sharp` stops one, since the
    derivative of the conditional holds no argument and pyadjoint raises `IndexError`
    when a solve reads the field as a coefficient. `sharp_adjoint` lets one run, but the
    expression its selection differentiates to vanishes everywhere, so the sensitivity
    it reports to the level sets is zero and a gradient-based optimisation reads no
    direction in which to move them. When a level-set field is a control, the material
    field must be `sharp_smooth`, whose blend varies through the interface and carries
    the sensitivity that moves it.

    Args:
      level_set:
        A Firedrake function for the level set (or a list thereof)
      field_values:
        A list of physical-property values specific to each material
      interface:
        A string specifying how property transitions between materials are calculated
      sharpness:
        A float stating how quickly `sharp_smooth` passes from one phase to the next, in
        inverse weight

    Returns:
      UFL algebra representing the physical property throughout the domain

    Raises:
      ValueError: The interface strategy is not implemented, the number of field values
        does not exceed that of the level sets by one, or `sharpness` is not positive
    """
    level_set = level_set.copy() if isinstance(level_set, list) else [level_set]

    impl_interface = [
        "sharp",
        "sharp_adjoint",
        "sharp_smooth",
        "arithmetic",
        "geometric",
        "harmonic",
    ]
    if interface not in impl_interface:
        raise ValueError(f"The interface must be one of {impl_interface}")
    if len(field_values) != len(level_set) + 1:
        raise ValueError(
            "'field_values' must hold one more value than 'level_set' holds fields"
        )

    weights = material_phase_weights(level_set)

    match interface:
        case "arithmetic":
            return sum(value * weight for value, weight in zip(field_values, weights))
        case "geometric":
            return prod(value**weight for value, weight in zip(field_values, weights))
        case "harmonic":
            return 1.0 / sum(
                weight / value for value, weight in zip(field_values, weights)
            )
        case "sharp":
            return _sharp_field(field_values, weights)
        case "sharp_adjoint":
            return _sharp_field(field_values, weights, algebraic=True)
        case "sharp_smooth":
            if sharpness <= 0:
                raise ValueError("'sharpness' must be positive")

            return _smooth_field(field_values, weights, sharpness)


def material_entrainment(
    level_set: fd.Function,
    /,
    *,
    material_size: float,
    entrainment_height: float,
    side: int,
    direction: str,
    skip_material_size_check: bool = False,
) -> float:
    """Calculates the proportion of a material located above or below a given height.

    For the diagnostic calculation to be meaningful, the level-set side provided must
    spatially isolate the target material.

    **Note**: This function checks if the total volume or area occupied by the target
    material matches the `material_size` value.

    Args:
      level_set:
        A Firedrake function for the level-set field
      material_size:
        A float representing the total volume or area occupied by the target material
      entrainment_height:
        A float representing the height above which to calculate entrainment
      side:
        An integer (`0` or `1`) denoting the level-set value on the target material side
      direction:
        A string (`above` or `below`) denoting the target entrainment direction
      skip_material_size_check:
        A boolean enabling to skip the consistency check of the material volume or area

    Returns:
      A float corresponding to the material fraction above or below the target height

    Raises:
      AssertionError: Material volume or area notably different from `material_size`
    """
    match side:
        case 0:
            material_check = operator.le
        case 1:
            material_check = operator.ge
        case _:
            raise ValueError("'side' must be 0 or 1")

    match direction:
        case "above":
            region_check = operator.ge
        case "below":
            region_check = operator.le
        case _:
            raise ValueError("'direction' must be 'above' or 'below'")

    material = fd.conditional(material_check(level_set, 0.5), 1, 0)
    if not skip_material_size_check:
        assert_allclose(
            fd.assemble(material * fd.dx),
            material_size,
            rtol=5e-2,
            err_msg="Material volume or area notably different from 'material_size'",
        )

    gravity_direction_coord = vertical_component(node_coordinates(level_set))
    target_region = region_check(gravity_direction_coord, entrainment_height)
    is_entrained = fd.conditional(target_region, material, 0)

    return fd.assemble(is_entrained * fd.dx) / material_size


def min_max_height(
    level_set: fd.Function, epsilon: float | fd.Function, *, side: int, mode: str
) -> float:
    """Calculates the maximum or minimum height of a material interface.

    Args:
      level_set:
        A Firedrake function for the level set field
      epsilon:
        A float or Firedrake function denoting the thickness of the material interface
      side:
        An integer (`0` or `1`) denoting the level-set value on the target material side
      mode:
        A string (`"min"` or `"max"`) specifying which extremum height is sought

    Returns:
      A float corresponding to the material interface extremum height
    """
    match side:
        case 0:
            comparison = operator.le
        case 1:
            comparison = operator.ge
        case _:
            raise ValueError("'side' must be 0 or 1")

    match mode:
        case "min":
            extremum = np.min
            ls_arg_extremum = np.argmax
            irrelevant_data = np.inf
            mpi_comparison = MPI.MIN
        case "max":
            extremum = np.max
            ls_arg_extremum = np.argmin
            irrelevant_data = -np.inf
            mpi_comparison = MPI.MAX
        case _:
            raise ValueError("'mode' must be 'min' or 'max'")

    if not is_cartesian(level_set.ufl_domain()):
        raise ValueError("Only Cartesian meshes are currently supported")

    coords = node_coordinates(level_set)

    coords_data = coords.dat.data_ro
    ls_data = level_set.dat.data_ro.clip(1e-6, 1.0 - 1e-6)
    if isinstance(epsilon, float):
        eps_data = epsilon * np.ones_like(ls_data)
    else:
        eps_data = epsilon.dat.data_ro

    mask_ls = comparison(ls_data, 0.5)
    if mask_ls.any():
        coords_inside = coords_data[mask_ls, -1]
        ind_coords_inside = np.flatnonzero(coords_inside == extremum(coords_inside))

        if ind_coords_inside.size == 1:
            ind_inside = ind_coords_inside.item()
        else:
            ind_min_ls_inside = ls_arg_extremum(ls_data[mask_ls][ind_coords_inside])
            ind_inside = ind_coords_inside[ind_min_ls_inside]

        height_inside = coords_inside[ind_inside]

        hor_coords = coords_data[mask_ls, :-1][ind_inside]
        hor_dist_vec = coords_data[~mask_ls, :-1] - hor_coords
        hor_dist = np.sqrt(np.sum(hor_dist_vec**2, axis=1))

        mask_hor_coords = hor_dist < eps_data[~mask_ls]

        if mask_hor_coords.any():
            ind_outside = abs(
                coords_data[~mask_ls, -1][mask_hor_coords] - height_inside
            ).argmin()
            height_outside = coords_data[~mask_ls, -1][mask_hor_coords][ind_outside]

            ls_inside = ls_data[mask_ls][ind_inside]
            eps_inside = eps_data[mask_ls][ind_inside]
            sdls_inside = eps_inside * np.log(ls_inside / (1.0 - ls_inside))

            ls_outside = ls_data[~mask_ls][mask_hor_coords][ind_outside]
            eps_outside = eps_data[~mask_ls][mask_hor_coords][ind_outside]
            sdls_outside = eps_outside * np.log(ls_outside / (1.0 - ls_outside))

            sdls_dist = sdls_outside / (sdls_outside - sdls_inside)
            height = sdls_dist * height_inside + (1.0 - sdls_dist) * height_outside
        else:
            height = height_inside
    else:
        height = irrelevant_data

    height_global = level_set.comm.allreduce(height, mpi_comparison)

    return height_global


reinitialisation_term.required_attrs = {
    "epsilon",
    "level_set_grad",
    "gradient",
    "gradient_floor",
}
reinitialisation_term.optional_attrs = set()
conservative_reinitialisation_term.required_attrs = {
    "epsilon",
    "gradient_floor",
    "flux",
    "direction",
    "frozen_direction",
    "diffusion",
    "penalty",
    "ddg_beta0",
    "ddg_beta1",
}
# The term states its flux across the faces of the cell, so it reads the gradient of
# that cell, and it accepts the projection the reaction form builds without reading it
conservative_reinitialisation_term.optional_attrs = {"gradient", "level_set_grad"}
