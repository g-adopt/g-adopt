import firedrake as fd
import numpy as np
import shapely as sl
from ufl.core.expr import Expr

from gadopt import (
    DiffusiveSmoothingSolver,
    assign_level_set_values,
    interface_thickness,
)

# isort: off
import parameters as prms
from utility import longest_run
# isort: on

# Number of segments per quarter circle used to discretise the slab surface. Shapely's
# default of 16 departs from a true circle by up to 0.3 km over the 250 km slab radius,
# which 128 reduces to 5 m.
QUAD_SEGS = 128
# Relative tolerance used to decide whether a polygon vertex lies on domain boundaries
BOUNDARY_TOL = 1e-8


def _continental_geotherm(depth: Expr) -> Expr:
    """Evaluates the steady-state geotherm of a radiogenic continental lithosphere.

    The crust of thickness `crust_thickness` conducts heat at `k` while generating
    radiogenic heat that decays over the length `d`. The mantle lithosphere below it is
    taken as radiogenic-free, its heat production being orders of magnitude lower.
    Temperature then solves

      k T'' = -rho_H0 exp(-z / d)                             for z < z_c,
      k T'' = 0                                               otherwise,

    subject to `T = T_surf` at the surface, `T = T_pot` at the base of the lithosphere,
    and continuity of both temperature and heat flux across the crust-mantle boundary.
    Solving gives, with `z_c` the crust thickness and `q` the constant part of the
    crustal conductive flux,

      T(z) = T_surf + (rho_H0 d^2 / k) (1 - exp(-z / d)) + q z / k   for z < z_c,
      T(z) = T(z_c) + (q + delta) (z - z_c) / k                      otherwise,

    where `delta` is the part of the gradient at the Moho that the heat production of
    the crust contributes. The gradient, and with it the conductive flux, is continuous
    there; what drops to zero as the production vanishes is the slope of the flux, that
    is `k T''`. The crust is one layer reaching to the deepest of the crustal phases, so
    the boundary between its upper and lower parts is thermally invisible. Below the
    base of the lithosphere, temperature is held at `T_pot`, and folding the constants
    leaves one `exp` per layer.

    Args:
      depth:
        The depth below the surface, in the dimensionless units of `domain_dims`

    Returns:
      The temperature in Kelvin
    """
    # The base of the crust is the deepest of `parameters.crustal_phases`. Following
    # those depths rather than the membership of `materials` keeps the thermal structure
    # of the model unchanged when the requested phases are trimmed for a test
    crust_thickness = max(
        (prms.layer_depths[phase] for phase in prms.crustal_phases), default=0.0
    )

    # Dimensional depths, then the temperature the crust generates across its own
    # thickness and the part of the Moho gradient that losing its heat production
    # contributes
    z = depth * prms.distance_scale
    z_crust = crust_thickness * prms.distance_scale
    z_base = prms.layer_depths["lithosphere"] * prms.distance_scale
    heating_scale = prms.rho_H0 * prms.d**2 / prms.k
    crust_rise = heating_scale * (1.0 - np.exp(-z_crust / prms.d))
    gradient_step = heating_scale / prms.d * np.exp(-z_crust / prms.d)

    # Gradient of the crustal geotherm that brings the base of the lithosphere to T_pot
    gradient = (
        prms.T_pot - prms.T_surf - crust_rise - gradient_step * (z_base - z_crust)
    ) / z_base

    T_crust = prms.T_surf + heating_scale * (1.0 - fd.exp(-z / prms.d)) + gradient * z
    T_mantle = (
        prms.T_surf
        + crust_rise
        + gradient * z_crust
        + (gradient + gradient_step) * (z - z_crust)
    )

    return fd.conditional(
        depth <= prms.layer_depths["lithosphere"],
        fd.conditional(depth <= crust_thickness, T_crust, T_mantle),
        prms.T_pot,
    )


def _overriding_plate_edge() -> float:
    """States where the overriding-plate phases stop, in the units of `domain_dims`.

    The crustal layers and the continental lithosphere span the trench to
    `parameters.overriding_plate_margin` short of the right boundary, and the
    continental geotherm passes to the ocean at that edge, so both read the coordinate
    from here rather than recomputing it: a thermal structure ending where the phases do
    not would state a continent of another width. Reading it checks the margin first,
    and `initial_temperature` reads it before `initial_level_sets` builds the phases, so
    a margin that leaves no room is reported before the temperature has used it.

    Returns:
      The right edge of the overriding-plate phases

    Raises:
      ValueError: `parameters.overriding_plate_margin` is negative, or leaves no room
        between the trench and the right boundary
    """
    domain_width = prms.domain_dims[0]
    if not 0.0 <= prms.overriding_plate_margin < domain_width - prms.trench_coords[0]:
        raise ValueError(
            "overriding_plate_margin must be non-negative and leave room between the "
            f"trench and the right boundary, not {prms.overriding_plate_margin!r}."
        )

    return domain_width - prms.overriding_plate_margin


def _overriding_plate_temperature(x: Expr, depth: Expr) -> Expr:
    """Evaluates the temperature of the overriding plate, continent fading into ocean.

    The continental lithosphere ends at the edge of the overriding-plate phases, which
    the background phase fills beyond, and the ocean that takes over there is a plate of
    `parameters.age_overriding` cooling from `T_surf` at the surface to `T_pot` below
    the lithosphere. Both structures state `T_surf` at the surface and `T_pot` at the
    base of the lithosphere, so the passage between them vanishes at both ends and
    states its whole contrast across the middle of the lithosphere, where the plate's
    own cooling runs up to half of `T_pot - T_surf` hotter than the geotherm, the
    radiogenic crust holding the latter cold until the base of the lithosphere takes it
    to `T_pot`. It is still a passage rather than a step: the geotherm holds to
    `parameters.overriding_plate_taper_width` of the edge and reaches the ocean at it,
    the cubic of the fraction leaving both ends of it with a vanishing slope. It sits
    inside the continent rather than in the margin beyond, so a margin narrower than the
    taper narrows the strip the background fills without sharpening the step the taper
    replaces.

    Args:
      x:
        The horizontal coordinate
      depth:
        The depth below the surface, in the units of `domain_dims`

    Returns:
      The temperature in Kelvin

    Raises:
      ValueError: `parameters.overriding_plate_taper_width` is negative, or wider than
        the continent between the trench and the edge
    """
    edge = _overriding_plate_edge()
    width = prms.overriding_plate_taper_width
    if not 0.0 <= width <= edge - prms.trench_coords[0]:
        raise ValueError(
            "overriding_plate_taper_width must be non-negative and fit inside the "
            f"continent, which spans {edge - prms.trench_coords[0]:g}, not {width:g}."
        )
    if width == 0.0 or prms.overriding_plate_margin == 0.0:
        # A vanishing width states the step the taper replaces, and a margin of zero
        # leaves no edge inside the domain for the geotherm to pass at
        return _continental_geotherm(depth)

    ocean = _half_space_cooling_model(
        prms.T_surf, prms.T_pot, depth, prms.kappa, prms.age_overriding
    )
    # The fraction of the taper the point sits at, held to its ends so that the geotherm
    # applies inside it and the ocean beyond
    fraction = fd.min_value(fd.max_value((x - (edge - width)) / width, 0.0), 1.0)
    share = fraction * fraction * (3.0 - 2.0 * fraction)

    return (1.0 - share) * _continental_geotherm(depth) + share * ocean


def _half_space_cooling_model(
    T_cold: float, T_hot: float, depth: Expr, kappa: float, age: float | Expr
) -> Expr:
    """Evaluates the half-space cooling model of a plate of a given age.

    Temperature rises from `T_cold` at the surface to `T_hot` at depth as the error
    function of the depth over the thermal diffusion length, so that a plate of zero age
    is everywhere at `T_hot`.

    Args:
      T_cold:
        The surface temperature
      T_hot:
        The temperature of the asthenosphere below the plate
      depth:
        The depth below the surface
      kappa:
        The thermal diffusivity
      age:
        The age of the plate, which may vary in space

    Returns:
      The temperature at that depth
    """
    hscm = T_cold + (T_hot - T_cold) * fd.erf(
        depth * prms.distance_scale / 2 / fd.sqrt(kappa * age * prms.time_scale)
    )

    return fd.conditional(fd.eq(age, 0.0), T_hot, hscm)


def initial_temperature(
    T: fd.Function,
    overriding_plate: str,
    smoothing_params: dict[str, float | dict] | None = None,
) -> None:
    """Initialises the temperature field of a subduction setup.

    The incoming plate follows a half-space cooling model of age `age_plate`, bent along
    the slab whose surface is the annulus of radius `ann_outer_radius` swept from the
    trench down to `slab_tip_angle`. The overriding plate follows a half-space cooling
    model of age `age_overriding` when `overriding_plate` is "ocean", and the radiogenic
    geotherm when it is "continent", that geotherm passing to a plate of
    `age_overriding` over `parameters.overriding_plate_taper_width` at the edge of the
    crustal and lithospheric phases, which lies `overriding_plate_margin` short of the
    right boundary. The three regions are combined with conditions: the incoming plate
    covers everything left of the trench, while to its right the slab, where present,
    replaces the overriding plate. The result is scaled to the dimensionless units of
    `parameters.temperature_scaling`, then smoothed when `smoothing_params` is given.

    Args:
      T:
        The temperature function to initialise
      overriding_plate:
        The overriding plate, either "ocean" or "continent"
      smoothing_params:
        The keyword arguments of `DiffusiveSmoothingSolver`, applied once `T` is
        initialised when given. Its `bcs`, that is the temperature boundary conditions
        of `EnergySolver`, are relabelled after the unknown that the smoothing solver
        solves for

    Raises:
      ValueError: `overriding_plate` is neither "ocean" nor "continent"
    """
    x, y = fd.SpatialCoordinate(T.ufl_domain())
    depth = prms.domain_dims[1] - y

    hsr_plate = prms.trench_coords[0] / prms.age_plate
    dist_ann_centre = fd.sqrt(
        (x - prms.ann_centre[0]) ** 2 + (y - prms.ann_centre[1]) ** 2
    )
    slab_angle = fd.acos((prms.ann_outer_radius - depth) / dist_ann_centre)
    slab_rel_dist = prms.trench_coords[0] + dist_ann_centre * slab_angle
    slab_rel_depth = prms.ann_outer_radius - dist_ann_centre

    T_plate = _half_space_cooling_model(
        prms.T_surf, prms.T_pot, depth, prms.kappa, x / hsr_plate
    )
    T_slab = _half_space_cooling_model(
        prms.T_surf, prms.T_pot, slab_rel_depth, prms.kappa, slab_rel_dist / hsr_plate
    )
    match overriding_plate:
        case "ocean":
            hsr_overriding = (
                prms.domain_dims[0] - prms.trench_coords[0]
            ) / prms.age_overriding
            T_overriding = _half_space_cooling_model(
                prms.T_surf,
                prms.T_pot,
                depth,
                prms.kappa,
                (prms.domain_dims[0] - x) / hsr_overriding,
            )
        case "continent":
            # The continental lithosphere ends where the overriding-plate phases do:
            # the ocean of `parameters.age_overriding` takes over beyond that edge, and
            # the geotherm reaches it over `parameters.overriding_plate_taper_width`

            T_overriding = _overriding_plate_temperature(x, depth)
        case _:
            raise ValueError(
                "overriding_plate must be 'ocean' or 'continent', not "
                f"{overriding_plate!r}"
            )

    y_slab_tip = prms.ann_centre[1] + (x - prms.ann_centre[0]) / fd.tan(
        prms.slab_tip_angle
    )
    is_slab = fd.And(dist_ann_centre <= prms.ann_outer_radius, y >= y_slab_tip)
    T_not_plate = fd.conditional(is_slab, T_slab, T_overriding)
    T_global = fd.conditional(x <= prms.trench_coords[0], T_plate, T_not_plate)
    T.interpolate(prms.temperature_scaling(T_global))

    if smoothing_params is not None:
        # The smoothing solver inherits the boundary-condition handling of the generic
        # transport solver, which turns into Dirichlet conditions only the entries
        # tagged after the unknown it solves for, there named `g`. Temperature
        # conditions are tagged `T`, so they need relabelling to reach the smoother, on
        # a copy of the dictionary: the conditions of the caller keep their own tags
        smoothing_params = dict(smoothing_params)
        if bcs := smoothing_params.get("bcs"):
            smoothing_params["bcs"] = {
                boundary: {"g": values["T"]} for boundary, values in bcs.items()
            }
        DiffusiveSmoothingSolver(T, **smoothing_params).action(T)


def _on_domain_boundary(coords: np.ndarray, tolerance: float) -> np.ndarray:
    """Flags the polygon vertices located on the boundary of the domain.

    Args:
      coords:
        An array of shape (N, 2) holding the polygon vertex coordinates
      tolerance:
        Absolute distance below which a vertex is deemed to lie on the boundary

    Returns:
      A boolean array flagging the vertices located on the domain boundary
    """
    on_boundary = np.zeros(len(coords), dtype=bool)
    for axis, length in enumerate(prms.domain_dims):
        # rtol is disabled so that the tolerance remains an absolute distance
        on_boundary |= np.isclose(coords[:, axis], 0.0, atol=tolerance, rtol=0.0)
        on_boundary |= np.isclose(coords[:, axis], length, atol=tolerance, rtol=0.0)

    return on_boundary


def _shapely_interface(
    polygon: sl.Polygon,
    plate_corner_coords: tuple[float, float],
    psi: fd.Function,
    epsilon: fd.Function,
) -> None:
    """Initialises a level set from a Shapely polygon spanning a material phase.

    The polygon outline is split into the material interface, that is the portion of the
    outline that does not lie on the domain boundary and from which the signed distance
    is computed, and the remaining vertices, which close the enclosed region along the
    domain boundary. An outline that lies entirely inside the domain, which the margin
    leaves for each phase beneath the one at the surface, closes itself, and the polygon
    states the whole of it. The split is inferred from the geometry rather than from the
    vertex ordering of Shapely's rings, which depends on the operations that generated
    them. Only the exterior ring is considered, so a polygon with holes is rejected.

    Args:
      polygon:
        A Shapely polygon outlining the material phase
      plate_corner_coords:
        Coordinates of the plate corner, used to verify that the polygon is the expected
        one
      psi:
        A Firedrake function for the level-set field
      epsilon:
        A Firedrake function holding the interface thickness values

    Raises:
      ValueError: The polygon has holes, the plate corner is not a polygon vertex, the
        polygon covers the whole domain boundary, or the split does not enclose the
        original polygon
    """
    if polygon.interiors:
        raise ValueError(
            "Polygon holes are not supported, as the interface is built from the "
            "exterior ring alone."
        )

    tolerance = BOUNDARY_TOL * max(prms.domain_dims)

    # Closed ring, from which Shapely repeats the first vertex as the last one
    coords = np.asarray(polygon.exterior.coords)[:-1]
    n_vertices = len(coords)

    # The plate corner must be a polygon vertex, or the geometry is not the expected one
    on_corner = np.all(
        np.isclose(coords, plate_corner_coords, atol=tolerance, rtol=0.0), axis=1
    )
    if not on_corner.any():
        raise ValueError("Plate corner coordinates are not a polygon vertex.")

    on_boundary = _on_domain_boundary(coords, tolerance)
    if on_boundary.all():
        raise ValueError("The polygon must extend into the domain interior.")

    # A polygon segment lies on the domain boundary when both of its vertices do, so the
    # interface is the longest run of segments off the boundary and the split is cyclic
    segments_on_boundary = on_boundary & np.roll(on_boundary, -1)
    if not segments_on_boundary.any():
        # The outline touches no boundary, so it closes itself and the polygon states
        # the whole of it, which the closed-interface path reads from `contains` alone;
        # the split below would otherwise close the ring through a vertex repeated for
        # it
        assign_level_set_values(
            psi, epsilon, interface_geometry="shapely", interface=polygon
        )

        return

    start, n_interface_segments = longest_run(~segments_on_boundary)

    # Rotating the vertices so that the interface comes first turns that split into two
    # slices. The rotated ring visits every vertex once and then repeats its first one,
    # which closes it: the interface takes the vertices of its own segments, and the
    # boundary run takes those left before the repeat. A boundary run of one segment
    # leaves no vertex of its own, and the interface's first vertex, which lies on the
    # boundary, stands in for it to close the outline
    rolled = coords[(start + np.arange(n_vertices + 1)) % n_vertices]
    n_interface_vertices = n_interface_segments + 1
    interface_coords = rolled[:n_interface_vertices]
    boundary_coords = rolled[n_interface_vertices:-1]
    if not len(boundary_coords):  # The outline closes through the interface's own ends
        boundary_coords = interface_coords[:1]

    # Check the split encloses the original polygon before initialising the level set
    enclosed_side = sl.Polygon(np.vstack((interface_coords, boundary_coords)))
    if not np.isclose(enclosed_side.area, polygon.area, rtol=1e-6, atol=0.0):
        raise ValueError(
            "Interface and boundary coordinates do not enclose the original polygon."
        )

    assign_level_set_values(
        psi,
        epsilon,
        interface_geometry="shapely",
        interface=sl.LineString(interface_coords),
        boundary_coordinates=boundary_coords,
    )


def _material_geometries() -> dict[str, tuple[sl.Polygon, tuple[float, float]]]:
    """Builds the polygon and plate corner of the interface of each material phase.

    Only the phases listed in `parameters.materials` are built. Crustal layers and the
    continental lithosphere are stacked downwards from the surface, each spanning from
    the surface down to its own depth minus the phases above it, so that a phase omitted
    from `parameters.materials` is absorbed by the phase below it rather than leaving a
    gap in the material map. They extend laterally from the trench to
    `parameters.overriding_plate_margin` short of the right boundary, the background
    phase filling the strip beyond; a phase that no longer touches the domain boundary,
    such as the lower crust, then has a closed interface.

    Returns:
      A dictionary keyed by material name, holding the Shapely polygon outlining the
      phase and the coordinates of its plate corner, a vertex of the polygon that
      identifies it: where the interface meets the domain boundary and the phase begins,
      or the top right corner of a phase that lies inside the domain

    Raises:
      ValueError: a layer is not a single polygon, or `_overriding_plate_edge`, which
        states the margin this reads, leaves no room between the trench and the right
        boundary
    """
    domain_height = prms.domain_dims[1]
    trench_x, trench_y = prms.trench_coords

    ann_outer_circle = sl.Point(prms.ann_centre).buffer(
        prms.ann_outer_radius, quad_segs=QUAD_SEGS
    )
    geometries: dict[str, tuple[sl.Polygon, tuple[float, float]]] = {}

    # Surface of the incoming plate, extended along the slab down to its tip
    if "weak layer" in prms.materials:
        annulus = ann_outer_circle.difference(
            sl.Point(prms.ann_centre).buffer(
                prms.ann_outer_radius - prms.weak_layer_thickness,
                quad_segs=QUAD_SEGS,
            )
        )
        slab_tip_offset = prms.ann_outer_radius * np.tan(prms.slab_tip_angle)
        slab_tip_triangle = sl.Polygon(
            [
                (trench_x, trench_y),
                (trench_x + slab_tip_offset, trench_y),
                prms.ann_centre,
                (trench_x, trench_y),
            ]
        )
        surface_plate = sl.box(
            0.0, trench_y - prms.weak_layer_thickness, trench_x, trench_y
        )
        geometries["weak layer"] = (
            surface_plate.union(annulus.intersection(slab_tip_triangle)),
            (0.0, trench_y),
        )
    # Crustal layers and continental lithosphere, stacked downward from the surface. The
    # depths, rather than the declaration order of `layer_depths`, define the stack that
    # the loop below walks, so that a phase declared out of order cannot break it. They
    # end `overriding_plate_margin` short of the right boundary, so that below the
    # surface their right side is an interface rather than a stretch of the domain
    # boundary
    x_end = _overriding_plate_edge()
    depth_above = 0.0
    for material in sorted(
        (phase for phase in prms.layer_depths if phase in prms.materials),
        key=prms.layer_depths.get,
    ):
        polygon = sl.box(
            trench_x, domain_height - prms.layer_depths[material], x_end, domain_height
        )
        if depth_above:  # Remove the phases stacked above this one
            polygon = polygon.difference(
                sl.box(trench_x, domain_height - depth_above, x_end, domain_height)
            )
        polygon = polygon.difference(ann_outer_circle)
        if not isinstance(polygon, sl.Polygon) or polygon.is_empty:
            raise ValueError(
                f"The {material} geometry is not a single polygon "
                f"({polygon.geom_type}). Check layer_depths, overriding_plate_margin, "
                "and the annulus radius."
            )
        # The top right corner of the phase, on the right boundary when
        # `overriding_plate_margin` is zero and inside the domain otherwise
        geometries[material] = (polygon, (x_end, domain_height - depth_above))
        depth_above = prms.layer_depths[material]

    return geometries


def initial_level_sets(psi: list[fd.Function]) -> None:
    """Initialises the level-set fields from the materials requested in the parameters.

    The fields are assigned following the order of `parameters.materials`, whose first
    entry is the background phase and therefore requires no level set.

    Args:
      psi:
        The level-set fields, one per material phase excluding the background phase

    Raises:
      ValueError: A requested material has no interface construction, or the number of
        level-set fields does not match the number of requested materials
    """
    phases = prms.materials[1:]  # The first entry is the background phase
    if len(psi) != len(phases):
        raise ValueError(
            f"Expected one level-set field per requested material {list(phases)}, "
            f"received {len(psi)}."
        )
    if not psi:  # A single-material setup requires no level set
        return

    geometries = _material_geometries()
    if unknown := [material for material in phases if material not in geometries]:
        raise ValueError(
            f"No interface construction for material(s) {unknown}. Material names must "
            "match those built by `_material_geometries`, and the background phase "
            "must be listed first in `parameters.materials`."
        )

    epsilon = interface_thickness(psi[0].function_space(), min_cell_edge_length=True)
    for level_set, material in zip(psi, phases):
        polygon, plate_corner_coords = geometries[material]
        _shapely_interface(polygon, plate_corner_coords, level_set, epsilon)
