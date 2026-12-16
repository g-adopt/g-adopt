"""Locates the trench from a profile of the top boundary.

Both estimators take the same input: the top boundary of the mesh, sampled as pairs of
a horizontal coordinate and a field value, sorted by the coordinate. Neither touches a
simulation, so an analysis script that holds the frames of a run can locate the trench
of every frame without rebuilding the case; `SubductionDiagnostics` samples the boundary
and calls them.

They answer different questions. `level_set_outcrop` returns where the interface
between the incoming and the overriding plate reaches the surface, which the weak-layer
level set places to within the spacing of the boundary vertices, and which jumps by
tens of kilometres whenever the tongue that layer returns as is buried and re-emerges.
`convergence_peak` returns where the surface velocity falls fastest, which is the plate
boundary itself, and which follows the flow rather than the level-set profile. The two
are reported side by side because they agree in a run that is behaving and part company
when the interface, not the flow, is what moved.
"""

from itertools import pairwise

import numpy as np


def _parabola_vertex(
    left: tuple[float, float], middle: tuple[float, float], right: tuple[float, float]
) -> float:
    """Returns the peak of the parabola through three samples.

    A profile is sampled at the vertices of the boundary, so its largest sample locates
    a maximum only to the spacing of those vertices. The parabola through that sample
    and its two neighbours has a peak of its own, which sits between the vertices and
    therefore refines the answer to the curvature around the maximum.

    That peak follows from Newton's form of the polynomial through the three samples,
    `y(x) = y_0 + s_0 (x - x_0) + c (x - x_0) (x - x_1)`, whose derivative
    `y'(x) = s_0 + c (2 x - x_0 - x_1)` vanishes at `(x_0 + x_1) / 2 - s_0 / (2 c)`,
    where `s_0` is the slope between the first two samples and
    `c = (s_1 - s_0) / (x_2 - x_0)` the leading coefficient of the parabola, and
    therefore half its curvature. Only a negative one opens the parabola downwards,
    which is the one shape a maximum has.

    Args:
      left:
        The sample before the maximum
      middle:
        The sample holding the largest value
      right:
        The sample after the maximum

    Returns:
      The abscissa of the peak, or that of the middle sample where the three samples lie
      on a line, curve upwards and so hold a trough, or put the peak on or beyond either
      outer sample
    """
    (x_0, y_0), (x_1, y_1), (x_2, y_2) = left, middle, right

    slope_before = (y_1 - y_0) / (x_1 - x_0)
    slope_after = (y_2 - y_1) / (x_2 - x_1)
    # The leading coefficient of the parabola, and so half its curvature: an upward
    # one, or none at all, leaves no peak to refine
    leading = (slope_after - slope_before) / (x_2 - x_0)
    if leading >= 0.0:
        return float(x_1)

    vertex = 0.5 * (x_0 + x_1) - slope_before / (2.0 * leading)

    return float(vertex) if x_0 < vertex < x_2 else float(x_1)


def convergence_peak(profile: list[tuple[float, float]], span: float) -> float | None:
    """Locates where a boundary profile falls fastest, measured over a span.

    The fall is measured between two points of the boundary `span` apart, not between
    neighbouring samples: neighbouring vertices sit a few kilometres apart, while the
    velocity is resolved over tens of kilometres, so their difference reports the
    discretisation rather than the plate boundary. The fall is largest where the surface
    flow converges, which is the plate boundary, and `_parabola_vertex` then places the
    maximum between the vertices that bracket it, at a finer resolution than their
    spacing.

    Args:
      profile:
        Pairs of the horizontal coordinate and the value, sorted by the coordinate, and
        covering the boundary from end to end
      span:
        Distance over which the fall is measured, in the units of the coordinates

    Returns:
      The horizontal coordinate of the steepest fall, or `None` when the profile is too
      short to hold one or `span` is not positive

    Note:
      The two boundaries pin the velocity, so a fall read close to either end describes
      the boundary condition rather than the flow: the samples are taken four spans
      inside, which leaves the half span each difference reads at least three and a
      half spans from either end.
    """
    if len(profile) < 5 or span <= 0.0:
        return None

    coordinates = np.asarray([sample[0] for sample in profile])
    values = np.asarray([sample[1] for sample in profile])

    margin = 4.0 * span
    interior = (coordinates > coordinates[0] + margin) & (
        coordinates < coordinates[-1] - margin
    )
    if not interior.any():
        return None

    samples = coordinates[interior]
    # The value half a span before each sample minus the one half a span after it, over
    # the span: positive where the profile falls
    falls = (
        np.interp(samples - span / 2, coordinates, values)
        - np.interp(samples + span / 2, coordinates, values)
    ) / span

    peak = int(np.argmax(falls))
    if peak == 0 or peak == len(falls) - 1:
        # The largest fall sits at the edge of what the profile holds, where a parabola
        # would read the margin rather than the flow
        return float(samples[peak])

    return _parabola_vertex(
        (samples[peak - 1], falls[peak - 1]),
        (samples[peak], falls[peak]),
        (samples[peak + 1], falls[peak + 1]),
    )


def level_set_outcrop(profile: list[tuple[float, float]]) -> float | None:
    """Locates the outcrop of the plate interface from a weak-layer level set.

    The interface outcrops where the level set falls through 0.5 on the top boundary,
    and it does so at more than one place: the phase covers the incoming plate, so it
    crosses again in the far field, and near the trench the free surface dips below the
    band the level set states its interface in, which buries the crossing for tens of
    kilometres before the phase returns as a narrow tongue. The trench is the crossing
    that ends the longest stretch of boundary the phase holds, which identifies it at
    any time of a run without knowledge of where the trench was before.

    Args:
      profile:
        Pairs of the horizontal coordinate and the level set, sorted by the coordinate,
        and covering the boundary from end to end

    Returns:
      The horizontal coordinate of the trench, in the units of the profile, or `None`
      when the phase never leaves the top boundary

    Note:
      Samples sit at the vertices of the boundary, so the crossing is placed between two
      of them by linear interpolation of their values. It therefore moves in steps of a
      vertex spacing, and jumps by tens of kilometres when the tongue the phase returns
      as is buried and re-emerges. That wander is reported as it stands rather than
      smoothed, and `convergence_peak` locates the plate boundary independently, so a
      jump of the outcrop that the convergence does not share reports the interface
      rather than the flow.
    """
    if len(profile) < 2:
        return None

    # Walk the boundary keeping the left end of the stretch the phase currently holds,
    # and the crossing that ends the longest such stretch seen so far
    stretch_start = profile[0][0]
    longest, crossing = 0.0, None
    for (x_left, value_left), (x_right, value_right) in pairwise(profile):
        if value_left > 0.5 >= value_right:
            # The phase leaves the boundary here, which is where the interface
            # outcrops; the crossing sits where the two values put 0.5 between them
            fraction = (0.5 - value_left) / (value_right - value_left)
            ended = x_left + fraction * (x_right - x_left)
            if ended - stretch_start > longest:
                longest, crossing = ended - stretch_start, ended
        elif value_left <= 0.5 < value_right:
            # The phase returns to the boundary here, so a new stretch begins
            stretch_start = x_right

    return crossing
