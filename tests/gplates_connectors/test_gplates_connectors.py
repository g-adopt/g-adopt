"""Regression of the gplates connectors on a real plate reconstruction.

`gplates_connectors.py` runs under `doit run_case` and writes the reduced
indicator and geotherm fields of each step to a `.dat` file. This file compares
those numbers with the serial reference of the same producer in
`expected-<producer>.txt`. It also compares the two-rank step with the serial
step of the same run, which must agree to round-off.

To rebuild a reference, run the serial step and copy its `.dat` file over the
reference.
"""

from pathlib import Path

import numpy as np
import pytest

from .meta import RUNS

CASE_DIR = Path(__file__).parent

# Tolerances against the reference, which another machine and pyGPlates build
# produced. The integrals use a relative tolerance, with an absolute floor for
# the surface integral of the lithosphere geotherm, which is zero. The extrema
# lie in [0, 1] and use an absolute tolerance: the polygon geotherm minimum is
# one minus the largest membership, about 4e-8, and can move by a large
# fraction of itself between builds.
INTEGRAL_RTOL = 1e-3
INTEGRAL_ATOL = 1e-9
EXTREMA_ATOL = 1e-5
# The two-rank and serial steps run on one machine, with the same source cloud
# broadcast to every rank, so only the order of the reductions differs.
PARTITION_RTOL = 1e-10


def load(name):
    """Read a results file into a dict from (field, age) to the four numbers."""
    rows = {}
    for line in (CASE_DIR / name).read_text().splitlines():
        if line.startswith("#"):
            continue
        field, age, *values = line.split()
        rows[field, int(age)] = np.array(values, dtype=float)
    return rows


@pytest.mark.parametrize("step, producer", [(s, p) for s, (p, _) in RUNS.items()])
def test_matches_serial_reference(step, producer):
    observed = load(f"{step}.dat")
    expected = load(f"expected-{producer}.txt")
    assert observed.keys() == expected.keys()
    for key, values in expected.items():
        np.testing.assert_allclose(
            observed[key][:2], values[:2], rtol=INTEGRAL_RTOL, atol=INTEGRAL_ATOL,
            err_msg=f"{step}: {key} (volume, surface)",
        )
        np.testing.assert_allclose(
            observed[key][2:], values[2:], rtol=0.0, atol=EXTREMA_ATOL,
            err_msg=f"{step}: {key} (min, max)",
        )


SERIAL_STEPS = {producer: step for step, (producer, cores) in RUNS.items() if cores == 1}


@pytest.mark.parametrize(
    "step, serial_step",
    [(s, SERIAL_STEPS[p]) for s, (p, cores) in RUNS.items() if cores > 1],
)
def test_partition_matches_serial_run(step, serial_step):
    observed = load(f"{step}.dat")
    expected = load(f"{serial_step}.dat")
    assert observed.keys() == expected.keys()
    for key, values in expected.items():
        np.testing.assert_allclose(
            observed[key], values, rtol=PARTITION_RTOL, atol=INTEGRAL_ATOL,
            err_msg=f"{step}: {key} (volume, surface, min, max)",
        )
