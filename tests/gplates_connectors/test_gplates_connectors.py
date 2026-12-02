"""Regression of the gplates connectors on a real plate reconstruction.

`gplates_connectors.py` runs under `doit run_case` and writes the reduced
indicator and geotherm fields of each step to a `.dat` file. This file compares
those numbers with the serial reference of the same producer in
`expected-<producer>.txt`, so the two-rank step must reproduce the serial run.

To rebuild a reference, run the serial step and copy its `.dat` file over the
reference.
"""

from pathlib import Path

import numpy as np
import pytest

from .meta import RUNS

CASE_DIR = Path(__file__).parent

# The reference is compared across machines and pyGPlates builds, whose
# reconstructions agree to about this relative precision. The absolute floor
# covers quantities that are exactly zero, such as the surface integral of a
# geotherm.
RTOL = 1e-3
ATOL = 1e-9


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
            observed[key], values, rtol=RTOL, atol=ATOL,
            err_msg=f"{step}: {key} (volume, surface, min, max)",
        )
