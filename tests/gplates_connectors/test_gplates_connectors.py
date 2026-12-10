"""Regression of the gplates connectors on a real plate reconstruction.

`gplates_connectors.py` runs under `doit run_case` and writes the reduced
indicator and geotherm fields of each step to a `.dat` file. This file compares
those numbers with the serial reference of the same producer in
`expected.pkl`. The two-rank step is compared with the same serial reference.

To rebuild the reference, run the serial steps and then `generate_expected.py`.
"""

from pathlib import Path

import pandas as pd
import pytest

CASE_DIR = Path(__file__).parent

# Step name: (producer, cores). The test compares every step with the serial
# reference of its producer.
RUNS = {
    "lithosphere": ("lithosphere", 1),
    "polygon": ("polygon", 1),
    "lithosphere-np2": ("lithosphere", 2),
}

INTEGRAL_RTOL = 1e-6
INTEGRAL_ATOL = 1e-9

# The minimum and maximum lie between 0 and 1 and are almost all exactly 0 or
# 1. The exception is the polygon geotherm minimum, 4.5e-10 at 100 Ma: it is
# one minus the largest membership, and the Gaussian average does not always
# give a membership of exactly 1.
EXTREMA_ATOL = 1e-5


INTEGRALS = ["volume", "surface"]
EXTREMA = ["min", "max"]


def read_results(name):
    """Read a step output into a DataFrame indexed by field and age."""
    return pd.read_csv(CASE_DIR / name, sep=r"\s+", index_col=["field", "age"])


@pytest.mark.parametrize("step, producer", [(s, p) for s, (p, _) in RUNS.items()])
def test_matches_serial_reference(step, producer):
    observed = read_results(f"{step}.dat")
    expected = pd.read_pickle(CASE_DIR / "expected.pkl").loc[producer]
    # The reference labels are plain Python strings: compare their values only.
    assert list(observed.index) == list(expected.index)
    pd.testing.assert_frame_equal(
        observed[INTEGRALS], expected[INTEGRALS], rtol=INTEGRAL_RTOL,
        atol=INTEGRAL_ATOL, check_index_type=False, check_column_type=False,
    )
    pd.testing.assert_frame_equal(
        observed[EXTREMA], expected[EXTREMA], rtol=0.0, atol=EXTREMA_ATOL,
        check_index_type=False, check_column_type=False,
    )
