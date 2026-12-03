"""Regression of the gplates connectors on a real plate reconstruction.

`gplates_connectors.py` runs under `doit run_case` and writes the reduced
indicator and geotherm fields of each step to a `.dat` file. This file compares
those numbers with the serial reference of the same producer in
`expected.pkl`. It also compares the two-rank step with the serial step of the
same run, which must agree to round-off.

To rebuild the reference, run the serial steps and then `generate_expected.py`.
"""

from pathlib import Path

import pandas as pd
import pytest

from .meta import RUNS

CASE_DIR = Path(__file__).parent

# expected.pkl was made on one machine, and CI runs on another with its own
# builds of pyGPlates, gtrack and SciPy. Small differences in the reconstructed
# point positions move the volume and surface integrals, so they are compared
# with a relative tolerance. The value 1e-3 is a choice, not a measured spread.
INTEGRAL_RTOL = 1e-3

# A relative tolerance cannot pass a value of exactly zero. The geotherm is
# zero at the surface, so its surface integral is zero, and the integrals also
# get this absolute floor.
INTEGRAL_ATOL = 1e-9

# The minimum and maximum lie between 0 and 1 and are almost all exactly 0 or
# 1. The exception is the polygon geotherm minimum, 4.5e-10 at 100 Ma: it is
# one minus the largest membership, and the Gaussian average does not always
# give a membership of exactly 1. A relative tolerance on a number that small
# has no meaning, so the extrema are compared with an absolute tolerance.
EXTREMA_ATOL = 1e-5

# The two-rank and serial steps run on the same machine and receive the same
# broadcast point cloud. Only the order of the sums differs, so they must agree
# to round-off.
PARTITION_RTOL = 1e-10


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


SERIAL_STEPS = {producer: step for step, (producer, cores) in RUNS.items() if cores == 1}


@pytest.mark.parametrize(
    "step, serial_step",
    [(s, SERIAL_STEPS[p]) for s, (p, cores) in RUNS.items() if cores > 1],
)
def test_partition_matches_serial_run(step, serial_step):
    pd.testing.assert_frame_equal(
        read_results(f"{step}.dat"),
        read_results(f"{serial_step}.dat"),
        rtol=PARTITION_RTOL,
        atol=INTEGRAL_ATOL,
    )
