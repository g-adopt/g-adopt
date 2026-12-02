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


INTEGRALS = ["volume", "surface"]
EXTREMA = ["min", "max"]


def read_results(name):
    """Read a step output into a DataFrame indexed by field and age."""
    return pd.read_csv(CASE_DIR / name, sep=r"\s+", index_col=["field", "age"])


@pytest.mark.parametrize("step, producer", [(s, p) for s, (p, _) in RUNS.items()])
def test_matches_serial_reference(step, producer):
    observed = read_results(f"{step}.dat")
    expected = pd.read_pickle(CASE_DIR / "expected.pkl").loc[producer]
    pd.testing.assert_index_equal(observed.index, expected.index)
    pd.testing.assert_frame_equal(
        observed[INTEGRALS], expected[INTEGRALS], rtol=INTEGRAL_RTOL, atol=INTEGRAL_ATOL
    )
    pd.testing.assert_frame_equal(
        observed[EXTREMA], expected[EXTREMA], rtol=0.0, atol=EXTREMA_ATOL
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
