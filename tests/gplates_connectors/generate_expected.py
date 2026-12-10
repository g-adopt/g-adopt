"""Write expected.pkl from the serial step outputs of this case.

Run the serial steps with `doit run_case` first, then run this script. The
reference is one DataFrame indexed by producer, field and age.
"""

from pathlib import Path

import pandas as pd

from test_gplates_connectors import RUNS

CASE_DIR = Path(__file__).parent.resolve()

if __name__ == "__main__":
    frames = {
        producer: pd.read_csv(CASE_DIR / f"{step}.dat", sep=r"\s+", index_col=["field", "age"])
        for step, (producer, cores) in RUNS.items()
        if cores == 1
    }
    reference = pd.concat(frames, names=["producer"])
    # Labels as plain Python strings, so the pickle loads without pyarrow.
    reference.index = reference.index.set_levels(
        [level.astype(object) if level.dtype.kind != "i" else level
         for level in reference.index.levels]
    )
    reference.columns = reference.columns.astype(object)
    reference.to_pickle(CASE_DIR / "expected.pkl")
