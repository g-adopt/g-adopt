#!/usr/bin/env python3
"""Write expected.pkl from the serial step outputs of this case.

Run the serial steps with `doit run_case` first, then run this script. The
reference is one DataFrame indexed by producer, field and age.
"""

from pathlib import Path

import pandas as pd

from meta import RUNS

b = Path(__file__).parent.resolve()

if __name__ == "__main__":
    frames = {
        producer: pd.read_csv(b / f"{step}.dat", sep=r"\s+", index_col=["field", "age"])
        for step, (producer, cores) in RUNS.items()
        if cores == 1
    }
    pd.concat(frames, names=["producer"]).to_pickle(b / "expected.pkl")
