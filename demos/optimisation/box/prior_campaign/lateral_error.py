"""The lateral error of the saved final control of finished runs (DECISIONS item 34).

Usage (Firedrake, on Gadi through gadi/lateral.pbs):
    python lateral_error.py STATE --run NAME=RUN_DIR [--run ...] --json lateral.json

``RUN_DIR`` holds ``record.json`` and ``record.h5`` (``--save-control``). The script tapes
the box problem once (window 80) and, for each run, loads the saved control, puts it on
the problem's mesh by matching the CG1 node coordinates, and computes
``InverseProblem.control_error_lateral`` and ``control_error``. The second must equal
the record's ``final_control_error`` (same control): this checks the loading. The
output is read by ``ideas_rule.py --lateral-json``.

The records before item 34 hold no lateral error per row; this gives the value at the
end of each run (the path study, the T runs, parts 3 and 4).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COORDINATE_TOLERANCE = 1e-10
E_TOLERANCE = 1e-10


def coordinate_permutation(source, target, tolerance=COORDINATE_TOLERANCE):
    """``index`` with ``source[index] == target`` row by row (node coordinates).

    Args:
        source, target: ``(n, d)`` arrays of node coordinates of two numberings of one
            mesh.

    Returns:
        integer array ``index``: the value at target node i is the value at source node
        ``index[i]``.

    Raises:
        ValueError: when the two sets of coordinates differ by more than ``tolerance``.
    """
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if source.shape != target.shape:
        raise ValueError(f"node counts differ: {source.shape} against {target.shape}")
    order_s = np.lexsort(np.round(source / tolerance).T[::-1])
    order_t = np.lexsort(np.round(target / tolerance).T[::-1])
    index = np.empty(len(target), dtype=int)
    index[order_t] = order_s
    worst = float(np.max(np.abs(source[index] - target))) if len(target) else 0.0
    if worst > tolerance:
        raise ValueError(f"node coordinates differ by {worst:.3e}")
    return index


def _coordinates(mesh):
    from firedrake import Function, SpatialCoordinate, VectorFunctionSpace
    return np.array(Function(VectorFunctionSpace(mesh, "CG", 1)).interpolate(
        SpatialCoordinate(mesh)).dat.data_ro)


def lateral_of_runs(state, runs, window=80):
    """``{name: {"lateral", "E", "E_record", "E_match"}}`` for ``{name: run dir}``."""
    sys.path.insert(0, str(HERE.parent))
    from firedrake import CheckpointFile, Function
    from pyadjoint import stop_annotating
    from problem import build_problem
    problem = build_problem(state, window=window, alpha_d=0.0, alpha_s=0.0,
                            inner_product="L2", initial_guess="observed",
                            wall_treatment="pinned")
    target = _coordinates(problem.mesh)
    out = {}
    for name, directory in runs.items():
        directory = Path(directory)
        record = json.loads((directory / "record.json").read_text())
        with stop_annotating(), CheckpointFile(str(directory / "record.h5"), "r") as f:
            mesh = f.load_mesh("firedrake_default_extruded")
            saved = f.load_function(mesh, "Control")
            index = coordinate_permutation(_coordinates(mesh), target)
            m = Function(problem.Tic.function_space())
            m.dat.data[:] = np.asarray(saved.dat.data_ro)[index]
            e = float(problem.control_error(m))
            lateral = problem.control_error_lateral(m)
        e_record = record.get("final_control_error")
        match = (e_record is not None
                 and abs(e - e_record) <= E_TOLERANCE * abs(e_record))
        out[name] = {"lateral": lateral, "E": e, "E_record": e_record, "E_match": match,
                     "record": str(directory / "record.json")}
        print(f"{name}: lateral {lateral:.6g}, E {e:.6g} (record {e_record!r}, "
              f"{'equal' if match else 'DIFFERENT'})", flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("state")
    p.add_argument("--run", action="append", default=[], metavar="NAME=RUN_DIR")
    p.add_argument("--json", required=True)
    p.add_argument("--window", type=int, default=80)
    args = p.parse_args(argv)
    runs = {}
    for text in args.run:
        name, sep, directory = text.partition("=")
        if not sep:
            p.error(f"--run needs NAME=RUN_DIR, got {text!r}")
        runs[name] = directory
    out = lateral_of_runs(args.state, runs, args.window)
    Path(args.json).write_text(json.dumps(out, indent=1))
    return 0 if all(v["E_match"] for v in out.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
