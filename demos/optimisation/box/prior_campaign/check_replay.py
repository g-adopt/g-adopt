"""A replay of a finished run against its old record (part 5, item P; PLAN-5.md 2.3).

Usage (standard library):
    python check_replay.py OLD.json REPLAY.json --job JOBID --out merged.json
    python check_replay.py OLD.json REPLAY.json --rows 3        (gate R1: rows 0 to 2)

DECISIONS item 38 (1) allows full replays of R-L2, N-L10, G-L22, R-I and G-TU to work 800
with the current code, for the per-row lateral error only. A replay is used only if it
holds no second outcome (REVIEW-5, revision 2, Q2; DECISIONS item 39): every iteration
row and every gradient row equals the old record bitwise in E (``control_error``), J and
the counts (``forward``, ``adjoint``, ``hessian``, ``gn_hessian``, and the iteration
number), and every Krylov solve of every iteration row has the same iteration count and
stop reason, and the replay holds the same numbers of rows. One exception
(REVIEW-IMPL-5, answer 1): when both records stopped on the work budget, the replay may
hold one iteration row more or fewer at the end, because the budget test prices the
products with each run's own measured times; it stops a run and cannot change a row
before the stop. Every iteration and gradient row that both hold must then still be
bitwise equal. Times, ``work``,
``peak_rss_kb``, the provenance and the fields that only the new code writes are not
compared.

With no difference the script writes the merged record: the old record with
``control_error_lateral`` of the replay copied into every iteration and gradient row, and
``lateral_source`` naming the replay job, the replay file, its md5 and the number of
iteration rows with a lateral value (``lateral_rows``). Verdicts keep the
old record's work and prices; the replay supplies the lateral column only. On any
difference it prints every one, writes no merged record and exits 1.

``--rows N`` compares the first N iteration rows (and the gradient rows up to the last
of them) and never writes a merged record.
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

LATERAL = "control_error_lateral"
ROW_KEYS = ("iteration", "J", "control_error", "forward", "adjoint", "hessian",
            "gn_hessian")
GRADIENT_KEYS = ("J", "control_error", "forward", "adjoint", "hessian", "gn_hessian")


def load(path):
    with open(path) as f:
        return json.load(f)


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _same(a, b):
    """Bitwise equality of two JSON values; a field absent in one row differs."""
    return type(a) is type(b) and a == b


def solves_of(row):
    return [(s.get("iterations"), s.get("reason")) for s in row.get("krylov_solves") or []]


def differences(old, replay, rows=None):
    """Every difference between the two records, as text; empty when they agree.

    Args:
        old, replay: the two records.
        rows: compare only the first ``rows`` iteration rows and the gradient rows up to
            the adjoint count of the last of them; None compares every row and needs equal
            numbers of rows.
    """
    out = []
    a, b = old.get("iterations") or [], replay.get("iterations") or []
    end_allowed = False
    if rows is None:
        end_allowed = budget_end(old, replay)
        if len(a) != len(b) and not (end_allowed and abs(len(a) - len(b)) == 1):
            out.append(f"iteration rows: {len(a)} in the old record, {len(b)} in the replay"
                       + ("" if end_allowed else " (and not both stopped on the budget)"))
    else:
        if len(a) < rows or len(b) < rows:
            out.append(f"fewer than {rows} iteration rows ({len(a)} and {len(b)})")
        a, b = a[:rows], b[:rows]
    for i, (ra, rb) in enumerate(zip(a, b)):
        for key in ROW_KEYS:
            if not _same(ra.get(key), rb.get(key)):
                out.append(f"iteration row {i}: {key} {ra.get(key)!r} against {rb.get(key)!r}")
        if solves_of(ra) != solves_of(rb):
            out.append(f"iteration row {i}: Krylov (iterations, reason) {solves_of(ra)} "
                       f"against {solves_of(rb)}")
    ga, gb = old.get("gradients") or [], replay.get("gradients") or []
    if rows is not None:
        last = min(a[-1]["adjoint"], b[-1]["adjoint"]) if a and b else 0
        ga = [g for g in ga if g["adjoint"] <= last]
        gb = [g for g in gb if g["adjoint"] <= last]
    if len(ga) != len(gb) and not (end_allowed and len(a) != len(b)):
        out.append(f"gradient rows: {len(ga)} in the old record, {len(gb)} in the replay")
    for i, (ra, rb) in enumerate(zip(ga, gb)):
        for key in GRADIENT_KEYS:
            if not _same(ra.get(key), rb.get(key)):
                out.append(f"gradient row {i}: {key} {ra.get(key)!r} against {rb.get(key)!r}")
    return out


def budget_end(old, replay):
    """Whether both records stopped on the work budget."""
    return all((r.get("stop_reason") or "").startswith("work budget of")
               for r in (old, replay))


def merged(old, replay, replay_path, job):
    """The old record with the lateral column of the replay and ``lateral_source``; an old
    row that the replay does not hold gets None."""
    out = copy.deepcopy(old)
    for table in ("iterations", "gradients"):
        sources = replay.get(table) or []
        for k, row in enumerate(out.get(table) or []):
            row[LATERAL] = sources[k].get(LATERAL) if k < len(sources) else None
    rows = out.get("iterations") or []
    out["lateral_source"] = {"job": job, "file": str(replay_path),
                             "md5": file_md5(replay_path),
                             "lateral_rows": sum(1 for r in rows if r[LATERAL] is not None),
                             "old_rows": len(rows),
                             "replay_rows": len(replay.get("iterations") or [])}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("old")
    p.add_argument("replay")
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--job", default=None, help="the PBS job id of the replay")
    p.add_argument("--out", default=None, help="the merged record")
    args = p.parse_args(argv)
    if args.rows is not None and args.out:
        p.error("--rows compares a part of the records and writes no merged record")
    if args.rows is None and not (args.out and args.job):
        p.error("a full comparison needs --job and --out")
    old, replay = load(args.old), load(args.replay)
    found = differences(old, replay, args.rows)
    compared = (f"the first {args.rows} iteration rows" if args.rows is not None
                else f"{len(old.get('iterations') or [])} iteration rows and "
                     f"{len(old.get('gradients') or [])} gradient rows")
    if found:
        print(f"DIFFERENT in {len(found)} values ({compared}):")
        for line in found:
            print(f"   {line}")
        return 1
    print(f"identical: {compared}, bitwise in E, J, the counts and the Krylov solves")
    if args.out:
        Path(args.out).write_text(json.dumps(merged(old, replay, args.replay, args.job),
                                             indent=1))
        print(f"merged record {args.out} (lateral source {args.replay}, md5 "
              f"{file_md5(args.replay)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
