"""When a stage of a continuation run ends. Standard library only.

A continuation run (``continuation.py``) solves ``J + beta_k/2 a(m - m0, m - m0)`` in
stages of decreasing beta and ends with a stage at beta = 0. The plan is
NOTES/team/next-ideas/PLAN.md (revision 2), section 4.3; the limits come from the
review of the plan (findings 2 and 8, required changes R8 and R9) and DECISIONS item 33.

A regularised stage ends at the first of:

1. the work of the whole run plus the cost of its last iteration reaches ``W0`` (400):
   the next iteration is predicted to pass W0, so the stage at beta = 0 starts, and
   about half of the budget goes to the problem the twin is about;
2. the stage made ``STAGE_ITERATIONS`` optimiser iterations (TAO 3, ROL 25);
3. the convergence measure of the optimiser fell to ``STAGE_RTOL`` (0.1) of its value
   at the start of the stage (TAO: the Fischer-Burmeister norm; ROL: its projected
   gradient norm);
4. the stage spent ``STAGE_WORK`` (150) work units.

A regularised stage is skipped when the work at its start plus the cost of the last
iteration of the run reaches ``W0`` (the same prediction). The prediction is not a
bound: an iteration can cost more than the one before (G-L22: 69 work units, then 196),
so the stage at beta = 0 can start after W0; the result prints where it started. The
stage at beta = 0 has none of these limits; the work budget and the gradient test of
the run end it. Each test runs at the end of an optimiser iteration, so a stage can pass
the other limits by the cost of one iteration.

``simulate`` applies the same tests to the rows of a finished run, as if a stage had
restarted its counts at the row where the previous one ended. It is the check of the
rules on real curves.
"""

W0 = 400.0
STAGE_WORK = 150.0
STAGE_ITERATIONS = {"tao": 3, "rol": 25}
STAGE_RTOL = 0.1
REGULARISED_STAGES = 5


def default_limits(kind):
    """The limits of the plan, as ``continuation.run_continuation`` takes them."""
    return {"w0": W0, "stage_work": STAGE_WORK, "rtol": STAGE_RTOL,
            "iterations": STAGE_ITERATIONS[kind]}


def kind_of(variant):
    """``"rol"`` or ``"tao"`` for an optimiser name of ``optimisers.VARIANTS``."""
    return "rol" if variant.startswith("rol") else "tao"


class StageMonitor:
    """The end test of one regularised stage.

    Args:
        kind: ``"tao"`` or ``"rol"``.
        start_work: the work of the run when the stage starts.
        w0, stage_work, rtol, iterations: the limits; the defaults are the module values.
        last_cost: the work of the last iteration of the run before this stage, the
            start of the prediction.

    Attributes:
        last_cost: the work of the last iteration seen (of this stage, or the one given).
    """

    def __init__(self, kind, start_work, w0=W0, stage_work=STAGE_WORK, rtol=STAGE_RTOL,
                 iterations=None, last_cost=0.0):
        self.kind = kind
        self.start_work = float(start_work)
        self.w0 = w0
        self.stage_work = stage_work
        self.rtol = rtol
        self.max_iterations = STAGE_ITERATIONS[kind] if iterations is None else iterations
        self.gnorm0 = None
        self.last_cost = float(last_cost)
        self._previous_work = None

    def check(self, iteration, gnorm, work):
        """The reason why the stage ends after this iteration, or None.

        Args:
            iteration: the iteration number inside the stage; 0 is the start point.
            gnorm: the convergence measure of the optimiser at this iteration.
            work: the work of the whole run.
        """
        if self.gnorm0 is None:
            self.gnorm0 = gnorm
        if iteration == 0:
            self._previous_work = work
            return None
        if self._previous_work is not None:
            self.last_cost = work - self._previous_work
        self._previous_work = work
        if work + self.last_cost >= self.w0:
            return (f"work {work:.1f} plus the cost {self.last_cost:.1f} of the last "
                    f"iteration reaches W0 {self.w0:g}")
        if iteration >= self.max_iterations:
            return f"{iteration} iterations, the stage limit of {self.kind.upper()}"
        if self.gnorm0 and gnorm <= self.rtol * self.gnorm0:
            return f"convergence measure fell to {gnorm / self.gnorm0:.3g} of its start"
        if work - self.start_work >= self.stage_work:
            return f"{work - self.start_work:.1f} work units in the stage"
        return None


def skip_stage(work, last_cost=0.0, w0=W0):
    """Whether a regularised stage that would start at ``work`` is skipped: the work plus
    the cost of the last iteration of the run reaches ``w0``."""
    return work + last_cost >= w0


def skip_reason(work, last_cost, w0=W0):
    """The reason text of a skipped stage."""
    return (f"skipped: work {work:.1f} plus the cost {last_cost:.1f} of the last iteration "
            f"reaches W0 {w0:g}")


def simulate(rows, kind, gnorm_key, stages=REGULARISED_STAGES, w0=W0):
    """The stage boundaries that the rules give on the rows of a finished run.

    Args:
        rows: the iteration rows of a record, with ``work`` and ``gnorm_key``.
        kind: ``"tao"`` or ``"rol"``.
        gnorm_key: ``"tao_gnorm"`` or ``"rol_gnorm"``.
        stages: the number of regularised stages.

    Returns:
        dict with ``stages`` (one dict per regularised stage: ``start_row``,
        ``end_row``, ``start_work``, ``end_work``, ``reason``) and ``final_start_work``
        (None when the rows end first).
    """
    out = []
    start = 0
    stage = 0
    monitor = StageMonitor(kind, rows[0]["work"], w0=w0) if rows else None
    if rows:
        monitor.check(0, rows[0][gnorm_key], rows[0]["work"])
    for i in range(1, len(rows)):
        if stage >= stages:
            break
        row = rows[i]
        reason = monitor.check(i - start, row[gnorm_key], row["work"])
        if reason is None:
            continue
        out.append({"start_row": start, "end_row": i, "start_work": rows[start]["work"],
                    "end_work": row["work"], "reason": reason})
        stage += 1
        start = i
        cost = monitor.last_cost
        while stage < stages and skip_stage(row["work"], cost, w0):
            out.append({"start_row": i, "end_row": i, "start_work": row["work"],
                        "end_work": row["work"],
                        "reason": skip_reason(row["work"], cost, w0)})
            stage += 1
        monitor = StageMonitor(kind, row["work"], w0=w0, last_cost=cost)
        monitor.check(0, row[gnorm_key], row["work"])
    final = rows[out[-1]["end_row"]]["work"] if len(out) == stages else None
    return {"stages": out, "final_start_work": final}
