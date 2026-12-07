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

Length stages (part 5, NOTES/team/next-ideas/PLAN-5.md section 4). A run that lowers the
length L of the metric with beta = 0 in every stage ends a stage at the end of the first
iteration whose run work reaches the stage's end work, or (ROL only, ``stall_ratio``)
at the J-stall test on accepted rows. Every limit above is off (``LENGTH_LIMITS``). No
length stage is skipped. ``length_schedule`` parses the schedule, ``simulate_length``
applies the length tests to the rows of a finished run.
"""

W0 = 400.0
STAGE_WORK = 150.0
STAGE_ITERATIONS = {"tao": 3, "rol": 25}
STAGE_RTOL = 0.1
REGULARISED_STAGES = 5
# A limit that is off. None already means "the default of the kind" for ``iterations``,
# so "off" needs a value of its own; the record writes it as null (``limits_record``).
NO_LIMIT = "off"
LENGTH_LIMITS = {"w0": NO_LIMIT, "stage_work": NO_LIMIT, "iterations": NO_LIMIT,
                 "rtol": NO_LIMIT}
STALL_LAG = 5


def limits_record(limits):
    """The stage limits as the record writes them: a limit that is off becomes None
    (``null``), so that the JSON holds no ``Infinity`` and no string."""
    return {key: (None if value == NO_LIMIT else value) for key, value in limits.items()}


def is_length_schedule(schedule):
    """Whether every stage of a schedule has beta = 0: a length schedule."""
    return bool(schedule) and all(stage["beta"] == 0.0 for stage in schedule)


def stage_list(schedule, prior_L):
    """The stages that ``continuation.run_continuation`` runs.

    A beta schedule gets the stage with beta = 0 at the last L appended; a length
    schedule is taken as given (its last stage is the final one).
    """
    if is_length_schedule(schedule):
        return [dict(s) for s in schedule]
    final_length = schedule[-1]["L"] if schedule else prior_L
    return [dict(s) for s in schedule] + [{"beta": 0.0, "L": final_length}]


def length_schedule(spec):
    """The length stages of ``--length-schedule "L0:W0,L1:W1,...,Ln"``.

    Each entry but the last is ``L:end_work`` (the absolute run work at which the stage
    ends); the last entry is ``L`` alone and runs to the budget.

    Returns:
        list of ``{"beta": 0.0, "L": L, "end_work": W or None}``.

    Raises:
        ValueError: for an empty entry, an end work on the last entry or none on another,
        end works that do not increase, L < 0, or fewer than two stages.
    """
    entries = [e.strip() for e in str(spec).split(",")]
    if len(entries) < 2 or any(not e for e in entries):
        raise ValueError(f"a length schedule needs at least two entries 'L:W,...,L', got "
                         f"{spec!r}")
    stages = []
    for k, entry in enumerate(entries):
        last = k == len(entries) - 1
        length, sep, work = entry.partition(":")
        if last and sep:
            raise ValueError(f"the last entry of {spec!r} must be an L alone (it runs to "
                             "the budget)")
        if not last and not sep:
            raise ValueError(f"entry {entry!r} of {spec!r} needs an end work 'L:W'")
        length = float(length)
        if not length >= 0.0:
            raise ValueError(f"L must be >= 0, got {length!r} in {spec!r}")
        end_work = None if last else float(work)
        stages.append({"beta": 0.0, "L": length, "end_work": end_work})
    works = [s["end_work"] for s in stages[:-1]]
    if any(not w > 0.0 for w in works) or any(b <= a for a, b in zip(works, works[1:])):
        raise ValueError(f"the end works of {spec!r} must be positive and increase: {works}")
    return stages


def default_limits(kind):
    """The limits of the plan, as ``continuation.run_continuation`` takes them."""
    return {"w0": W0, "stage_work": STAGE_WORK, "rtol": STAGE_RTOL,
            "iterations": STAGE_ITERATIONS[kind]}


def kind_of(variant):
    """``"rol"`` or ``"tao"`` for an optimiser name of ``optimisers.VARIANTS``."""
    return "rol" if variant.startswith("rol") else "tao"


class StageMonitor:
    """The end test of one stage.

    Args:
        kind: ``"tao"`` or ``"rol"``.
        start_work: the work of the run when the stage starts.
        w0, stage_work, rtol, iterations: the limits; the defaults are the module values.
            ``NO_LIMIT`` turns a limit off; ``iterations=None`` takes the default of the
            kind.
        last_cost: the work of the last iteration of the run before this stage, the
            start of the prediction.
        end_work: the end work of a length stage: the stage ends at the first iteration
            whose run work reaches it. None: no such test.
        stall_ratio: the J-stall test on accepted rows (a row whose J is below the J of
            the row before): the stage ends at accepted row k when at least
            ``stall_lag`` accepted rows of the stage precede it and
            ``J_k / J_{k - stall_lag} > stall_ratio``. None: no such test.
        stall_lag: the lag of the J-stall test, counted over accepted rows.

    Attributes:
        last_cost: the work of the last iteration seen (of this stage, or the one given).
    """

    def __init__(self, kind, start_work, w0=W0, stage_work=STAGE_WORK, rtol=STAGE_RTOL,
                 iterations=None, last_cost=0.0, end_work=None, stall_ratio=None,
                 stall_lag=STALL_LAG):
        self.kind = kind
        self.start_work = float(start_work)
        self.w0 = w0
        self.stage_work = stage_work
        self.rtol = rtol
        self.max_iterations = STAGE_ITERATIONS[kind] if iterations is None else iterations
        self.gnorm0 = None
        self.last_cost = float(last_cost)
        self._previous_work = None
        self.end_work = end_work
        self.stall_ratio = stall_ratio
        self.stall_lag = int(stall_lag)
        self._previous_J = None
        self._accepted = []

    def _stalled(self, J):
        """The J-stall test after a row with objective ``J``; None when it does not fire."""
        previous, self._previous_J = self._previous_J, J
        if J is None or previous is None or not J < previous:
            return None
        self._accepted.append(J)
        k = len(self._accepted) - 1
        if self.stall_ratio is None or k < self.stall_lag:
            return None
        ratio = J / self._accepted[k - self.stall_lag]
        if ratio > self.stall_ratio:
            return (f"J stalled: J_k / J_(k-{self.stall_lag}) = {ratio:.4g} above "
                    f"{self.stall_ratio:g} at accepted row {k + 1} of the stage")
        return None

    def check(self, iteration, gnorm, work, J=None):
        """The reason why the stage ends after this iteration, or None.

        Args:
            iteration: the iteration number inside the stage; 0 is the start point.
            gnorm: the convergence measure of the optimiser at this iteration.
            work: the work of the whole run.
            J: the objective of the row, for the J-stall test.
        """
        if self.gnorm0 is None:
            self.gnorm0 = gnorm
        if iteration == 0:
            self._previous_work = work
            self._previous_J = J
            return None
        stalled = self._stalled(J)
        if self._previous_work is not None:
            self.last_cost = work - self._previous_work
        self._previous_work = work
        if self.w0 != NO_LIMIT and work + self.last_cost >= self.w0:
            return (f"work {work:.1f} plus the cost {self.last_cost:.1f} of the last "
                    f"iteration reaches W0 {self.w0:g}")
        if self.max_iterations != NO_LIMIT and iteration >= self.max_iterations:
            return f"{iteration} iterations, the stage limit of {self.kind.upper()}"
        if self.rtol != NO_LIMIT and self.gnorm0 and gnorm <= self.rtol * self.gnorm0:
            return f"convergence measure fell to {gnorm / self.gnorm0:.3g} of its start"
        if self.stage_work != NO_LIMIT and work - self.start_work >= self.stage_work:
            return f"{work - self.start_work:.1f} work units in the stage"
        if self.end_work is not None and work >= self.end_work:
            return f"work {work:.1f} reached the end work {self.end_work:g}"
        return stalled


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


def simulate_length(rows, end_works, stall_ratio=None, stall_lag=STALL_LAG):
    """The stage ends that the length tests give on the rows of a finished run.

    Each stage restarts its counts at the row where the previous one ended (the
    restart rows of a real length run are not in a fixed-L record, so the work of the
    next stage starts at that row). ``end_works`` holds the end work of every stage but
    the last.

    Returns:
        dict with ``stages`` (``start_row``, ``end_row``, ``start_work``, ``end_work``,
        ``reason`` per ended stage) and ``final_start_work`` (None when the rows end
        first).
    """
    out = []
    if not rows:
        return {"stages": out, "final_start_work": None}
    start = 0
    stage = 0

    def monitor_at(i):
        m = StageMonitor("rol", rows[i]["work"], end_work=end_works[stage],
                         stall_ratio=stall_ratio, stall_lag=stall_lag, **LENGTH_LIMITS)
        m.check(0, None, rows[i]["work"], rows[i].get("J"))
        return m
    monitor = monitor_at(0)
    for i in range(1, len(rows)):
        reason = monitor.check(i - start, None, rows[i]["work"], rows[i].get("J"))
        if reason is None:
            continue
        out.append({"start_row": start, "end_row": i, "start_work": rows[start]["work"],
                    "end_work": rows[i]["work"], "reason": reason})
        stage += 1
        start = i
        if stage == len(end_works):
            break
        monitor = monitor_at(i)
    final = rows[out[-1]["end_row"]]["work"] if len(out) == len(end_works) else None
    return {"stages": out, "final_start_work": final}
