from collections import defaultdict
from math import ceil

from .contracts import (
    GATE_COVERAGE,
    GATE_REASON,
    UNDERESTIMATE_REASON,
    CohortReplayEvidence,
    DispatchQualification,
)


def _replay_coverage(replay_checks):
    """按作业区统计回放窗口内已成熟实绩是否落在估时上界内。

    回放窗口在开班时已经关窗；之后才到站的完工记录不会进入这里，
    因此迟到回执永远无法改写已关窗的回放结论。
    """
    totals = defaultdict(int)
    within = defaultdict(int)
    for view in replay_checks:
        outcome = view.raw.outcome
        if outcome is None or not view.raw.observed:
            continue
        totals[view.raw.cohort] += 1
        if view.upper is not None and outcome <= view.upper:
            within[view.raw.cohort] += 1
    return totals, within


def qualify_dispatch(replay_checks, live_assessments, *, threshold=GATE_COVERAGE):
    """给出各作业区的当班派工资格。

    只对“有中断单”的作业区设卡：中断时长只是完工耗时下限，
    这类作业区须证明至少 `threshold` 比例的回放实绩不超估时上界，
    否则整区转人工判读且不占工位；其余作业区照常开班派出。
    未完工场次（含中断单）都不进训练与误差，仍待证实。
    """
    totals, within = _replay_coverage(replay_checks)
    interrupted = defaultdict(list)
    for view in live_assessments:
        if getattr(view.raw, 'interrupt_minutes', None) is not None:
            interrupted[view.raw.cohort].append(view)

    cohorts = []
    blocked = set()
    underestimate = set()
    for cohort, views in sorted(interrupted.items()):
        sample_total = totals.get(cohort, 0)
        sample_within = within.get(cohort, 0)
        coverage = None if sample_total == 0 else sample_within / sample_total
        # 样本为零或达标数不足门槛都不放行；ceil 保证小样本下严格满足比例。
        qualified = sample_total > 0 and sample_within >= ceil(threshold * sample_total)
        reason = None
        if not qualified:
            reason = GATE_REASON
            blocked.add(cohort)
        for view in views:
            # 下限超过模型估时上界即记漏估；没有可用上界时无法证实，留给人工。
            if view.upper is not None and view.raw.interrupt_minutes > view.upper:
                underestimate.add(view.raw.key)
        cohorts.append(CohortReplayEvidence(cohort, sample_total, sample_within, coverage,
                                            len(views), qualified, reason))

    interruption_keys = frozenset(view.raw.key for views in interrupted.values() for view in views)
    # 其余未完工场次仍待证实：当班单没有完工实绩，不计入训练与误差。
    pending = frozenset(view.raw.key for view in live_assessments
                        if view.raw.outcome is None and view.raw.key not in interruption_keys)
    return DispatchQualification(threshold, tuple(cohorts), frozenset(blocked),
                                 interruption_keys, frozenset(underestimate), pending)


def gate_evidence(qualification):
    rows = [item.evidence() for item in qualification.cohorts]
    rows.append({'核对项': '中断单漏估', '数量': len(qualification.underestimate_keys)})
    rows.append({'核对项': '待证实未完工场次', '数量': len(qualification.pending_keys)})
    return rows


def interruption_marks(qualification, assessments):
    """把中断单的漏估标记关联到当班评估行，供工作台与导出对账。"""
    marks = {}
    for view in assessments:
        key = view.raw.key
        if key not in qualification.interruption_keys:
            continue
        marks[key] = {
            '中断单': True,
            '中断时长': view.raw.interrupt_minutes,
            '漏估': key in qualification.underestimate_keys,
            '原因码': UNDERESTIMATE_REASON if key in qualification.underestimate_keys else None,
        }
    return marks
