from dataclasses import dataclass

# 开班派工的回放门槛：作业区至少八成五回放实绩不超过模型估时上界。
GATE_COVERAGE = 0.85
GATE_REASON = 'REPLAY_COVERAGE_BELOW_85'
GATE_MEANING = '回放实绩至少八成五须不超估时上界，未达标转人工且不占工位'
UNDERESTIMATE_REASON = 'INTERRUPTION_ABOVE_UPPER_BOUND'


@dataclass(frozen=True, slots=True)
class CohortReplayEvidence:
    cohort: str
    samples: int
    within_upper: int
    coverage: float | None
    interrupted_live: int
    qualified: bool
    reason: str | None

    def evidence(self):
        return {'作业区': self.cohort, '回放实绩样本': self.samples, '不超估时上界': self.within_upper,
                '回放达标率': None if self.coverage is None else round(self.coverage, 4),
                '当班中断单': self.interrupted_live, '派工资格': '放行' if self.qualified else '转人工',
                '原因': self.reason or '—'}


@dataclass(frozen=True, slots=True)
class DispatchQualification:
    threshold: float
    cohorts: tuple[CohortReplayEvidence, ...]
    blocked_cohorts: frozenset[str]
    interruption_keys: frozenset[str]
    underestimate_keys: frozenset[str]
    pending_keys: frozenset[str]

    def is_blocked(self, cohort):
        return cohort in self.blocked_cohorts
