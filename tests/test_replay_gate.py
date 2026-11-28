from dataclasses import replace

import pytest

from cinemaready.show_handoffs.contracts import MeasureIssue
from cinemaready.show_handoffs.service import load_samples, read_assay
from cinemaready.turnover_calendar.contracts import WindowRule
from cinemaready.turnover_calendar.service import assign_fold, build_windows
from cinemaready.slot_backcheck.contracts import Assessment
from cinemaready.cleanup_trend.contracts import Prediction
from cinemaready.replay_gate.contracts import GATE_COVERAGE, GATE_REASON
from cinemaready.replay_gate.service import gate_evidence, interruption_marks, qualify_dispatch
from cinemaready.usher_windows.service import plan_jobs, recommend
from cinemaready.usher_windows.contracts import Policy, RISK_CUTOFF
from cinemaready.pipeline import execute, open_fixture, preview


def _prediction(key='K', cohort='甲区', outcome=None, observed=True, interrupt=None, score=10.0):
    return Prediction(key, cohort, 90, score, (1.0, 0.2), (), (), outcome, observed,
                      (200.0, 60.0, 10.0, 30.0, 6.0, 20.0), interrupt)


def _check(prediction, upper=12.0):
    lower = None if upper is None else prediction.score - 2.0
    return Assessment(prediction, prediction.score, lower, upper, upper is None)


def _replay(cohort, outcomes, upper=12.0, score=10.0):
    return [_check(_prediction(f'{cohort}-{i}', cohort, outcome=value, score=score), upper=upper)
            for i, value in enumerate(outcomes)]


def test_interruption_minutes_are_parsed_as_censored_lower_bound(observation):
    record = read_assay({**observation, 'result_day': None, 'outcome': None,
                         'observed': False, 'interrupt_minutes': 12.5})
    assert record.observed is False and record.interrupt_minutes == 12.5
    assert record.outcome is None and record.result_day is None


def test_interruption_forbids_completed_outcome(observation):
    with pytest.raises(MeasureIssue, match='INTERRUPT_FORBIDS_OUTCOME'):
        read_assay({**observation, 'interrupt_minutes': 5, 'observed': False,
                    'result_day': 92, 'outcome': 9.0})
    # 中断单必须显式右截尾，不能宣称已完整观测。
    with pytest.raises(MeasureIssue, match='INTERRUPT_FORBIDS_OUTCOME'):
        read_assay({**observation, 'interrupt_minutes': 5})


def test_interruption_range_is_validated(observation):
    doc = {**observation, 'observed': False, 'result_day': None, 'outcome': None}
    with pytest.raises(MeasureIssue, match='NUMBER_RANGE'):
        read_assay({**doc, 'interrupt_minutes': 99999})
    with pytest.raises(MeasureIssue, match='NUMBER_REQUIRED'):
        read_assay({**doc, 'interrupt_minutes': True})


def test_historical_interruption_never_enters_training_or_error(observation):
    history = read_assay(observation)
    interrupted = replace(history, key='H-INT', day=30, received=31,
                          result_day=None, outcome=None, observed=False, interrupt_minutes=12.0)
    assert assign_fold(interrupted, WindowRule.standard()) == (None, 'INTERRUPTED_LOWER_BOUND')
    windows = build_windows((history, interrupted))
    assert all(getattr(row, 'interrupt_minutes', None) is None for row in windows.train)
    assert ('H-INT', 'INTERRUPTED_LOWER_BOUND') in windows.excluded


def test_live_interruption_stays_in_live_window(observation):
    live = read_assay({**observation, 'key': 'L-INT', 'day': 90, 'received': 90,
                       'result_day': None, 'outcome': None,
                       'observed': False, 'interrupt_minutes': 12.0})
    assert assign_fold(live, WindowRule.standard()) == ('live', 'OPEN_RUN')


def test_gate_passes_cohort_above_coverage():
    replay = _replay('甲区', [11.0, 11.5, 12.0])  # 3/3 within upper 12
    live = [_check(_prediction('L1', '甲区', interrupt=8.0))]
    gate = qualify_dispatch(replay, live)
    assert gate.blocked_cohorts == frozenset()
    assert gate.underestimate_keys == frozenset()
    evidence = gate_evidence(gate)[0]
    assert evidence['派工资格'] == '放行' and evidence['回放达标率'] == 1.0


def test_gate_blocks_cohort_below_85_percent():
    # 7 个实绩，只有 5 个不超上界：5/7 ≈ 0.714 < 0.85（需 ceil(.85*7)=6）。
    replay = _replay('乙区', [11.0, 11.0, 13.0, 11.0, 14.0, 11.0, 15.0])
    live = [_check(_prediction('L2', '乙区', interrupt=8.0))]
    gate = qualify_dispatch(replay, live)
    assert gate.blocked_cohorts == frozenset({'乙区'})
    assert gate_evidence(gate)[0]['原因'] == GATE_REASON


def test_gate_uses_strict_ceil_for_small_samples():
    # 6 个样本，5 个达标：5/6 ≈ .833 < .85，ceil(.85*6)=6，仍须转人工。
    replay = _replay('丙区', [11.0, 11.0, 13.0, 11.0, 11.0, 11.0])
    live = [_check(_prediction('L3', '丙区', interrupt=8.0))]
    gate = qualify_dispatch(replay, live)
    assert '丙区' in gate.blocked_cohorts
    # 20 个样本，17 个达标正好 ceil(.85*20)=17，放行。
    outcomes = [11.0] * 17 + [13.0] * 3
    gate_ok = qualify_dispatch(_replay('丁区', outcomes),
                               [_check(_prediction('L4', '丁区', interrupt=8.0))])
    assert '丁区' not in gate_ok.blocked_cohorts


def test_cohort_without_interruption_is_never_gated():
    replay = _replay('戊区', [20.0, 20.0])  # 0% 达标，但该作业区没有中断单
    live = [_check(_prediction('L5', '戊区'))]
    gate = qualify_dispatch(replay, live)
    assert gate.cohorts == () and gate.blocked_cohorts == frozenset()


def test_zero_replay_samples_blocks_interrupted_cohort():
    live = [_check(_prediction('L6', '己区', interrupt=8.0))]
    gate = qualify_dispatch([], live)
    assert '己区' in gate.blocked_cohorts
    assert gate_evidence(gate)[0]['回放达标率'] is None


def test_interruption_above_upper_is_underestimated():
    live = [_check(_prediction('L7', '庚区', interrupt=14.0), upper=12.0)]
    gate = qualify_dispatch(_replay('庚区', [11.0, 11.0]), live)
    assert gate.underestimate_keys == frozenset({'L7'})
    mark = interruption_marks(gate, live)['L7']
    assert mark['漏估'] is True and mark['中断单'] is True
    # 下限未超上界则不记漏估。
    safe = [_check(_prediction('L8', '辛区', interrupt=11.5), upper=12.0)]
    gate_safe = qualify_dispatch(_replay('辛区', [11.0]), safe)
    assert gate_safe.underestimate_keys == frozenset()


def test_pending_unfinished_excludes_interruptions():
    live = [_check(_prediction('A', '壬区')),
            _check(_prediction('B', '壬区', interrupt=5.0)),
            _check(_prediction('C', '癸区', outcome=9.0))]
    gate = qualify_dispatch(_replay('壬区', [11.0]), live)
    assert gate.pending_keys == frozenset({'A'})
    assert gate.interruption_keys == frozenset({'B'})


def test_blocked_cohort_jobs_go_manual_without_taking_stations(prediction):
    raw = replace(prediction, key='Z1', cohort='阻断区',
                  input_values=(202.5, 54.0, 13.5, 30.0, 6.5, 26.5))
    assessment = Assessment(raw, RISK_CUTOFF * 2, None, None, False)
    plan = plan_jobs([assessment], (), 12, 'balanced', blocked_cohorts=frozenset({'阻断区'}))
    job = plan.jobs[0]
    assert job.state == '人工判读' and job.reason == GATE_REASON
    assert plan.balance == plan.capacity  # 不占工位


def test_hard_pause_still_precedes_gate(prediction):
    raw = replace(prediction, key='Z2', cohort='阻断区', input_values=(248, 89, 18, 15, 5, 30))
    assessment = Assessment(raw, RISK_CUTOFF * 2, None, None, True)
    job = recommend(assessment, frozenset(), Policy.select(12, 'balanced'), frozenset({'阻断区'}))
    assert job.state == '暂停' and job.reason == 'NARROW_CLEAR_WINDOW'


def test_gate_threshold_constant_is_85_percent():
    assert GATE_COVERAGE == 0.85


def test_intake_conserves_interruption_records(observation):
    docs = [
        observation,
        {**observation, 'key': 'I-1', 'observed': False, 'result_day': None,
         'outcome': None, 'interrupt_minutes': 9.0},
        {**observation, 'key': 'I-2', 'observed': False, 'result_day': None,
         'outcome': None, 'interrupt_minutes': 9.0},
    ]
    result = load_samples(docs, 96)
    assert {entry.key for entry in result.entries} == {observation['key'], 'I-1', 'I-2'}
    assert result.source_rows == 3 and not result.issues


def test_sample_workbench_applies_interruption_gate():
    report = preview()
    gate = report['dispatch_gate']
    # 样例覆盖一个放行区（小剧场）与一个转人工区（巨幕厅）。
    assert set(gate['blocked_cohorts']) == {'巨幕厅'}
    assert set(gate['interruption_records']) == {'CH-IRP-PASS', 'CH-IRP-FAIL'}
    assert gate['underestimated'] == ['CH-IRP-FAIL']
    blocked = [row for row in report['rows'] if row['zone'] == '巨幕厅']
    assert blocked and all(row['state'] == '人工判读' for row in blocked)
    assert all(row['reason'] == GATE_REASON for row in blocked)
    # 转人工不占工位：额度仍守恒。
    used = sum(row['cost'] for row in report['rows'] if row['state'] == '已分派')
    assert used + report['metrics'][-1]['value'] == report['capacity']
    # 放行区的中断单保留中断标记但不记漏估，仍可正常进入派发/候补流程。
    passing = next(row for row in report['rows'] if row['key'] == 'CH-IRP-PASS')
    assert passing['interruption']['中断单'] is True and passing['interruption']['漏估'] is False
    failing = next(row for row in report['rows'] if row['key'] == 'CH-IRP-FAIL')
    assert failing['interruption']['漏估'] is True


def test_export_reconciles_gate_with_accepted_records_and_stations():
    report = preview()
    gate = report['dispatch_gate']
    # 工作台与导出按采信记录、放行结果和工位对账：每条中断单都能在当班行中找到。
    row_keys = {row['key'] for row in report['rows']}
    assert set(gate['interruption_records']) <= row_keys
    # 派工资格环节出现在分环节清单中。
    stage = next(section for section in report['sections'] if section['key'] == 'replay_gate')
    titles = {row.get('作业区') for row in stage['records']}
    assert {'小剧场', '巨幕厅'} <= titles
    # flow_counts 与当班行处置统计一致。
    assert sum(count for _, count in report['flow_counts']) == len(report['rows'])


def test_late_completion_cannot_rewrite_closed_replay_gate():
    fixture = open_fixture()
    base = next(row for row in fixture['records'] if 65 <= row['day'] < 83)
    late = {**base, 'key': 'CH-LATE-RECEIPT', 'received': 90, 'result_day': 84, 'outcome': 9.0}
    before = preview()
    after = execute([*fixture['records'], late], as_of=fixture['as_of'])
    # 关窗后到站的完工记录进不了回放，门槛结论与当班处置保持不变。
    assert after['dispatch_gate'] == before['dispatch_gate']
    assert after['rows'] == before['rows']
    assert after['sample_hash'] != before['sample_hash']


def test_interruption_records_are_order_independent():
    fixture = open_fixture()
    forward = execute(fixture['records'])
    backward = execute(list(reversed(fixture['records'])))
    assert forward['dispatch_gate'] == backward['dispatch_gate']
    assert forward['run_id'] == backward['run_id']


def test_censor_marker_without_interruption_still_rejected(observation):
    # 保留原有入站约束：只有中断单允许 observed=false。
    with pytest.raises(MeasureIssue, match='INVALID_CENSOR_MARKER'):
        read_assay({**observation, 'observed': False})
    with pytest.raises(MeasureIssue, match='INVALID_CENSOR_MARKER'):
        read_assay({**observation, 'observed': False, 'result_day': 92, 'outcome': 9.0})
