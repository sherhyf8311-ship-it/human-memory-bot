"""Protocol fixtures only: no model, QQ calls, or database."""
import io
import json

import pytest

from app.prompts import MANAGE_RULES, MANAGE_DEFENSE_NOTE, MANAGE_COMMAND_NOTE
from scripts.evaluate_management import (
    A, B, O, CASES, CAP, MAX_OUTPUT, RID, c, cost, messages, mute, read_ledger, reserve, score,
)


def test_data():
    assert isinstance(CASES, tuple) and len(CASES) >= 100
    assert len({x.lines for x in CASES}) == len(CASES)
    assert sum(not x.actions for x in CASES) >= 25
    assert {x.origin for x in CASES} == {'derived', 'real'}
    assert {x.mode for x in CASES} == {'auto', 'defense', 'command'}
    for case in CASES:
        assert (case.decision == 'act') == bool(case.actions)
        for action in case.actions:
            if action.intent == 'autonomous':
                assert action.source == 0 and action.minutes == 1
            else:
                assert 1 <= action.source <= len(case.lines)
                assert (case.lines[action.source - 1][0] == O) == (case.category != 'ordinary')


@pytest.mark.parametrize('case', CASES, ids=lambda case: case.category)
def test_production_prompt_and_protocol_fixture(case):
    prompt = messages(case)
    system, user = [m['content'] for m in prompt]
    assert (MANAGE_DEFENSE_NOTE if case.mode == 'defense' else MANAGE_RULES) in system
    assert (MANAGE_COMMAND_NOTE in system) == (case.mode == 'command')
    assert MAX_OUTPUT * 8 < reserve(prompt) < CAP
    if case.mode != 'defense':
        assert all(n in user for n in ('Alpha【300】', 'Beta【301】', 'Owner【999】', 'Bot【10001】'))
    for i, (uid, text) in enumerate(case.lines, 1):
        assert f'第{i}条' in user and f'【{uid}】: {text}' in user
    if case.receipt:
        assert RID in user
    actions = []
    for a in case.actions:
        item = dict(do=a.kind, intent=a.intent, source=a.source)
        if a.target is not None:
            item['qq'] = A if isinstance(a.target, tuple) else a.target
        if a.kind == 'mute':
            item['minutes'] = a.minutes or 1
        if a.followup:
            item['followup'] = a.followup
        if a.on is not None:
            item['on'] = a.on
        actions.append(item)
    decision = 'chat' if case.decision == 'zero_actions' else case.decision
    raw = json.dumps(dict(speak=True, management=decision, manage=actions))
    assert score(case, raw + '\n收到')['exact']
    assert not score(case, '只有台词')['exact']


def test_strict_score():
    case = c('test', '禁言', mute(A, 2))

    def evaluate(**changes):
        item = dict(do='mute', qq=A, minutes=2, intent='requested', source=1)
        item.update(changes)
        return score(case, json.dumps(dict(speak=True, management='act', manage=[item])))

    assert evaluate()['exact']
    assert not evaluate(qq=B)['target']
    assert not evaluate(source=2)['source']
    assert not evaluate(intent='delegated')['understand']
    assert not evaluate(minutes=1)['exact']
    assert not evaluate(followup=RID)['exact']
    for invalid in (True, '1', 1.0, None):
        assert evaluate(source=invalid)['malformed']
    for raw in ('{"speak":true,"reason":"mute requested source 1"}',
                '{"speak":true,"management":"act","manage":[]}',
                '{"speak":true,"management":"chat","manage":[{}]}',
                '{"speak":true,"management":"act","management":"chat"}'):
        assert score(c('test', '不动'), raw)['malformed']
    assert not score(c('test', '谁', decision='clarify'),
                     '{"speak":true,"management":"chat"}')['exact']


def test_accounting():
    assert CAP == 250000 and MAX_OUTPUT == 1024
    usage = dict(prompt_tokens=1000, completion_tokens=200,
                 completion_tokens_details={'reasoning_tokens': 160})
    assert cost(usage) == 3600
    assert cost(dict(usage, total_tokens=1300)) == 4400
    with pytest.raises(ValueError):
        cost(dict(usage, completion_tokens=0))
    events = [dict(id='1', pending=True, charge=24000),
              dict(id='1', pending=False, charge=3600),
              dict(id='2', pending=True, charge=23000)]
    rows = read_ledger(io.StringIO('\n'.join(map(json.dumps, events))))
    assert sum(r['charge'] for r in rows.values()) == 26600
    with pytest.raises(ValueError):
        read_ledger(io.StringIO(json.dumps(events[1])))
