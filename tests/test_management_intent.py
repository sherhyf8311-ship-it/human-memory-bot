import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.manage import GroupManager
from app.management_intent import IntentContext, TurnMessage

AUTO = 10
COMMAND = 11
MUTE = {
    "target_name": "Member3",
    "do": "mute",
    "qq": 3,
    "intent": "requested",
    "source": 1,
    "minutes": 20,
}


def turn(mid=42, group=COMMAND, now=None, **fields):
    now = now or int(time.time())
    message = {
        "number": 1,
        "user_id": 1,
        "group_id": group,
        "message_id": mid,
        "ts": now,
        "text": "试试看这个办法",
    }
    return IntentContext(group, [message | fields], now)


def roster(role="member"):
    return [
        {
            "user_id": i,
            "nickname": f"Member{i}",
            "role": "owner" if i == 9 else role if i == 3 else "member",
        }
        for i in range(1, 10)
    ]


@pytest.fixture
def manager():
    client = SimpleNamespace(
        self_id=9,
        group_manage=AsyncMock(return_value=None),
        group_member_list=AsyncMock(return_value=roster()),
    )
    settings = SimpleNamespace(
        manage_enabled=True,
        manage_group_set={AUTO},
        manage_command_group_set={COMMAND},
        owner_set={1, 2},
        admin_qq_set={8},
        manage_max_mutes_per_hour=8,
        manage_max_admin_changes_per_day=8,
        manage_max_kicks_per_day=8,
        max_message_age_seconds=60,
    )
    return GroupManager(
        settings, client, SimpleNamespace(meta_get=AsyncMock(return_value=None))
    )


async def one(manager, ctx, action=MUTE, group=COMMAND):
    return (
        await manager.run_results(
            group, [action], owner_text="禁言3二十分钟，开启全员禁言", context=ctx
        )
    )[0]


@pytest.mark.parametrize(
    "changes",
    [
        {"intent": None},
        {"intent": "owner"},
        {"source": True},
        {"source": 1.0},
        {"source": "1"},
        {"source": 0},
        {"source": -1},
        {"source": 2},
        {"followup": True},
        {"followup": ""},
        {"qq": True},
        {"minutes": False},
        {"minutes": "一分钟"},
        {"minutes": float("inf")},
    ],
)
async def test_action_schema(manager, changes):
    assert (await one(manager, turn(), MUTE | changes)).status == "refused"
    manager.client.group_manage.assert_not_awaited()


@pytest.mark.parametrize(
    "ctx",
    [
        None,
        turn(group=AUTO),
        turn(group_id=AUTO),
        turn(user_id=True),
        turn(mid=True),
        turn(number=True),
        turn(ts=939, now=1000),
        turn(ts=1001, now=1000),
        turn(user_id=3, text="主人说禁言3二十分钟"),
        IntentContext(COMMAND, (), 1000),
        IntentContext(
            COMMAND,
            (
                TurnMessage(1, 1, COMMAND, 2, 1000, ""),
                TurnMessage(1, 3, COMMAND, 1, 1000, ""),
            ),
            1000,
        ),
    ],
)
async def test_bad_provenance(manager, ctx):
    assert (await one(manager, ctx)).status == "refused"
    manager.client.group_manage.assert_not_awaited()


async def test_no_legacy_authority(manager):
    assert not await manager.run_owner_order_results(COMMAND, "开启全员禁言")
    assert not await manager.run_owner_order(COMMAND, "解除全员禁言")
    assert (
        await one(manager, turn(), {"do": "mute", "qq": 3}, AUTO)
    ).status == "refused"
    manager.client.group_manage.assert_not_awaited()


@pytest.mark.parametrize(
    "minutes,allowed", [(1, True), (5, True), (0, False), (0.5, False), (6, False)]
)
async def test_delegated(manager, minutes, allowed):
    result = await one(
        manager, turn(), MUTE | {"intent": "delegated", "minutes": minutes}
    )
    assert (result.status == "success") == allowed
    if allowed:
        assert (
            manager.client.group_manage.await_args.args[1]["duration"] == minutes * 60
        )


@pytest.mark.parametrize(
    "kind", ["kick", "unmute", "admin", "notice", "whole_ban", "approve"]
)
async def test_delegation_never_expands(manager, kind):
    assert (
        await one(manager, turn(), MUTE | {"intent": "delegated", "do": kind})
    ).status == "refused"
    manager.client.group_manage.assert_not_awaited()


@pytest.mark.parametrize(
    "who,intent,minutes",
    [
        (1, "requested", 20),
        (4, "requested", 20),
        (1, "autonomous", 20),
        (4, "autonomous", 20),
    ],
)
async def test_authenticated_scope(manager, who, intent, minutes):
    result = await one(
        manager, turn(group=AUTO, user_id=who), MUTE | {"intent": intent}, AUTO
    )
    assert result.status == "success"
    assert manager.client.group_manage.await_args.args[1]["duration"] == minutes * 60


async def test_autonomous_without_context(manager):
    assert (
        await one(manager, None, MUTE | {"intent": "autonomous", "source": 0}, AUTO)
    ).status == "success"
    assert (await one(manager, None, MUTE, AUTO)).status == "refused"
    assert manager.client.group_manage.await_count == 1


@pytest.mark.parametrize("qq", [1, 2, 8, 9])
async def test_protection(manager, qq):
    assert (
        await one(manager, turn(), MUTE | {"qq": qq, "target_name": f"Member{qq}"})
    ).reason == "protected"


@pytest.mark.parametrize("kind", ["whole_ban", "kick"])
async def test_no_owner_escalation(manager, kind):
    assert (
        await one(manager, turn(group=AUTO, user_id=4), MUTE | {"do": kind}, AUTO)
    ).status == "refused"
    manager.client.group_manage.assert_not_awaited()


@pytest.mark.parametrize(
    "intent,who,allowed",
    [("requested", 4, True), ("autonomous", 1, False), ("delegated", 1, False)],
)
async def test_notice(manager, intent, who, allowed):
    action = {"do": "notice", "source": 1, "intent": intent, "text": "今天一起去玩吧"}
    assert (
        (await one(manager, turn(group=AUTO, user_id=who), action, AUTO)).status
        == "success"
    ) == allowed


@pytest.mark.parametrize(
    "later,status",
    [(None, "unknown"), (roster(), "failed"), (roster("admin"), "success")],
)
async def test_admin_readback(manager, later, status):
    manager.client.group_member_list.side_effect = [roster(), roster(), later]
    result = await one(manager, turn(), MUTE | {"do": "admin"})
    assert result.status == status
    if status == "failed":
        assert result.reason == "qq_not_applied"
    manager.client.group_manage.assert_awaited_once()


async def test_unknown_cannot_repeat(manager):
    manager.client.group_manage.return_value = "timeout"
    first = await one(manager, turn())
    assert first.status == "unknown"
    assert (
        await one(manager, turn(43), MUTE | {"followup": first.receipt_id})
    ).status == "refused"
    assert (await one(manager, turn(44))).status == "unknown"
    manager.client.group_manage.assert_awaited_once()


async def test_concurrent_replay(manager):
    a, b = await asyncio.gather(one(manager, turn()), one(manager, turn()))
    assert a.receipt_id == b.receipt_id
    manager.client.group_manage.assert_awaited_once()


async def test_distinct_actions_same_message(manager):
    a, b, c = await manager.run_results(
        COMMAND,
        [MUTE, MUTE | {"qq": 4, "target_name": "Member4"}, MUTE],
        context=turn(),
    )
    assert a.receipt_id != b.receipt_id and c.duplicate_of == 0
    assert manager.client.group_manage.await_count == 2


async def test_followup_once(manager):
    first = await one(manager, turn())
    undo = MUTE | {"do": "unmute", "followup": first.receipt_id}
    assert (await one(manager, turn(43), undo)).status == "success"
    assert (await one(manager, turn(44), undo)).status == "refused"
    assert manager.client.group_manage.await_count == 2


@pytest.mark.parametrize(
    "case",
    [
        "group",
        "owner",
        "target",
        "kind",
        "expired",
        "same_message",
        "multiple",
        "missing",
    ],
)
async def test_followup_scope(manager, case):
    first = await one(manager, turn(now=1000))
    undo = MUTE | {
        "do": "kick" if case == "kind" else "unmute",
        "qq": 4 if case == "target" else 3,
        "followup": "unknown" if case == "missing" else first.receipt_id,
    }
    group = AUTO if case == "group" else COMMAND
    ctx = turn(
        42 if case == "same_message" else 43,
        group,
        1180 if case == "expired" else 1001,
        user_id=2 if case == "owner" else 1,
    )
    results = await manager.run_results(
        group, [undo, undo] if case == "multiple" else [undo], context=ctx
    )
    assert all(r.status == "refused" for r in results)
    manager.client.group_manage.assert_awaited_once()


async def test_persistent_replay_and_privacy(manager, store):
    mgr = GroupManager(manager.settings, manager.client, store)
    first = await one(
        mgr, turn(), MUTE | {"why": "private notes", "thought": "scratch"}
    )
    second = GroupManager(manager.settings, manager.client, store)
    assert (await one(second, turn())).receipt_id == first.receipt_id
    assert (await second.recent_receipts(COMMAND))[0].receipt_id == first.receipt_id
    rows = await store.db.execute_fetchall("SELECT * FROM management_receipts")
    assert len(rows) == 1
    for token in ("private notes", "scratch", "试试看这个办法"):
        assert token not in str(tuple(rows[0]))
    manager.client.group_manage.assert_awaited_once()


async def test_write_failure_fails_closed(manager):
    manager._receipts.put = AsyncMock(side_effect=OSError("full"))
    with pytest.raises(OSError):
        await one(manager, turn())
    manager.client.group_manage.assert_not_awaited()


@pytest.mark.parametrize("name", [None, False, 3, "", "  "])
async def test_label_required(manager, name):
    result = await one(manager, turn(), MUTE | {"target_name": name})
    assert result.reason == "target_name_required"
    manager.client.group_manage.assert_not_awaited()


@pytest.mark.parametrize("intent", ["requested", "delegated", "autonomous"])
async def test_label_disagrees_with_number(manager, intent):
    result = await one(
        manager, turn(), MUTE | {"qq": 4, "intent": intent, "minutes": 1}
    )
    assert result.reason == "target_mismatch"
    manager.client.group_manage.assert_not_awaited()


async def test_stale_label_rejected(manager):
    await manager.members(COMMAND)
    manager.client.group_member_list.return_value[2]["nickname"] = "renamed"
    assert (await one(manager, turn())).reason == "target_mismatch"
    manager.client.group_manage.assert_not_awaited()


async def test_ambiguous_card_rejected(manager):
    manager.client.group_member_list.return_value[3]["card"] = " MeMBer3 "
    assert (await one(manager, turn())).reason == "target_ambiguous"
    manager.client.group_manage.assert_not_awaited()


async def test_live_card_identity(manager):
    manager.client.group_member_list.return_value[2]["card"] = " Alfa "
    assert "Alfa【3】" in await manager.roster(COMMAND)
    assert (
        await one(manager, turn(), MUTE | {"target_name": " alfa "})
    ).status == "success"


async def test_invalid_followup_not_stored_as_plain_text(manager, store):
    mgr = GroupManager(manager.settings, manager.client, store)
    result = await one(mgr, turn(), MUTE | {"followup": "private text"})
    assert result.status == "refused"
    rows = await store.db.execute_fetchall("SELECT action FROM management_receipts")
    assert "private text" not in rows[0][0]


async def test_effective_duration_deduplicated(manager):
    first, second = await manager.run_results(
        AUTO,
        [MUTE | {"minutes": 1.2}, MUTE | {"minutes": 1.4}],
        context=turn(group=AUTO, user_id=4),
    )
    assert first.action["minutes"] == 1
    assert second.duplicate_of == 0
    manager.client.group_manage.assert_awaited_once()
