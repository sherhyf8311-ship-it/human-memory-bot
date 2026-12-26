"""Isolated synthetic guardrail cases. No production chat or QQ connections."""

import time

import pytest

from tests.test_manage import (
    BOT,
    GROUP,
    OTHER,
    OWNER,
    PASSERBY,
    SPAMMER,
    knock,
    manager_for,
    target_fields,
    turn,
)

# She is an admin here, the target is another admin, the owner is the owner.
ADMIN_MEMBERS = [
    {"user_id": BOT, "role": "admin", "nickname": "小助手"},
    {"user_id": SPAMMER, "role": "admin", "nickname": "刷屏怪"},
    {"user_id": PASSERBY, "role": "member", "nickname": "路人"},
    {"user_id": OWNER, "role": "owner", "nickname": "主人"},
]


@pytest.mark.parametrize("fields", [{}, {"target_name": ""}, {"target_name": "Alpha"}])
async def test_missing_or_mismatched_roster_name_prevents_a_write(store, fields):
    members = [dict(row) for row in ADMIN_MEMBERS]
    members[1].update(nickname="Alpha", role="member")
    members[2].update(nickname="Beta")
    manager, client = manager_for(store, members=members)
    action = {
        "do": "mute",
        "minutes": 1,
        "qq": PASSERBY,
        "intent": "requested",
        "source": 1,
    }
    (bad,) = await manager.run_results(
        GROUP, [{**action, **fields}], context=turn(OWNER, "给 Alpha 塞口球")
    )
    assert bad.status == "refused" and not client.calls
    (ok,) = await manager.run_results(
        GROUP,
        [dict(action, target_name="Alpha", qq=SPAMMER)],
        context=turn(OWNER, "按刚才说的处理"),
    )
    assert ok.status == "success"
    assert client.calls == [
        ("set_group_ban", {"group_id": GROUP, "user_id": SPAMMER, "duration": 60})
    ]


async def test_duplicate_roster_names_do_not_identify_a_target(store):
    members = [
        dict(row, nickname="Alpha", role="member")
        if row["user_id"] in (SPAMMER, PASSERBY)
        else dict(row)
        for row in ADMIN_MEMBERS
    ]
    manager, client = manager_for(store, members=members)
    (result,) = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                "minutes": 1,
                "qq": SPAMMER,
                "target_name": "Alpha",
                "intent": "requested",
                "source": 1,
            }
        ],
        context=turn(OWNER, "给 Alpha 塞口球"),
    )
    assert result.status == "refused" and not client.calls


async def test_normalization_deduplication_and_input_order(store):
    manager, client = manager_for(store)
    results = await manager.run_results(
        GROUP,
        [
            {
                "action": " BAN ",
                "user_id": "300",
                "target_name": "刷屏怪",
                "duration": "1",
                "intent": "autonomous",
                "source": 0,
            },
            {
                "do": "禁言",
                **target_fields(300),
                "minutes": 1,
                "intent": "autonomous",
                "source": 0,
            },
            {
                "do": "ban",
                **target_fields(301),
                "minutes": 0,
                "intent": "autonomous",
                "source": 0,
            },
            {"do": "unban", **target_fields(301), "intent": "autonomous", "source": 0},
            {
                "do": "card",
                **target_fields(301),
                "nickname": "测试",
                "intent": "autonomous",
                "source": 0,
            },
            {"do": "name", "name": "测试群", "intent": "autonomous", "source": 0},
        ],
    )

    assert [r.index for r in results] == list(range(6))
    assert [r.status for r in results] == ["success"] * 5 + ["refused"]
    assert results[1].duplicate_of == 0
    assert results[3].duplicate_of == 2
    assert results[-1].reason == "turn_limit"
    assert len(client.calls) == 3
    assert results[0].action == {
        "do": "mute",
        **target_fields(300),
        "minutes": 1.0,
        "intent": "autonomous",
        "source": 0,
    }
    assert results[2].action == {
        "do": "unmute",
        **target_fields(301),
        "intent": "autonomous",
        "source": 0,
    }


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"intent": "requested"},
        {"intent": "requested", "source": 1},
        {"intent": "delegated", "source": 1},
    ],
)
async def test_legacy_owner_text_never_grants_authority(store, metadata):
    manager, client = manager_for(store)
    (result,) = await manager.run_results(
        GROUP,
        [{"do": "mute", **target_fields(300), "minutes": 5, **metadata}],
        owner_text="把刷屏怪禁言五分钟",
    )
    assert result.status == "refused"
    assert not client.calls


@pytest.mark.parametrize("intent", ["autonomous", "requested"])
async def test_another_members_request_cannot_use_an_owners_presence(store, intent):
    manager, client = manager_for(store)
    source = 1 if intent == "autonomous" else 2
    results = await manager.run_results(
        GROUP,
        [
            {
                "do": "kick",
                **target_fields(SPAMMER),
                "intent": intent,
                "source": source,
            },
            {
                "do": "mute",
                **target_fields(SPAMMER),
                "minutes": 30,
                "intent": intent,
                "source": source,
            },
        ],
        context=turn(OWNER, "在", PASSERBY),
    )
    assert [r.status for r in results] == ["refused", "success"]
    assert client.calls == [
        ("set_group_ban", {"group_id": GROUP, "user_id": SPAMMER, "duration": 1800})
    ]


async def test_owner_can_delegate_who_gets_a_short_mute(store):
    manager, client = manager_for(
        store, manage_group_ids="", manage_command_group_ids=str(GROUP)
    )
    # "随便个人" / "随便选个" hands her the choice of who; a short mute is
    # reversible, so her pick is allowed to run.
    (result,) = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(300),
                "minutes": 1,
                "intent": "delegated",
                "source": 1,
            }
        ],
        context=turn(OWNER, "随便个人让他闭嘴一分钟"),
    )

    assert result.status == "success"
    (result,) = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(300),
                "minutes": 1,
                "intent": "delegated",
                "source": 1,
            }
        ],
        context=turn(OWNER, "随便选个你讨厌的人闭嘴"),
    )

    assert result.status == "success"
    assert client.calls == [
        ("set_group_ban", {"group_id": GROUP, "user_id": 300, "duration": 60}),
        ("set_group_ban", {"group_id": GROUP, "user_id": 300, "duration": 60}),
    ]


@pytest.mark.parametrize(
    ("action", "text"),
    [
        ({"do": "mute", **target_fields(300), "minutes": 30}, "随便个人让他闭嘴"),
        ({"do": "mute", **target_fields(300), "minutes": 0}, "随便个人让他闭嘴"),
        ({"do": "kick", **target_fields(300)}, "随便找个人踢了"),
    ],
)
async def test_delegation_does_not_open_long_bans_or_kicks(store, action, text):
    manager, client = manager_for(
        store, manage_group_ids="", manage_command_group_ids=str(GROUP)
    )
    (result,) = await manager.run_results(
        GROUP,
        [{**action, "intent": "delegated", "source": 1}],
        context=turn(OWNER, text),
    )
    assert result.status == "refused"
    assert client.calls == []


async def test_admin_bot_never_punishes_another_admin(store):
    manager, client = manager_for(
        store,
        members=ADMIN_MEMBERS,
        manage_group_ids="",
        manage_command_group_ids=str(GROUP),
    )
    # Even with the owner's explicit words, an admin cannot mute an admin:
    # QQ would accept the packet and silently drop it.
    (result,) = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(SPAMMER),
                "minutes": 1,
                "intent": "requested",
                "source": 1,
            }
        ],
        context=turn(OWNER, "把刷屏怪禁言一分钟"),
    )

    assert result.status == "refused"
    assert client.calls == []
    # The same order against a member still runs.
    (result,) = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(PASSERBY),
                "minutes": 1,
                "intent": "requested",
                "source": 1,
            }
        ],
        context=turn(OWNER, "把路人禁言一分钟"),
    )

    assert result.status == "success"
    assert client.calls == [
        ("set_group_ban", {"group_id": GROUP, "user_id": PASSERBY, "duration": 60})
    ]


async def test_delegated_pick_may_not_land_on_an_admin(store):
    manager, client = manager_for(
        store,
        members=ADMIN_MEMBERS,
        manage_group_ids="",
        manage_command_group_ids=str(GROUP),
    )
    (result,) = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(SPAMMER),
                "minutes": 1,
                "intent": "delegated",
                "source": 1,
            }
        ],
        context=turn(OWNER, "随便个人让他闭嘴一分钟"),
    )

    assert result.status == "refused"
    assert client.calls == []


async def test_admin_bot_may_unmute_an_admin(store):
    manager, client = manager_for(
        store,
        members=ADMIN_MEMBERS,
        manage_group_ids="",
        manage_command_group_ids=str(GROUP),
    )
    (result,) = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(SPAMMER),
                "minutes": 0,
                "intent": "requested",
                "source": 1,
            }
        ],
        context=turn(OWNER, "给刷屏怪解除禁言"),
    )

    assert result.status == "success"
    assert client.calls == [
        ("set_group_ban", {"group_id": GROUP, "user_id": SPAMMER, "duration": 0})
    ]


async def test_group_owner_bot_may_still_mute_an_admin(store):
    members = [
        {"user_id": BOT, "role": "owner", "nickname": "小助手"},
        {"user_id": SPAMMER, "role": "admin", "nickname": "刷屏怪"},
        {"user_id": OWNER, "role": "admin", "nickname": "主人"},
    ]
    manager, client = manager_for(store, members=members, manage_group_ids=str(GROUP))
    (result,) = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(SPAMMER),
                "minutes": 1,
                "intent": "requested",
                "source": 1,
            }
        ],
        context=turn(OWNER, "把刷屏怪禁言一分钟"),
    )

    assert result.status == "success"
    assert client.calls == [
        ("set_group_ban", {"group_id": GROUP, "user_id": SPAMMER, "duration": 60})
    ]


async def test_roster_marks_admins_untouchable_unless_she_owns_the_group(store):
    manager, _client = manager_for(
        store,
        members=ADMIN_MEMBERS,
        manage_group_ids="",
        manage_command_group_ids=str(GROUP),
    )
    line = next(
        row
        for row in (await manager.roster(GROUP)).splitlines()
        if f"【{SPAMMER}】" in row
    )
    assert "管理员" in line and "不能动" in line
    owner = [
        {"user_id": BOT, "role": "owner", "nickname": "小助手"},
        {"user_id": SPAMMER, "role": "admin", "nickname": "刷屏怪"},
    ]
    owner_manager, _client = manager_for(
        store, members=owner, manage_group_ids=str(GROUP)
    )
    line = next(
        row
        for row in (await owner_manager.roster(GROUP)).splitlines()
        if f"【{SPAMMER}】" in row
    )
    assert "管理员" in line and "不能动" not in line


async def test_authorization_cannot_be_borrowed_by_other_items(store):
    manager, client = manager_for(store)
    results = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(300),
                "minutes": 5,
                "intent": "requested",
                "source": 1,
            },
            {"do": "kick", **target_fields(301), "intent": "requested", "source": 2},
            {"do": "whole_ban", "on": True, "intent": "requested", "source": 2},
        ],
        context=turn(OWNER, "把刷屏怪禁言五分钟", PASSERBY),
    )

    assert [r.status for r in results] == ["success", "refused", "refused"]
    assert len(client.calls) == 1


async def test_join_cannot_borrow_a_mute_order(store):
    manager, client = manager_for(store)
    await manager.join_request(knock())
    results = await manager.run_results(
        GROUP,
        [
            {"do": "approve", "qq": 555, "intent": "requested", "source": 2},
            {
                "do": "mute",
                **target_fields(300),
                "minutes": 5,
                "intent": "requested",
                "source": 1,
            },
        ],
        context=turn(OWNER, "把刷屏怪禁言五分钟", PASSERBY),
    )

    assert [r.status for r in results] == ["refused", "success"]
    assert len(client.calls) == 1


async def test_multiple_clear_orders_each_keep_their_own_target(store):
    manager, client = manager_for(store)
    results = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(300),
                "minutes": 5,
                "intent": "requested",
                "source": 1,
            },
            {"do": "kick", **target_fields(301), "intent": "requested", "source": 1},
        ],
        context=turn(OWNER, "把刷屏怪禁言五分钟，把路人踢了"),
    )

    assert [r.status for r in results] == ["success", "success"]
    assert len(client.calls) == 2


async def test_followup_only_inherits_one_matter_and_target(store):
    manager, client = manager_for(
        store, manage_group_ids="", manage_command_group_ids=str(GROUP)
    )
    (first,) = await manager.run_results(
        GROUP,
        [
            {
                "do": "mute",
                **target_fields(300),
                "minutes": 5,
                "intent": "requested",
                "source": 1,
            }
        ],
        context=turn(OWNER, "请处理"),
    )
    assert first.status == "success" and first.receipt_id
    lift = {
        "do": "unmute",
        **target_fields(300),
        "intent": "requested",
        "source": 1,
        "followup": first.receipt_id,
    }
    for who, actions in [
        (PASSERBY, [lift]),
        (OWNER, [dict(lift, **target_fields(PASSERBY))]),
        (OWNER, [dict(lift, do="kick")]),
        (OWNER, [lift, dict(lift, **target_fields(PASSERBY))]),
        (OWNER, [dict(lift, followup="0" * 24)]),
    ]:
        results = await manager.run_results(GROUP, actions, context=turn(who, "撤销"))
        assert all(r.status == "refused" for r in results)
    assert (
        await manager.run(OTHER, [lift], context=turn(OWNER, "撤销", group=OTHER)) == []
    )
    assert (
        await manager.run(
            GROUP, [lift], context=turn(OWNER, "撤销", now=int(time.time()) + 400)
        )
        == []
    )
    assert await manager.run(GROUP, [lift], context=turn(OWNER, "撤销")) == [
        "unmute:300"
    ]
    assert await manager.run(GROUP, [lift], context=turn(OWNER, "撤销")) == []
    assert len(client.calls) == 2


async def test_malformed_and_nonfinite_actions_do_not_break_other_items(store):
    manager, client = manager_for(store)
    results = await manager.run_results(
        GROUP,
        [
            None,
            {"do": "flying_kick", "intent": "autonomous", "source": 0},
            {
                "do": "mute",
                "target_name": "外人",
                "qq": float("inf"),
                "intent": "autonomous",
                "source": 0,
            },
            {
                "do": "mute",
                **target_fields(300),
                "minutes": float("nan"),
                "intent": "autonomous",
                "source": 0,
            },
            {"do": "whole_mute", "on": "maybe", "intent": "autonomous", "source": 0},
            {"do": "unmute", **target_fields(300), "intent": "autonomous", "source": 0},
        ],
    )

    assert [r.status for r in results] == ["refused"] * 5 + ["success"]
    assert len(client.calls) == 1


async def test_live_roles_are_rechecked_after_prompt_roster(store):
    manager, client = manager_for(store)
    await manager.roster(GROUP)
    client.members = [
        dict(row, role="member") if row["user_id"] == BOT else dict(row)
        for row in client.members
    ]
    (result,) = await manager.run_results(
        GROUP, [{"do": "name", "name": "测试群", "intent": "autonomous", "source": 0}]
    )
    assert result.status == "refused" and result.reason == "live_permission"
    assert client.calls == []
    client.members = None
    (result,) = await manager.run_results(
        GROUP,
        [{"do": "unmute", **target_fields(300), "intent": "autonomous", "source": 0}],
    )
    assert result.status == "refused"


async def test_partial_failure_unknown_and_duplicates_keep_transport_outcome(store):
    manager, client = manager_for(store)

    async def send(action, params):
        client.calls.append((action, params))
        if params.get("user_id") == 301:
            return "set_group_ban failed: {'status': 'failed', 'retcode': 100}"
        return None

    client.group_manage = send
    results = await manager.run_results(
        GROUP,
        [
            {"do": "unmute", **target_fields(300), "intent": "autonomous", "source": 0},
            {"do": "unmute", **target_fields(301), "intent": "autonomous", "source": 0},
            {"do": "unban", **target_fields(301), "intent": "autonomous", "source": 0},
        ],
    )

    assert [r.status for r in results] == ["success", "failed", "failed"]
    assert len(client.calls) == 2

    async def timeout(action, params):
        client.calls.append((action, params))
        raise TimeoutError()

    client.group_manage = timeout
    results = await manager.run_results(
        GROUP,
        [{"do": "unmute", **target_fields(300), "intent": "autonomous", "source": 0}]
        * 2,
    )
    assert [r.status for r in results] == ["unknown", "unknown"]
    assert len(client.calls) == 3


async def test_replaying_one_source_does_not_repeat_a_toggle(store):
    manager, client = manager_for(store)
    context = turn(OWNER, "恢复")
    action = {"do": "whole_ban", "on": False, "intent": "requested", "source": 1}
    prior = await manager.run_results(GROUP, [action], context=context)
    assert prior[0].status == "success"
    (duplicate,) = await manager.run_results(
        GROUP,
        [{"action": "whole_mute", "enable": False, "intent": "requested", "source": 1}],
        context=context,
    )
    assert duplicate.status == "success" and duplicate.duplicate_of == -1
    assert duplicate.receipt_id == prior[0].receipt_id
    assert len(client.calls) == 1


async def test_unknown_delivery_cannot_be_retried_by_followup(store):
    manager, client = manager_for(store)

    async def timeout(action, params):
        client.calls.append((action, params))
        return "timed out"

    client.group_manage = timeout
    action = {"do": "whole_ban", "on": False, "intent": "requested", "source": 1}
    (first,) = await manager.run_results(GROUP, [action], context=turn(OWNER, "恢复"))
    assert first.status == "unknown" and first.done is None and first.receipt_id
    (replay,) = await manager.run_results(GROUP, [action], context=turn(OWNER, "恢复"))
    assert replay.status == "unknown" and replay.done is None
    (retry,) = await manager.run_results(
        GROUP,
        [dict(action, followup=first.receipt_id)],
        context=turn(OWNER, "再试一次"),
    )
    assert retry.status == "refused" and retry.done is None
    assert len(client.calls) == 1


async def test_already_admin_is_confirmed_without_writing(store):
    manager, client = manager_for(store)
    client.members = [
        dict(row, role="admin") if row["user_id"] == 300 else dict(row)
        for row in client.members
    ]
    (result,) = await manager.run_results(
        GROUP,
        [{"do": "admin", **target_fields(300), "intent": "requested", "source": 1}],
        context=turn(OWNER, "把刷屏怪设成管理员"),
    )

    assert result.status == "already_satisfied"
    assert result.done == "admin:300:already"
    assert client.calls == []


@pytest.mark.parametrize("age", [120, -120])
async def test_spam_burst_is_relative_to_execution_not_latest_message(store, age):
    manager, client = manager_for(store)
    now = int(time.time())
    # Synthetic fixtures only, with distinct contents to isolate the burst rule.
    for index in range(6):
        await store.add_message(
            message_id=9900 + index,
            group_id=GROUP,
            user_id=300,
            nickname="测试成员",
            content=f"模拟消息{index}",
            ts=now - age + index,
        )
    (result,) = await manager.run_results(
        GROUP,
        [{"do": "kick", **target_fields(300), "intent": "autonomous", "source": 0}],
    )
    assert result.status == "refused"
    assert client.calls == []


@pytest.mark.parametrize(
    "action",
    [
        {"do": "mute", "action": "kick", **target_fields(300)},
        {"do": "mute", **target_fields(300), "user_id": 301},
        {"do": "mute", **target_fields(300), "minutes": 5, "duration": 1},
        {"do": "whole_ban", "on": True, "enable": False},
    ],
)
async def test_conflicting_fields_are_refused(store, action):
    manager, client = manager_for(store)
    (result,) = await manager.run_results(
        GROUP, [{**action, "intent": "autonomous", "source": 0}]
    )
    assert result.status == "refused"
    assert result.reason.startswith("conflicting_")
    assert client.calls == []


async def test_owner_protection_pause_and_defense_are_preserved(store):
    manager, client = manager_for(store)
    (result,) = await manager.run_results(
        GROUP,
        [{"do": "kick", **target_fields(OWNER), "intent": "requested", "source": 1}],
        context=turn(OWNER, "把999踢了"),
    )

    assert result.status == "refused"
    await manager.set_paused(True)
    (result,) = await manager.run_results(
        GROUP,
        [{"do": "mute", **target_fields(300), "intent": "autonomous", "source": 0}],
    )
    assert result.reason == "paused"
    assert client.calls == []
    await manager.set_paused(False)
    defense, defense_client = manager_for(
        store, manage_group_ids="", manage_everywhere=True
    )
    results = await defense.run_results(
        GROUP,
        [
            {"do": "kick", **target_fields(300), "intent": "autonomous", "source": 0},
            {
                "do": "禁言",
                **target_fields(300),
                "minutes": 99,
                "intent": "autonomous",
                "source": 0,
            },
        ],
    )

    assert [r.status for r in results] == ["refused", "success"]
    assert defense_client.calls[-1][1]["duration"] == 99 * 60
