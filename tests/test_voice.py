from __future__ import annotations

import asyncio
import random

from app.voice import build_payload, extract_audio_url
from app.bot import QQBot
from app.turn import voice_pref_signal
from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    group_event,
    running_bot,
    text_of,
    types_of,
    wait_sends,
)
from tests.helpers import make_settings
from zoneinfo import ZoneInfo

VOICE_GROUP = 123456
OTHER_GROUP = 999999


# ---------- pure helpers ----------


def test_build_payload_uses_rate_parameter():
    payload = build_payload("cosyvoice-v3-plus", "vid", "你好", 0.85)
    assert payload["model"] == "cosyvoice-v3-plus"
    assert payload["input"] == {"text": "你好", "voice": "vid"}
    # The endpoint ignores speech_rate; rate is the knob it honours.
    assert payload["parameters"] == {"format": "mp3", "rate": 0.85}


def test_extract_audio_url_handles_shapes():
    ok = {"output": {"audio": {"url": "https://cdn/x.mp3"}}}
    assert extract_audio_url(ok) == "https://cdn/x.mp3"
    assert extract_audio_url({"output": {}}) == ""
    assert extract_audio_url("nope") == ""
    assert extract_audio_url(None) == ""


def test_voice_group_set_parsing():
    settings = make_settings(voice_group_ids=" 111, 222 ,")
    assert settings.voice_group_set == {111, 222}
    assert make_settings(voice_group_ids="").voice_group_set == set()


def test_voice_prob_map_parsing_and_clamping():
    settings = make_settings(
        voice_prob_overrides="100034:0.2|111:0.9|222:5|x:0.3|333:"
    )
    prob_map = settings.voice_prob_map
    assert prob_map[100034] == 0.2
    assert prob_map[111] == 0.9
    # Out-of-range values clamp; junk and non-numeric entries are dropped.
    assert prob_map[222] == 1.0
    assert "x" not in prob_map
    assert 333 not in prob_map
    assert len(prob_map) == 3


def test_voice_requested_detection():
    bot = make_bot()
    assert bot._voice_requested(["说句语音", "在考研"]) is True
    assert bot._voice_requested(["来条语音听听"]) is True
    assert bot._voice_requested(["今天好累"]) is False
    assert bot._voice_requested(["语音包真不错"]) is False
    assert bot._voice_requested(["语音功能怎么用？"]) is False
    assert bot._voice_requested(["用语音回答我"]) is True
    assert bot._voice_requested(["发条语音", "算了，打字吧"]) is False
    # Negations do not count as a request.
    assert bot._voice_requested(["不要发语音", "发文字就行"]) is False
    assert bot._voice_requested(["别说语音了"]) is False
    assert bot._voice_requested([]) is False


def test_voice_wanted_force_bypasses_prob_and_group_list():
    # prob 0 still answers an explicit request...
    bot = make_bot(voice_reply_prob=0.0)
    assert bot._voice_wanted(VOICE_GROUP, "好啊。", force=True) is True
    # ...and an explicit ask works in ANY group, voice-enabled or not.
    assert bot._voice_wanted(OTHER_GROUP, "好啊。", force=True) is True
    # A live request also wins over serious mode (random voice still loses).
    bot._serious_until[VOICE_GROUP] = 9_999_999_999.0
    assert bot._voice_wanted(VOICE_GROUP, "好啊。", force=True) is True
    assert bot._voice_wanted(VOICE_GROUP, "好啊。") is False
    bot._serious_until.pop(VOICE_GROUP)
    # force keeps the length cap.
    assert bot._voice_wanted(VOICE_GROUP, "啊" * 60, force=True) is False
    # Without a usable endpoint nobody can force voice.
    broken = make_bot(voice_reply_prob=0.0, voice_id="")
    assert broken._voice_wanted(VOICE_GROUP, "好啊。", force=True) is False


def test_voice_wanted_uses_prob_override_without_a_group_list():
    # Paimon group: 0.2 override on a rigged rng that beats 0.3 but loses 0.2.
    bot = make_bot(voice_prob_overrides="100034:0.2")
    bot.rng.random = lambda: 0.25  # < 0.3, >= 0.2
    assert bot._voice_wanted(VOICE_GROUP, "好啊。") is True
    assert bot._voice_wanted(100034, "好啊。") is False
    bot.rng.random = lambda: 0.1
    assert bot._voice_wanted(100034, "好啊。") is True
    # There is no voice group list any more: every group she is in can roll.
    assert bot._voice_wanted(OTHER_GROUP, "好啊。") is True


# ---------- the gate ----------


def make_bot(**overrides) -> QQBot:
    values = dict(
        voice_enabled=True,
        voice_group_ids=str(VOICE_GROUP),
        voice_base_url="https://voice.example",
        voice_id="vid",
        voice_reply_prob=1.0,
        voice_max_chars=50,
    )
    values.update(overrides)
    settings = make_settings(**values)
    return QQBot(
        settings=settings,
        store=None,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
        rng=random.Random(7),
    )


def test_voice_wanted_random_gate():
    # prob 1.0 and everything short and enabled -> wanted.
    assert make_bot()._voice_wanted(VOICE_GROUP, "好啊。") is True
    # prob 0 -> never.
    assert make_bot(voice_reply_prob=0.0)._voice_wanted(VOICE_GROUP, "好啊。") is False


def test_voice_wanted_rejects_wrong_context():
    bot = make_bot()
    # Voice is possible in every group she is in; only the guards below stop it.
    assert bot._voice_wanted(OTHER_GROUP, "好啊。") is True
    # Empty text is never voice.
    assert bot._voice_wanted(VOICE_GROUP, "") is False
    # Too-long text stays text.
    assert bot._voice_wanted(VOICE_GROUP, "啊" * 60) is False
    # No configured voice endpoint -> disabled everywhere.
    bot.settings.voice_id = ""
    assert bot._voice_wanted(VOICE_GROUP, "好啊。") is False
    assert bot._voice_wanted(OTHER_GROUP, "好啊。") is False


def test_voice_wanted_skips_serious_mode():
    bot = make_bot()
    bot._serious_until[VOICE_GROUP] = 9_999_999_999.0
    assert bot._voice_wanted(VOICE_GROUP, "好啊。") is False


# ---------- end to end ----------


def voice_e2e_settings(fake, **overrides):
    values = dict(
        batch_enabled=True,
        batch_debounce_seconds=0.12,
        batch_direct_debounce_seconds=0.05,
        batch_max_wait_seconds=2.0,
        random_reply_min_gap_seconds=0,
        reply_delay_min=0.0,
        reply_delay_max=0.0,
        bubble_delay_min=0.0,
        bubble_delay_max=0.0,
        voice_enabled=True,
        voice_group_ids=str(VOICE_GROUP),
        voice_base_url="https://voice.example",
        voice_id="vid",
        voice_reply_prob=1.0,
    )
    values.update(overrides)
    return make_settings(
        bot_qq=10001,
        onebot_ws_url=f"ws://127.0.0.1:{fake.port}",
        max_message_age_seconds=99999,
        **values,
    )


def patch_synth(bot, result):
    async def fake_synth(text):
        return result

    bot.voice.synthesize = fake_synth


async def test_voice_turn_replaces_bubbles(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n嗯。\n雪停了就去看看。')
    try:
        async with running_bot(fake, voice_e2e_settings(fake), store, router) as bot:
            patch_synth(bot, b"mp3-bytes")
            await fake.send_event(
                group_event([{"type": "text", "data": {"text": "外面天晴了"}}])
            )
            sent = await wait_sends(fake, 1)
            assert types_of(sent[0]) == ["record"]
            assert text_of(sent[0]) == ""
            data = sent[0]["message"][0]["data"]["file"]
            assert data.startswith("base64://")
            # What she said stays in context, marked as voice.
            rows = await store.recent_messages(VOICE_GROUP, 5)
            assert any(
                row.content.startswith("[语音] 嗯。雪停了就去看看。") for row in rows
            )
    finally:
        await fake.close()


async def test_voice_falls_back_to_text_on_synth_failure(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n嗯。\n雪停了就去看看。')
    try:
        async with running_bot(fake, voice_e2e_settings(fake), store, router) as bot:
            patch_synth(bot, None)
            await fake.send_event(
                group_event([{"type": "text", "data": {"text": "外面天晴了"}}])
            )
            sent = await wait_sends(fake, 2)
            assert [types_of(item) for item in sent] == [["text"], ["text"]]
            assert "雪停了就去看看" in text_of(sent[-1])
    finally:
        await fake.close()


async def test_explicit_request_forces_voice_despite_prob_zero(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n好呀。\n那我用语音说。')
    try:
        async with running_bot(
            fake, voice_e2e_settings(fake, voice_reply_prob=0.0), store, router
        ) as bot:
            patch_synth(bot, b"mp3-bytes")
            await fake.send_event(
                group_event([{"type": "text", "data": {"text": "发个语音听听"}}])
            )
            sent = await wait_sends(fake, 1)
            assert types_of(sent[0]) == ["record"]
    finally:
        await fake.close()


async def test_prob_zero_keeps_text_bubbles(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n嗯。\n雪停了就去看看。')
    try:
        async with running_bot(
            fake, voice_e2e_settings(fake, voice_reply_prob=0.0), store, router
        ) as bot:
            patch_synth(bot, b"mp3-bytes")
            await fake.send_event(
                group_event([{"type": "text", "data": {"text": "外面天晴了"}}])
            )
            sent = await wait_sends(fake, 2)
            assert [types_of(item) for item in sent] == [["text"], ["text"]]
    finally:
        await fake.close()


# ---------- place awareness ----------


def test_owner_set_parsing():
    settings = make_settings(owner_qqs="100000, 123")
    assert settings.owner_set == {100000, 123}
    assert make_settings(owner_qqs="").owner_set == set()


def test_group_place_map_parsing():
    settings = make_settings(
        group_place_overrides="100004:bedroom|100003:living_room|x:balcony|333:"
    )
    place_map = settings.group_place_map
    assert place_map == {100004: "bedroom", 100003: "living_room"}
    assert make_settings(group_place_overrides="").group_place_map == {}


def test_place_for_defaults_to_outside():
    bot = make_bot(group_place_overrides=f"{VOICE_GROUP}:bedroom")
    assert bot._place_for(VOICE_GROUP) == "bedroom"
    assert bot._place_for(OTHER_GROUP) == "outside"


def test_roster_recall_on_generic_who_do_you_know():
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=11,
                    nickname="小明(?)",
                    facts=[
                        {"key": "爱好", "value": "团购"},
                        {"key": "学校", "value": "哈工大"},
                    ],
                    summary="喜欢团购的大学生",
                    last_extracted_ts=2,
                    group_ids=[100001],
                ),
                ProfileRow(
                    user_id=12,
                    nickname="空档案",
                    facts=[],
                    summary="",
                    last_extracted_ts=1,
                    group_ids=[100001],
                ),
            ]

    bot = make_bot()
    bot.store = FakeStore()
    import asyncio

    others = asyncio.run(
        bot._recall_profiles_for(
            ["给我详细介绍一个你在其他群里见到的人"], 100000, 100004
        )
    )
    assert len(others) == 1  # empty profiles are skipped
    nick, facts, summary, note = others[0]
    assert nick == "小明(?)"
    assert len(facts) == 2
    assert summary == "喜欢团购的大学生"

    # No keyword, no name -> nothing injected.
    assert asyncio.run(bot._recall_profiles_for(["晚上吃什么"], 100000, 1)) == []


def test_recall_matches_aliases_not_just_nickname():
    """The 小蓝 case: profile nickname is ".", the group card is the only
    usable name — recall must find the person through the alias."""
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=100020,
                    nickname=".",
                    facts=[{"key": "身份", "value": "大学生"}],
                    summary="",
                    last_extracted_ts=1,
                    group_ids=[100001, 100003],
                    aliases=[".", "小蓝"],
                )
            ]

    bot = make_bot()
    bot.store = FakeStore()
    import asyncio

    others = asyncio.run(
        bot._recall_profiles_for(["小蓝是谁"], 100000, 100003)
    )
    assert len(others) == 1
    nick, facts, summary, note = others[0]
    # Display name falls back to the usable alias, not the "." nickname.
    assert nick == "小蓝"


def test_generic_role_words_do_not_summon_people():
    """「群主」 is a role, not a name: the joke card alone must win."""
    import asyncio
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=1,
                    nickname="阿明",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[100011],
                    aliases=["【群主】大肥鱼的主人"],
                ),
                ProfileRow(
                    user_id=2,
                    nickname="小甜",
                    facts=[],
                    summary="群主本人",
                    last_extracted_ts=1,
                    group_ids=[100011],
                    aliases=["小甜", "群主被1200的题爆艹3小时，望周知"],
                ),
            ]

    bot = make_bot()
    bot.store = FakeStore()
    others = asyncio.run(
        bot._recall_profiles_for(
            ["小甜是不是群主被1200的题爆艹3小时"], 0, 100011
        )
    )
    assert [entry[0] for entry in others] == ["小甜"]


def test_recall_ranks_the_longer_name_match_first():
    import asyncio
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=1,
                    nickname="小林",
                    facts=[],
                    summary="",
                    last_extracted_ts=1,
                    group_ids=[1],
                    aliases=["小林"],
                ),
                ProfileRow(
                    user_id=2,
                    nickname="小林同学",
                    facts=[],
                    summary="",
                    last_extracted_ts=1,
                    group_ids=[1],
                    aliases=["小林同学"],
                ),
            ]

    bot = make_bot()
    bot.store = FakeStore()
    others = asyncio.run(bot._recall_profiles_for(["小林同学在吗"], 0, 1))
    assert others[0][0] == "小林同学"


def test_numeric_name_segments_match_whole_numbers_only():
    import asyncio
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=100015,
                    nickname="100015",
                    facts=[],
                    summary="",
                    last_extracted_ts=1,
                    group_ids=[1],
                    aliases=["100015"],
                ),
                ProfileRow(
                    user_id=999,
                    nickname="Phantom_73",
                    facts=[],
                    summary="",
                    last_extracted_ts=1,
                    group_ids=[1],
                    aliases=["Phantom_73"],
                ),
                ProfileRow(
                    user_id=998,
                    nickname="37(神秘学家)",
                    facts=[],
                    summary="",
                    last_extracted_ts=1,
                    group_ids=[1],
                    aliases=["37(神秘学家)"],
                ),
            ]

    bot = make_bot()
    bot.store = FakeStore()
    others = asyncio.run(bot._recall_profiles_for(["100015是谁"], 0, 1))
    assert [o[0] for o in others] == ["100015"]
    others = asyncio.run(bot._recall_profiles_for(["100025是谁"], 0, 1))
    assert others == []


def test_the_real_holder_wins_over_copycat_cards():
    """本尊昵称优先: a brand name must resolve to the real person, and
    copycat profiles that only match via the brand word are dropped."""
    import asyncio
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=100021,
                    nickname="群友乙_正主",
                    facts=[{"key": "本尊", "value": "「群友乙」正主（本人）"}],
                    summary="正主",
                    last_extracted_ts=1,
                    group_ids=[100032],
                    aliases=["憨憨的群友乙", "小美群友乙 小群:100032"],
                ),
                ProfileRow(
                    user_id=100017,
                    nickname="群友乙_fan",
                    facts=[],
                    summary="跟风的",
                    last_extracted_ts=1,
                    group_ids=[100032],
                    aliases=["群友乙_fan"],
                ),
                ProfileRow(
                    user_id=100025,
                    nickname="群友丙",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[100032],
                    aliases=["群主 群友乙"],
                ),
            ]

    bot = make_bot()
    bot.store = FakeStore()
    others = asyncio.run(bot._recall_profiles_for(["群友乙是谁"], 0, 100032))
    assert [entry[0] for entry in others] == ["群友乙_正主"]
    # The brand fact rides along so the model can say "正主".
    facts = others[0][1]
    assert any(f.get("key") == "本尊" for f in facts)


def test_underscore_handles_stay_whole():
    """tea_star must not split into tea + star: the loose spelling "teastar"
    in chat must not recall the real tea_star profiles."""
    import asyncio
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=1,
                    nickname="小黄",
                    facts=[],
                    summary="小黄本人",
                    last_extracted_ts=1,
                    group_ids=[100001],
                    aliases=["小黄"],
                ),
                ProfileRow(
                    user_id=2,
                    nickname="示例用户",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[100032],
                    aliases=["示例用户"],
                ),
            ]

    bot = make_bot()
    bot.store = FakeStore()
    # The incident wording: only 小黄 is recalled, tea_star stays out.
    others = asyncio.run(
        bot._recall_profiles_for(["关于小黄 那不是 teastar 吗"], 0, 100001)
    )
    assert [entry[0] for entry in others] == ["小黄"]
    # But the exact handle still matches its owner.
    others = asyncio.run(
        bot._recall_profiles_for(["示例用户最近怎么样"], 0, 100001)
    )
    assert [entry[0] for entry in others] == ["示例用户"]


def test_account_nickname_beats_a_copied_card_alias():
    """Two real tea_star accounts vs one impersonated alias: the exact-handle
    question recalls only the real holders, not the card borrower."""
    import asyncio
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=100024,
                    nickname="小黄",
                    facts=[],
                    summary="",
                    last_extracted_ts=1,
                    group_ids=[100001],
                    aliases=["小黄", "tea_star"],
                ),
                ProfileRow(
                    user_id=100027,
                    nickname="示例用户",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[100032],
                    aliases=["示例用户"],
                ),
                ProfileRow(
                    user_id=100014,
                    nickname="示例用户",
                    facts=[],
                    summary="y",
                    last_extracted_ts=1,
                    group_ids=[100001],
                    aliases=["示例用户"],
                ),
            ]

        async def member_names_for(self, group_id, user_id):
            qq = {
                100024: "小黄",
                100027: "示例用户",
                100014: "示例用户",
            }.get(user_id, "")
            return qq, "", []

    bot = make_bot()
    bot.store = FakeStore()
    others = asyncio.run(
        bot._recall_profiles_for(["示例用户是谁"], 0, 100032)
    )
    assert sorted(entry[0] for entry in others) == [
        "示例用户",
        "示例用户",
    ]
    # 小黄 asking stays intact.
    others = asyncio.run(bot._recall_profiles_for(["关于小黄"], 0, 100001))
    assert [entry[0] for entry in others] == ["小黄"]


def test_name_matching_is_case_insensitive():
    import asyncio
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=100013,
                    nickname="示例用户_（TDK）",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[100033],
                    aliases=["示例用户_（TDK）"],
                )
            ]

    bot = make_bot()
    bot.store = FakeStore()
    for q in ("tdk是谁", "TDK是谁", "Tdk是谁"):
        others = asyncio.run(bot._recall_profiles_for([q], 0, 100033))
        assert [entry[0] for entry in others] == ["示例用户_（TDK）"], q


def test_roster_prefers_people_from_this_group():
    import asyncio
    from app.memory.db import ProfileRow

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=1,
                    nickname="本地人",
                    facts=[{"key": "爱好", "value": "算法"}],
                    summary="s1",
                    last_extracted_ts=1,
                    group_ids=[100033],
                ),
                ProfileRow(
                    user_id=2,
                    nickname="外群人",
                    facts=[{"key": "爱好", "value": "猫"}],
                    summary="s2",
                    last_extracted_ts=1,
                    group_ids=[100001],
                ),
            ]

    bot = make_bot()
    bot.store = FakeStore()
    others = asyncio.run(bot._recall_profiles_for(["你认识谁"], 0, 100033))
    nicks = [entry[0] for entry in others]
    assert nicks[0] == "本地人"
    by_nick = {entry[0]: entry[3] for entry in others}
    assert by_nick["本地人"] == ""
    assert "不是这个群" in by_nick["外群人"]


# ---------- per-person voice preference ----------


def test_voice_pref_signal_detection():
    assert voice_pref_signal("我看不了语音") == "text"
    assert voice_pref_signal("别发语音") == "text"
    assert voice_pref_signal("发文字就行") == "text"
    assert voice_pref_signal("听不了语音") == "text"
    assert voice_pref_signal("来个语音") == "voice"
    # A complaint about voice she already sent is a decline, not a request.
    assert voice_pref_signal("又发语音，那我就当你在笑了") == "text"
    assert voice_pref_signal("老是发语音，听不到") == "text"
    assert voice_pref_signal("今天语音课怎么样") is None
    # The last matching clause wins: a take-back lands on text.
    assert voice_pref_signal("发语音吧，算了打字吧") == "text"
    assert voice_pref_signal("") is None


def test_voice_wanted_honours_stored_pref():
    # prob 1.0, enabled group: voice would normally go.
    bot = make_bot()
    assert bot._voice_wanted(VOICE_GROUP, "好啊。") is True
    assert bot._voice_wanted(VOICE_GROUP, "好啊。", pref="text") is False
    # A person who asked for voice gets it even outside the voice list.
    assert bot._voice_wanted(OTHER_GROUP, "好啊。", pref="voice") is True
    # A live request in this turn beats a stored text preference.
    assert bot._voice_wanted(VOICE_GROUP, "好啊。", force=True, pref="text") is True
    # The length cap still wins over everything.
    assert bot._voice_wanted(VOICE_GROUP, "好" * 60, pref="voice") is False
    assert make_bot(voice_reply_prob=0.0)._voice_wanted(VOICE_GROUP, "好啊。") is False


async def test_voice_pref_roundtrip(store):
    await store.set_voice_pref(30, "text")
    assert await store.voice_pref(30) == "text"
    await store.set_voice_pref(30, "voice")
    assert await store.voice_pref(30) == "voice"
    assert await store.voice_pref(31) == ""


async def test_declined_voice_is_remembered_per_person(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(
        '{"speak": true}\n嗯。\n好，那打字说。',
        '{"speak": true}\n嗯。\n雪停了就去看看。',
    )
    try:
        async with running_bot(fake, voice_e2e_settings(fake), store, router) as bot:
            patch_synth(bot, b"mp3-bytes")
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "我看不了语音，打字吧"}}],
                    user_id=30,
                )
            )
            sent = await wait_sends(fake, 1)
            assert types_of(sent[0]) == ["text"]
            assert await store.voice_pref(30) == "text"
            # Later ordinary chat from the same person stays text.
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "外面天晴了"}}], user_id=30
                )
            )
            sent = await wait_sends(fake, 2)
            assert all(types_of(item) == ["text"] for item in sent[1:])
    finally:
        await fake.close()


async def test_model_voice_marker_forces_voice_and_never_leaks(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n[语音] 杂口杂口……这样？')
    try:
        async with running_bot(
            fake, voice_e2e_settings(fake, voice_reply_prob=0.0), store, router
        ) as bot:
            patch_synth(bot, b"mp3-bytes")
            await fake.send_event(
                group_event([{"type": "text", "data": {"text": "说句话"}}])
            )
            sent = await wait_sends(fake, 1)
            assert types_of(sent[0]) == ["record"]
    finally:
        await fake.close()


async def test_model_voice_marker_respects_a_text_pref_and_leaks_nothing(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n[语音] 在呢。')
    try:
        await store.set_voice_pref(30, "text")
        async with running_bot(
            fake, voice_e2e_settings(fake, voice_reply_prob=1.0), store, router
        ) as bot:
            patch_synth(bot, b"mp3-bytes")
            await fake.send_event(
                group_event([{"type": "text", "data": {"text": "在吗"}}], user_id=30)
            )
            sent = await wait_sends(fake, 1)
            assert types_of(sent[0]) == ["text"]
            assert "[语音]" not in text_of(sent[0])
            assert "在呢。" in text_of(sent[0])
    finally:
        await fake.close()
