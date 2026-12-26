"""Deterministic spelling/typo cues; no model, index or network."""

import pytest

from app.memory.naming import (
    TextCue,
    close_word,
    merge_key,
    name_map,
    near_name,
    resolve,
    spellings,
)
from app.memory.recall import Recall
from app.memory.timelines import mention_events_from_message
from tests.helpers import make_settings

NOW = 2_000_000


def test_merge_key_ignores_style_not_meaning():
    assert merge_key("GPT-6.3") == merge_key("GPT 6.3") == merge_key("gpt-6.3")
    assert merge_key("GPT 6.3") != merge_key("GPT Pro")
    assert merge_key("NOIP 2024") == merge_key("NOIP2024")


def test_spellings_keep_what_people_drop():
    assert "gpt63" in spellings("GPT-6.3")
    assert "6.3" in spellings("GPT-6.3")
    assert spellings("示例群A") == ()


def test_alias_map_never_merges_two_things():
    merged = name_map({"GPT-6.3": 1, "Qwen-6.3": 2, "GPT-6.3 Preview": 3, "AI": 4})
    assert merged["GPT-6.3"] == 1
    assert "6.3" not in merged  # two owners: ambiguous
    assert merged["AI"] == 4


def test_typo_resolution_is_unique_or_nothing():
    assert resolve("gpy", {"gpt", "gpt63", "6.3"}) == "gpt"
    assert resolve("gpy", {"gpt", "gpu"}) is None
    assert resolve("gpt", {"gpt"}) is None
    assert resolve("6.3", {"6.3"}) is None


def test_chinese_names_tolerate_one_wrong_character_only_when_long():
    assert close_word("示例名成", "示例名称")
    assert not close_word("小明", "小红")
    assert near_name("示例名成今天在吗", "示例名称")
    assert not near_name("小明在吗", "小红")


def test_cue_scores_exact_alias_and_typo():
    assert TextCue("6.3 好用吗").score("GPT-6.3") >= 2
    assert TextCue("gpy效果怎么样").score("GPT") >= 1
    assert TextCue("今天吃什么").score("GPT-6.3") == 0
    # "AI" must not fire inside an English word.
    assert TextCue("he said no").score("AI") == 0


def test_mentions_follow_spellings_and_word_edges():
    names = name_map({"GPT-6.3": 7})
    assert [
        e[2] for e in mention_events_from_message(1, 2, "gpt-6.3 出分了", 5, 99, names)
    ] == [7]
    assert [
        e[2] for e in mention_events_from_message(1, 2, "6.3 出分了", 5, 99, names)
    ] == [7]
    assert [
        e[2] for e in mention_events_from_message(1, 2, "6.3出分了", 5, 99, names)
    ] == [7]
    assert mention_events_from_message(1, 2, "6.30 分的成绩", 5, 99, names) == []
    assert (
        mention_events_from_message(1, 2, "said nothing", 5, 99, name_map({"AI": 3}))
        == []
    )


def test_alias_and_canonical_count_once():
    names = name_map({"GPT-6.3": 7})
    events = mention_events_from_message(1, 2, "gpt-6.3 和 6.3 都是它", 5, 99, names)
    assert [e[2] for e in events] == [7]


@pytest.mark.asyncio
async def test_duplicate_entities_fold_into_one_node(store):
    keep = await store.upsert_entity("GPT-6.3", "作品", NOW - 500)
    # Simulate a legacy duplicate created before upsert learned the merge key.
    await store.db.execute(
        "INSERT INTO entities (name, kind, first_seen, last_seen) VALUES (?,?,?,?)",
        ("GPT 6.3", "工具", NOW - 400, NOW - 300),
    )
    await store.db.commit()
    old = (
        await store.db.execute_fetchall("SELECT id FROM entities WHERE name='GPT 6.3'")
    )[0][0]
    await store.link_user_entity(1, 31, keep, first_ts=NOW - 500, last_ts=NOW - 400)
    await store.link_user_entity(1, 31, old, first_ts=NOW - 400, last_ts=NOW - 300)
    await store.add_entity_mentions([(1, 31, keep, NOW - 500, 1)])
    await store.add_entity_mentions([(1, 31, old, NOW - 400, 2)])

    assert await store.merge_entity_duplicates() == 1
    names = await store.all_entity_names()
    assert set(names) == {"GPT-6.3", "6.3", "gpt63"}
    weight = (
        await store.db.execute_fetchall(
            "SELECT weight FROM user_entities WHERE entity_id=? AND user_id=31", (keep,)
        )
    )[0][0]
    assert weight == 2
    mentions = (
        await store.db.execute_fetchall(
            "SELECT COUNT(*) FROM entity_mentions WHERE entity_id=?", (keep,)
        )
    )[0][0]
    assert mentions == 2
    # Idempotent, and a new spelling of the same thing reuses the node.
    assert await store.merge_entity_duplicates() == 0
    assert await store.upsert_entity("gpt-6.3", "作品") == keep


@pytest.mark.asyncio
async def test_typo_and_version_recall_use_the_real_graph(store):
    settings = make_settings(
        group_whitelist="1",
        group_names="1:甲群",
        owner_qqs="11",
        memory_associative=True,
    )
    eid = await store.upsert_entity("GPT-6.3", "工具", NOW - 500)
    await store.link_user_entity(1, 31, eid, first_ts=NOW - 500, last_ts=NOW - 300)
    await store.add_message(
        group_id=1,
        user_id=31,
        message_id=1,
        nickname="小明",
        content="gpt-6.3 出分了",
        ts=NOW - 100,
        is_bot=False,
    )
    await store.add_message(
        group_id=1,
        user_id=32,
        message_id=2,
        nickname="小红",
        content="今天吃什么",
        ts=NOW - 90,
        is_bot=False,
    )
    recall = Recall(store, settings, 99)
    await recall.refresh()

    typo = await recall.search(1, 22, "gpy怎么样", context=[], now=NOW)
    assert typo.hits and "gpt-6.3" in typo.hits[0].text
    version = await recall.search(1, 22, "6.3怎么样", context=[], now=NOW)
    assert version.hits and "gpt-6.3" in version.hits[0].text
    # "6.3" seeds the entity, so the people who talk about it light up.
    assert "31" in await recall._graph(1, "6.3怎么样")
