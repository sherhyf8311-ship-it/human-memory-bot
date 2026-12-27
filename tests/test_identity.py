"""Shared identity index: one QQ, many historical names/group cards."""

from __future__ import annotations

from app.memory.db import Store
from app.memory.identity import (
    IdentityIndex,
    get_identity_index,
    identity_prompt_block,
)
from app.prompts import build_memory_review_prompt, build_scene_memory_prompt
from tests.helpers import make_settings


async def test_identity_resolves_historical_card_and_tokens(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        await store.db.execute(
            "INSERT INTO profiles (user_id,nickname,facts,summary,last_extracted_ts,"
            "updated_at,group_ids,aliases) VALUES (?,?,?,?,?,?,?,?)",
            (
                20001,
                "阿强(?)",
                "[]",
                "",
                0,
                0,
                "[10001]",
                '["阿明(?)", "阿珍", "阿明@999999", "旧称A"]',
            ),
        )
        await store.db.commit()
        await store.touch_member(
            10001,
            20001,
            qq_nickname="阿珍",
            card="阿强(?)",
            ts=100,
        )
        await store.db.execute(
            "UPDATE member_names SET names=? WHERE group_id=? AND user_id=?",
            (
                '["阿珍", "阿明(?)", "阿强(?)"]',
                10001,
                20001,
            ),
        )
        await store.db.commit()
        setattr(store, "_identity_cache", None)
        idx = await get_identity_index(store)
        uid, labels = idx.resolve("阿明", allowed_uids=idx.uids_in_groups([10001]))
        assert uid == 20001
        assert "阿明(?)" in labels and "阿强(?)" in labels
        uid2, _ = idx.resolve("阿明@999999", allowed_uids=idx.uids_in_groups([10001]))
        assert uid2 == 20001
        uid3, _ = idx.resolve("旧称B")
        assert uid3 is None or uid3 == 20001
        block = await identity_prompt_block(store, {20001})
        assert "阿明(?)" in block and "阿强(?)" in block
    finally:
        await store.close()


def test_identity_index_disambiguates_and_ignores_generic():
    idx = IdentityIndex()
    idx.add(1, "alpha")
    idx.add(2, "alpha")
    uid, reason = idx.resolve("alpha")
    assert uid is None
    assert "好几个人" in reason
    idx.add(3, "群主")
    assert idx.resolve("群主")[0] is None


def test_prompts_include_alias_block():
    review = build_memory_review_prompt(
        subject_name="阿强(?)",
        subject_qq=20001,
        memories="",
        threads="",
        reasons="conflict",
        subject_aliases="阿明(?)、阿珍",
    )
    assert "同一个人" in review and "阿明(?)" in review
    scene = build_scene_memory_prompt(
        group_name="测试群",
        conversation="",
        aliases="- QQ 20001：阿珍 / 阿明(?) / 阿强(?)",
    )
    assert "称呼对照" in scene and "阿明(?)" in scene
