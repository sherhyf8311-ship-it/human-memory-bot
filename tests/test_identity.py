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
                100022,
                "小刚(?)",
                "[]",
                "",
                0,
                0,
                "[100001]",
                '["小明(?)", "小刚", "小明@100035", "哦嘞嘞哦啦啦"]',
            ),
        )
        await store.db.commit()
        await store.touch_member(
            100001,
            100022,
            qq_nickname="小刚",
            card="小刚(?)",
            ts=100,
        )
        await store.db.execute(
            "UPDATE member_names SET names=? WHERE group_id=? AND user_id=?",
            (
                '["小刚", "小明(?)", "小刚(?)"]',
                100001,
                100022,
            ),
        )
        await store.db.commit()
        setattr(store, "_identity_cache", None)
        idx = await get_identity_index(store)
        uid, labels = idx.resolve("小明", allowed_uids=idx.uids_in_groups([100001]))
        assert uid == 100022
        assert "小明(?)" in labels and "小刚(?)" in labels
        uid2, _ = idx.resolve("小明@100035", allowed_uids=idx.uids_in_groups([100001]))
        assert uid2 == 100022
        uid3, _ = idx.resolve("小团子")
        assert uid3 is None or uid3 == 100022
        block = await identity_prompt_block(store, {100022})
        assert "小明(?)" in block and "小刚(?)" in block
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
        subject_name="小刚(?)",
        subject_qq=100022,
        memories="",
        threads="",
        reasons="conflict",
        subject_aliases="小明(?)、小刚",
    )
    assert "同一个人" in review and "小明(?)" in review
    scene = build_scene_memory_prompt(
        group_name="示例群",
        conversation="",
        aliases="- QQ 100022：小刚 / 小明(?) / 小刚(?)",
    )
    assert "称呼对照" in scene and "小明(?)" in scene
