#!/usr/bin/env python3
"""Swap memory-v2 rebuilt tables from a shadow DB into the live DB atomically.

Keeps live messages, controls, counters, member tables, group notes and the
vector index; replaces all derived memory tables and refreshes profile
summaries.  Back up the live DB before running this.
"""

from __future__ import annotations

import argparse
import json
import sqlite3

TABLES = (
    "memory_links",
    "memory_evidence",
    "memory_review_queue",
    "memory_reviews",
    "thread_events",
    "memory_threads",
    "shared_experiences",
    "bot_commitments",
    "profile_facets",
    "memory_scenes",
    "person_memories",
    "person_relationships",
    "prospective_items",
    "memory_processed",
    "episodes",
    "memory_impressions",
    "followup_offers",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", default="./data/bot.db")
    parser.add_argument("--rebuild", default="./data/bot.v2rebuild.db")
    args = parser.parse_args()

    live = sqlite3.connect(args.live, timeout=60)
    live.execute("PRAGMA busy_timeout=60000")
    live.execute("ATTACH DATABASE ? AS human", (args.rebuild,))
    counts: dict[str, int] = {}
    live.execute("BEGIN IMMEDIATE")
    try:
        for table in TABLES:
            live.execute(f"DELETE FROM main.{table}")
            cur = live.execute(
                f"INSERT INTO main.{table} SELECT * FROM human.{table}"
            )
            counts[table] = max(0, int(cur.rowcount or 0))
        live.execute(
            """
            UPDATE main.profiles SET
                summary = COALESCE((SELECT r.summary FROM human.profiles r
                                    WHERE r.user_id = main.profiles.user_id), ''),
                nickname = COALESCE((SELECT r.nickname FROM human.profiles r
                                     WHERE r.user_id = main.profiles.user_id),
                                    nickname),
                aliases = COALESCE((SELECT r.aliases FROM human.profiles r
                                    WHERE r.user_id = main.profiles.user_id),
                                   aliases),
                group_ids = COALESCE((SELECT r.group_ids FROM human.profiles r
                                      WHERE r.user_id = main.profiles.user_id),
                                     group_ids),
                last_extracted_ts = MAX(last_extracted_ts, COALESCE(
                    (SELECT r.last_extracted_ts FROM human.profiles r
                     WHERE r.user_id = main.profiles.user_id), 0)),
                updated_at = MAX(updated_at, COALESCE(
                    (SELECT r.updated_at FROM human.profiles r
                     WHERE r.user_id = main.profiles.user_id), 0)),
                facts = '[]'
            """
        )
        cur = live.execute(
            """INSERT OR IGNORE INTO main.profiles
               (user_id,nickname,facts,summary,last_extracted_ts,updated_at,
                group_ids,aliases,watermarks)
               SELECT user_id,nickname,'[]',summary,last_extracted_ts,
                      updated_at,group_ids,aliases,watermarks
               FROM human.profiles"""
        )
        counts["new_profiles"] = max(0, int(cur.rowcount or 0))
        live.commit()
    except Exception:
        live.rollback()
        raise
    finally:
        live.close()
    print(json.dumps({"swapped": counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
