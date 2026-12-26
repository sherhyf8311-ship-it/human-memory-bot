"""Read-only look at what the memory holds and how it is shaped.

No model call, no QQ: opens the live database in read-only mode. Run from the repository root and read the output as a file (a pipe through the Windows
console garbles the Chinese):

    python scripts/memory_report.py > memory_report.out
"""
import collections
import json
import re
import sqlite3

GROUP = 100001  # the group whose most active speakers are sampled
SINCE = 1796966400  # 2026-12-11 00:00 CST
PRIVATE = re.compile(
    r"恋爱|感情|暗恋|表白|前任|单身|身体|健康|血压|腰疼|发烧|感冒|家庭|父母|爸妈|学费|工资|多少钱|穷"
)

db = sqlite3.connect("file:./data/bot.db?mode=ro", uri=True)
db.row_factory = sqlite3.Row

profiles = db.execute("SELECT user_id, nickname, facts, summary FROM profiles").fetchall()
with_facts = 0
keys = collections.Counter()
stamps = collections.Counter()
summary_lengths = []
lengths = []
private = collections.Counter()
all_facts: dict[int, list[dict]] = {}
for row in profiles:
    try:
        facts = json.loads(row["facts"] or "[]")
    except ValueError:
        facts = []
    all_facts[int(row["user_id"])] = facts
    if facts:
        with_facts += 1
    if row["summary"]:
        summary_lengths.append(len(row["summary"]))
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        key = str(fact.get("key") or "")
        value = str(fact.get("value") or "")
        keys[key] += 1
        lengths.append(len(value))
        match = re.search(r"（(\d+)-(\d+)听到）\s*$", value)
        if match:
            stamps[f"{match.group(1)}-{match.group(2)}"] += 1
        if PRIVATE.search(key + value):
            private[key] += 1
lengths.sort()
total = len(lengths)

print(f"profiles={len(profiles)} with_facts={with_facts} facts={total} "
      f"with_summary={len(summary_lengths)} summary_len_avg="
      f"{sum(summary_lengths) // max(1, len(summary_lengths))}")
print(f"distinct keys={len(keys)} top keys={keys.most_common(20)}")
print(f"time-stamped facts={sum(stamps.values())} by day={stamps.most_common(6)}")
if total:
    print(f"fact length: median={lengths[total // 2]} p90={lengths[int(total * 0.9)]} "
          f"over60={sum(1 for n in lengths if n > 60)} over80={sum(1 for n in lengths if n > 80)} "
          f"over120={sum(1 for n in lengths if n > 120)}")
print(f"private-in-kind facts={sum(private.values())} by key={private.most_common(12)}")

print(f"\n=== most active speakers of group {GROUP}, as stored ===")
active = db.execute(
    "SELECT user_id, MAX(nickname) AS nick, COUNT(*) AS n FROM messages "
    "WHERE group_id=? AND is_bot=0 AND ts>=? GROUP BY user_id ORDER BY n DESC LIMIT 6",
    (GROUP, SINCE),
).fetchall()
for item in active:
    facts = all_facts.get(int(item["user_id"]), [])
    row = db.execute(
        "SELECT summary FROM profiles WHERE user_id=?", (item["user_id"],)
    ).fetchone()
    summary = row["summary"] if row else ""
    print(f"-- {item['nick'][:8]} ({item['n']} msgs): {len(facts)} facts | 概括：{summary[:90]}")
    for fact in facts[:8]:
        print(f"     {fact.get('key')}：{str(fact.get('value'))[:70]}")

print("\n=== latest group notes ===")
for note in db.execute(
    "SELECT date, summary FROM group_notes WHERE group_id=? ORDER BY id DESC LIMIT 2",
    (GROUP,),
):
    print(f"[{note['date']}] {note['summary'][:200]}")

print("\n=== tables and row counts ===")
for table in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
    count = db.execute(f"SELECT COUNT(*) FROM {table['name']}").fetchone()[0]
    print(f"  {table['name']}: {count}")
