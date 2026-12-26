"""Self-run groups: the bot is the group owner and manages it herself.

The model decides *what* to do inside its normal turn (the "manage" list of
the decision JSON, see MANAGE_RULES). This module decides *whether it may*:
nothing reaches QQ before it passed the guardrails below.

- only groups in MANAGE_GROUP_IDS, and only while management is not paused;
- the owner, the bot's admins and the bot itself can never be muted, kicked,
  demoted or renamed (the bot may still rename herself);
- a target must be a current member of that group;
- per-action caps (mutes per hour, kicks per day, ...) and a mute-length cap.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import re
import secrets
import time
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Literal

from .management_intent import IntentContext, Receipt, Receipts, compact


@dataclass(frozen=True)
class ActionResult:
    """One input item. Only success/already_satisfied confirm completion.

    action is normalized, done keeps the
    legacy run() string, duplicate_of refers to an earlier input index.
    unknown means delivery may have happened and must not be retried blindly.
    """

    index: int
    group_id: int
    action: dict[str, Any]
    status: Literal["success", "already_satisfied", "refused", "failed", "unknown"]
    reason: str = ""
    done: str | None = None
    duplicate_of: int | None = None
    receipt_id: str = ""


# Per-task transport observations, including join decisions.
_execution: ContextVar[dict[str, str] | None] = ContextVar(
    "manage_execution", default=None
)


def _outcome(status: str, reason: str) -> None:
    current = _execution.get()
    if current is not None:
        current.update(status=status, reason=reason)


from .memory.parse import usable_name
from .prompts import has_bad_phrase
from .safety import is_blocked

log = logging.getLogger(__name__)

HOUR = 3600.0
DAY = 86400.0
MEMBER_CACHE_SECONDS = 600.0

TARGET_ACTIONS = {
    "mute": "mute",
    "ban": "mute",
    "禁言": "mute",
    "unmute": "unmute",
    "unban": "unmute",
    "解禁": "unmute",
    "kick": "kick",
    "踢": "kick",
    "admin": "admin",
    "unadmin": "unadmin",
    "card": "card",
    "title": "title",
    "头衔": "title",
    "称号": "title",
}

# Acts about the group itself: no target to look up.
GROUP_ACTIONS = {
    "notice": "notice",
    "群公告": "notice",
    "公告": "notice",
    "announce": "notice",
    "announcement": "notice",
    "unnotice": "unnotice",
    "删公告": "unnotice",
    "delete_notice": "unnotice",
}
NOTICE_MAX_CHARS = 600
NOTICE_MAX_PER_DAY = 3
SPAM_BURST = 6  # messages in one minute
SPAM_REPEATS = 4  # identical messages in ten minutes
WHOLE_BAN_ACTIONS = frozenset({"whole_ban", "whole_mute", "全员禁言"})
# QQ's own hard ceiling for one group mute (30 days). Autonomous mutes are no
# longer capped to one minute; only QQ's ceiling applies to any mute.
QQ_MAX_MUTE_MINUTES = 30 * 24 * 60
# What her self-defence powers cover when that is all a turn grants her
# (any group where QQ says she has owner/admin power, outside her explicit
# manage groups and outside the owner's own turns there).
DEFENSE_WORDS = frozenset(
    {"mute", "ban", "禁言", "unmute", "unban", "解禁", "card", "title", "头衔", "称号"}
)


# Someone asking to be let into a group. True = approve, False = turn away.
JOIN_ACTIONS = {
    "approve": True,
    "accept": True,
    "reject": False,
    "refuse": False,
}
JOIN_MAX_PER_DAY = 20
# Having heard someone talk this much, in another of her groups, is knowing
# them. A name on a roster she never heard a word from is not.
KNOWN_MIN_MESSAGES = 3
# A kept request younger than this is not second-guessed against QQ's list:
# the list can lag a moment behind the event.
LIST_SETTLE_SECONDS = 120.0
# An application text that reads as advertising: turned away without asking
# anyone, whatever the policy.
AD_WORDS = (
    "刷单",
    "兼职",
    "日结",
    "加微信",
    "加v",
    "加vx",
    "加我v",
    "贷款",
    "借钱",
    "下款",
    "博彩",
    "网赌",
    "赌博",
    "彩票",
    "时时彩",
    "红包",
    "代理",
    "营销",
    "推广",
    "引流",
    "代练",
    "外挂",
    "约炮",
    "裸聊",
    "上门",
    "赚钱",
    "招聘",
    "诚招",
    "群发",
    "广告",
    "加q",
    "加qq",
    "免费送",
    "返利",
    "提现",
    "http://",
    "https://",
    "t.cn/",
)


def _is_ad_spam(text: str | None) -> bool:
    """Whether an application text reads as advertising."""
    if not text:
        return False
    lowered = str(text).lower()
    return any(word in lowered for word in AD_WORDS)


def _notice_text(action: dict[str, Any], settings: Any) -> str:
    """The announcement's words, or "" when they may not go out: empty, too
    long, JSON or a QQ number (never read out, least of all pinned for a
    whole group), a blocked phrase, or an AI self-reference."""
    raw = action.get("text")
    if raw is None:
        raw = action.get("content") or action.get("notice") or action.get("msg")
    text = str(raw or "").replace("\r", "").strip()
    # She may well start with the label; QQ shows it inside the announcement.
    text = re.sub(r"^(?:群)?公告[:：]\s*", "", text).strip()
    if not text or len(text) > NOTICE_MAX_CHARS:
        return ""
    if text.startswith(("{", "[", "```")):
        return ""
    if re.search(r"\d{5,}", text) or "@全体" in text or "@所有人" in text:
        return ""
    if is_blocked(
        text, getattr(settings, "blocked_keyword_list", ())
    ) or has_bad_phrase(text):
        return ""
    return text


def _to_int(value: Any) -> int:
    text = str(value if value is not None else "").strip()
    if not text:
        return 0
    try:
        number = float(text)
    except (ValueError, OverflowError):
        return 0
    return int(number) if math.isfinite(number) and number.is_integer() else 0


def _to_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in ("true", "1", "yes", "on", "是", "开")


def _minutes_of(action: dict[str, Any]) -> float:
    raw = action.get("minutes", action.get("duration", 5))
    if isinstance(raw, bool):
        raise TypeError("invalid_duration")
    try:
        return float(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid_duration") from None


def _normalize(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TypeError("invalid_action")
    action = dict(raw)
    if action.get("intent") not in ("requested", "delegated", "autonomous"):
        raise ValueError("invalid_intent")
    source = action.setdefault("source", 0)
    if (
        type(source) is not int
        or source < 0
        or (not source and action["intent"] != "autonomous")
    ):
        raise ValueError("invalid_source")
    if "followup" in action:
        rid = action["followup"]
        if (
            not isinstance(rid, str)
            or len(rid) != 24
            or any(c not in "0123456789abcdef" for c in rid)
        ):
            raise ValueError("invalid_followup")
    if (
        action.get("qq") is not None
        and action.get("user_id") is not None
        and _to_int(action["qq"]) != _to_int(action["user_id"])
    ):
        raise ValueError("conflicting_target")
    if (
        "minutes" in action
        and "duration" in action
        and _minutes_of({"minutes": action["minutes"]})
        != _minutes_of({"duration": action["duration"]})
    ):
        raise ValueError("conflicting_duration")
    if (
        "on" in action
        and "enable" in action
        and _to_bool(action["on"], True) != _to_bool(action["enable"], True)
    ):
        raise ValueError("conflicting_switch")
    if action.get("do") and action.get("action"):
        alternative = dict(action)
        alternative.pop("do")
        primary = dict(action)
        primary.pop("action")
        if _normalize(primary)["do"] != _normalize(alternative)["do"]:
            raise ValueError("conflicting_action")
    do = str(action.get("do") or action.get("action") or "").strip().lower()
    do = TARGET_ACTIONS.get(do, GROUP_ACTIONS.get(do, do))
    if do in WHOLE_BAN_ACTIONS:
        do = "whole_ban"
    if do in ("rename", "group_name", "群名"):
        do = "name"
    if do in JOIN_ACTIONS:
        do = "approve" if JOIN_ACTIONS[do] else "reject"
    if do not in set(TARGET_ACTIONS.values()) | set(GROUP_ACTIONS.values()) | {
        "whole_ban",
        "name",
        "approve",
        "reject",
    }:
        raise ValueError("unknown_action")
    action["do"] = do
    action.pop("action", None)
    if do in TARGET_ACTIONS.values() or do in ("approve", "reject"):
        action["qq"] = _to_int(action.get("qq", action.get("user_id")))
        action.pop("user_id", None)
        if not 0 < action["qq"] < 2**63:
            raise ValueError("invalid_target")
    if do == "mute":
        minutes = _minutes_of(action)
        if not math.isfinite(minutes):
            raise ValueError("invalid_duration")
        action["minutes"] = minutes
        action.pop("duration", None)
        if minutes <= 0:
            action["do"] = "unmute"
            action.pop("minutes")
    if do == "whole_ban":
        raw_on = action.get("on", action.get("enable", True))
        if not isinstance(raw_on, bool) and str(raw_on).strip().lower() not in {
            "true",
            "false",
            "1",
            "0",
            "yes",
            "no",
            "on",
            "off",
            "是",
            "否",
            "开",
            "关",
        }:
            raise ValueError("invalid_switch")
        action["on"] = _to_bool(raw_on, True)
        action.pop("enable", None)
    for kind, field, aliases in (
        ("card", "card", ("nickname", "name")),
        ("title", "title", ("special_title",)),
        ("name", "name", ("group_name",)),
        ("notice", "text", ("content", "notice", "msg")),
        ("unnotice", "id", ("notice_id",)),
    ):
        if do == kind:
            value = action.get(field)
            if value is None:
                value = next((action[k] for k in aliases if k in action), None)
            if value is not None:
                action[field] = str(value).strip()
            for alias in aliases:
                action.pop(alias, None)
    if do == "notice":
        action["confirm"] = _to_bool(action.get("confirm"), False)
    fields = {
        "card": "card",
        "title": "title",
        "name": "name",
        "notice": "text",
        "unnotice": "id",
        "mute": "minutes",
        "whole_ban": "on",
    }
    keep = {"do", "intent", "source", "followup", fields.get(action["do"])}
    if do in TARGET_ACTIONS.values() or do in ("approve", "reject"):
        keep.add("qq")
    if do in TARGET_ACTIONS.values():
        target_name = action.get("target_name")
        if not isinstance(target_name, str) or not target_name.strip():
            raise ValueError("target_name_required")
        action["target_name"] = target_name.strip()
        keep.add("target_name")
    if do == "notice":
        keep.add("confirm")
    return {k: v for k, v in action.items() if k in keep}


def _action_key(action: dict[str, Any]) -> tuple[Any, ...]:
    kind = action["do"]
    fields = {
        "mute": ("qq", "minutes"),
        "unmute": ("qq",),
        "kick": ("qq",),
        "admin": ("qq",),
        "unadmin": ("qq",),
        "card": ("qq", "card"),
        "title": ("qq", "title"),
        "name": ("name",),
        "whole_ban": ("on",),
        "notice": ("text", "confirm"),
        "unnotice": ("id",),
        "approve": ("qq",),
        "reject": ("qq",),
    }
    return (kind, *(action.get(k) for k in fields[kind]))


class GroupManager:
    """Guardrails and execution for the groups she runs."""

    def __init__(self, settings: Any, client: Any, store: Any) -> None:
        self.settings = settings
        self.client = client
        self.store = store
        # (group, kind) -> when each action ran; feeds the per-action caps.
        self._history: dict[tuple[int, str], list[float]] = {}
        # group -> (fetched_at, {user_id: role}, came_from_QQ)
        self._members: dict[int, tuple[float, dict[int, str], bool]] = {}
        self._paused: bool | None = None
        self._member_labels: dict[int, dict[int, tuple[str, str]]] = {}
        self._receipts = Receipts(store)
        self._locks: dict[int, asyncio.Lock] = {}
        # group -> when QQ was last asked who is waiting at the door.
        self._joins_synced: dict[int, float] = {}
        # (group, applicant) -> internal trust reference for pending requests.
        self._join_trust: dict[tuple[int, int], str] = {}
        # (group, applicant) -> last time admins were alerted about them.
        self._join_alerted: dict[tuple[int, int], float] = {}

    # ---------- scope ----------

    def mode(self, group_id: int) -> str:
        """ "auto" = a group she runs and judges herself; "command" = the same
        powers but only when the owner tells her; "" = not hers to manage."""
        if not self.settings.manage_enabled:
            return ""
        group_id = int(group_id)
        if group_id in self.settings.manage_group_set:
            return "auto"
        if group_id in self.settings.manage_command_group_set:
            return "command"
        return ""

    def active(self, group_id: int) -> bool:
        """Whether this is a group she manages (settings only; pause is async)."""
        return bool(self.mode(group_id))

    async def has_power(self, group_id: int) -> bool:
        """Whether QQ's own list says she holds owner or admin power in this
        group. Only the live list counts — the store's role hints are chat
        evidence, not authority."""
        fetch = getattr(self.client, "group_member_list", None)
        if fetch is None:
            return False
        try:
            data = await fetch(int(group_id))
        except Exception:  # noqa: BLE001 - no list, no power
            return False
        me = _to_int(getattr(self.client, "self_id", 0))
        for item in data or []:
            if not isinstance(item, dict):
                continue
            if _to_int(item.get("user_id")) == me and str(item.get("role") or "") in (
                "owner",
                "admin",
            ):
                return True
        return False

    async def turn_authority(
        self, group_id: int, owner_speaking: bool
    ) -> tuple[str, bool]:
        """What this turn gives her: ("auto"/"command"/"", defense-only?).

        Her explicit manage groups work as before. Everywhere else, when
        MANAGE_EVERYWHERE is on and QQ says she holds power there, she gets
        her self-defence powers on her own judgment — and a full management
        turn when the owner himself speaks.
        """
        m = self.mode(group_id)
        if m == "auto":
            return "auto", False
        if m == "command":
            return "command", not owner_speaking
        if (
            self.settings.manage_enabled
            and getattr(self.settings, "manage_everywhere", False)
            and await self.has_power(group_id)
        ):
            return "auto", not owner_speaking
        return "", False

    async def paused(self) -> bool:
        if self._paused is None:
            try:
                self._paused = (await self.store.meta_get("manage_paused")) == "1"
            except Exception:  # noqa: BLE001 - a broken meta table is not a pause
                self._paused = False
        return self._paused

    async def set_paused(self, value: bool) -> None:
        self._paused = bool(value)
        await self.store.meta_set("manage_paused", "1" if value else "0")
        log.info("manage %s", "paused" if value else "resumed")

    def _protected(self) -> set[int]:
        ids = set(self.settings.owner_set) | set(self.settings.admin_qq_set)
        me = _to_int(getattr(self.client, "self_id", 0))
        if me:
            ids.add(me)
        return ids

    # ---------- members ----------

    async def members(
        self, group_id: int, *, fresh: bool = False
    ) -> tuple[dict[int, str], bool]:
        """({user_id: role}, came_from_QQ). Cached briefly for callers that
        do not ask for a fresh roster; permissions, prompts and admin
        alerts pass fresh=True so a revoked admin takes effect immediately."""
        group_id = int(group_id)
        cached = self._members.get(group_id)
        now = time.monotonic()
        if not fresh and cached and now - cached[0] < MEMBER_CACHE_SECONDS:
            return cached[1], cached[2]
        roles: dict[int, str] = {}
        labels: dict[int, tuple[str, str]] = {}
        live = False
        fetch = getattr(self.client, "group_member_list", None)
        if fetch is not None:
            try:
                data = await fetch(group_id)
            except Exception:  # noqa: BLE001
                data = None
            for item in data or []:
                if not isinstance(item, dict):
                    continue
                user_id = _to_int(item.get("user_id"))
                if user_id:
                    roles[user_id] = str(item.get("role") or "member")
                    labels[user_id] = (
                        str(item.get("card") or "").strip(),
                        str(item.get("nickname") or "").strip(),
                    )
            live = bool(roles)
        self._member_labels[group_id] = labels
        if not roles:
            # QQ gave no list: what the store knows about this group instead.
            try:
                for user_id, _names in await self.store.all_member_names_for(group_id):
                    roles.setdefault(int(user_id), "member")
                for user_id, role in (
                    await self.store.member_roles_for(group_id)
                ).items():
                    roles[int(user_id)] = str(role)
            except Exception:  # noqa: BLE001
                roles = {}
        if roles:
            self._members[group_id] = (now, roles, live)
        return roles, live

    async def roster(self, group_id: int) -> str:
        """Member lines for the prompt: 名字【QQ号】（身份）."""
        roles, _live = await self.members(group_id, fresh=True)
        if not roles:
            return ""
        names: dict[int, list[str]] = {}
        try:
            names = {
                int(user_id): [str(n) for n in listed]
                for user_id, listed in await self.store.all_member_names_for(
                    int(group_id)
                )
            }
        except Exception:  # noqa: BLE001 - names are a nicety
            names = {}
        protected = self._protected()
        me = _to_int(getattr(self.client, "self_id", 0))
        # When the list is too long to show whole, recent speakers come first.
        last_seen: dict[int, int] = {}
        try:
            for row in await self.store.db.execute_fetchall(
                "SELECT user_id, last_seen FROM member_names WHERE group_id=?",
                (int(group_id),),
            ):
                last_seen[int(row["user_id"])] = int(row["last_seen"] or 0)
        except Exception:  # noqa: BLE001 - ordering is a nicety
            last_seen = {}
        rank = {"owner": 0, "admin": 1}
        lines: list[str] = []
        for user_id, role in sorted(
            roles.items(),
            key=lambda kv: (rank.get(kv[1], 2), -last_seen.get(kv[0], 0), kv[0]),
        ):
            listed = names.get(user_id) or []
            nickname = listed[0] if listed else ""
            card = listed[1] if len(listed) > 1 else ""
            name = card or nickname or "（没说过话的成员）"
            if not usable_name(name):
                # A card like "." names nobody: the model could not match
                # "小蓝" to this QQ号. Any other name the person goes by.
                name = await self._known_as(group_id, user_id, listed[2:]) or name
            # Prefer the same live labels that will be checked at execution time.
            current = self._member_labels.get(group_id, {}).get(user_id, ())
            name = next((label for label in current if usable_name(label)), name)
            tags: list[str] = []
            if user_id == me:
                tags.append("你")
            elif role == "admin":
                tags.append("管理员")
            if user_id in set(self.settings.owner_set):
                tags.append("主人")
            if (
                user_id in protected
                and user_id != me
                and getattr(self.settings, "manage_protect_owner", True)
            ):
                tags.append("不能动")
            if (
                role == "admin"
                and user_id != me
                and roles.get(me) != "owner"
                and "不能动" not in tags
            ):
                # As an admin she outranks no other admin: QQ would accept the
                # packet and drop it. Mark them so the model never picks one.
                tags.append("不能动")
            suffix = f"（{'，'.join(tags)}）" if tags else ""
            lines.append(f"- {name}【{user_id}】{suffix}")
        return "\n".join(lines[:80])

    async def _known_as(self, group_id: int, user_id: int, older: list[str]) -> str:
        """A usable name for someone whose card and nickname are junk: an
        earlier name from this group, else an alias the memory holds."""
        for candidate in older:
            if usable_name(candidate):
                return candidate
        fetch = getattr(self.store, "get_profile", None)
        if fetch is None:
            return ""
        try:
            profile = await fetch(user_id)
        except Exception:  # noqa: BLE001 - a name is a nicety
            return ""
        if not profile or set(getattr(profile, "group_ids", ())) != {group_id}:
            return ""
        for candidate in [
            getattr(profile, "nickname", ""),
            *(getattr(profile, "aliases", None) or []),
        ]:
            if usable_name(str(candidate)):
                return str(candidate)
        return ""

    # ---------- execution ----------

    async def run_owner_order(self, group_id: int, owner_text: str) -> list[str]:
        return []

    async def run_owner_order_results(
        self, group_id: int, owner_text: str
    ) -> list[ActionResult]:
        return []

    async def recent_receipts(
        self, group_id: int, limit: int = 3
    ) -> list[ActionResult]:
        records = await self._receipts.recent(group_id, int(time.time()))
        return [
            ActionResult(
                -1, group_id, dict(r.action), r.status, r.reason, receipt_id=r.rid
            )
            for r in records
            if r.status != "refused"
            and r.requester
            and r.action.get("intent") in ("requested", "delegated")
        ][: max(0, limit)]

    async def run(
        self,
        group_id: int,
        actions: list[dict[str, Any]],
        owner_text: str = "",
        request_text: str = "",
        *,
        context: IntentContext | None = None,
    ) -> list[str]:
        """Legacy successful receipts. Detailed callers should use run_results."""
        results = await self.run_results(
            group_id, actions, owner_text, request_text, context=context
        )
        return [
            r.done
            for r in results
            if r.done
            and r.duplicate_of is None
            and r.status in ("success", "already_satisfied")
        ]

    async def run_results(
        self,
        group_id: int,
        actions: list[dict[str, Any]],
        owner_text: str = "",
        request_text: str = "",
        *,
        context: IntentContext | None = None,
        prior_results: list[ActionResult] | None = None,
    ) -> list[ActionResult]:
        """Only trusted turn metadata may confer authority; text is legacy input."""
        if not actions:
            return []
        group_id = int(group_id)
        async with self._locks.setdefault(group_id, asyncio.Lock()):
            return await self._run_locked(
                group_id, actions, context, prior_results or []
            )

    def _permission(self, mode, defense, ordered, action, source, records, single):
        intent = action["intent"]
        if action["source"] and not source:
            return "invalid_source"
        if intent == "delegated" and (
            action["do"] != "mute" or not 1 <= action["minutes"] <= 5
        ):
            return "delegation_scope"
        if not ordered:
            if mode == "command" and intent != "autonomous":
                return "owner_authorization"
            if defense and action["do"] not in DEFENSE_WORDS:
                return "owner_authorization"
            if action["do"] == "whole_ban" and action["on"]:
                return "owner_authorization"
        if action["do"] == "notice" and intent != "requested":
            return "notice_not_requested"
        if "followup" in action:
            old = next((r for r in records if r.rid == action["followup"]), None)
            if (
                not single
                or not ordered
                or intent != "requested"
                or not old
                or old.requester != source.user_id
                or old.same_source(source)
                or old.status in ("unknown", "refused")
                or old.action.get("intent") == "autonomous"
                or any(
                    r.action.get("followup") == old.rid and r.status != "refused"
                    for r in records
                )
            ):
                return "invalid_followup"
            undo = (
                old.action["do"] == "mute"
                and action["do"] == "unmute"
                and old.action["qq"] == action["qq"]
            ) or (
                old.action["do"] == action["do"] == "whole_ban"
                and old.action["on"]
                and not action["on"]
            )
            retry = old.status == "failed" and _action_key(old.action) == _action_key(
                compact(action)
            )
            if not (undo or retry):
                return "invalid_followup"
        return ""

    async def _run_locked(self, group_id, actions, context, prior_results):
        mode, defense_only = await self.turn_authority(group_id, False)
        gate = "not_managed" if not mode else "paused" if await self.paused() else ""
        now = (
            context.now
            if isinstance(context, IntentContext) and type(context.now) is int
            else int(time.time())
        )
        records = await self._receipts.recent(group_id, now)
        results = []
        seen = {
            _action_key(r.action): r
            for r in prior_results
            if r.group_id == group_id and r.action
        }
        count = len(seen)
        for index, raw in enumerate(actions):
            rid = secrets.token_hex(12)
            source = None
            try:
                action = _normalize(raw)
            except (ValueError, TypeError, OverflowError) as exc:
                action = {}
                reason = (
                    str(exc)
                    if isinstance(exc, (ValueError, TypeError))
                    else "invalid_action"
                )
            else:
                if action["source"] and isinstance(context, IntentContext):
                    source = context.resolve(
                        group_id,
                        action["source"],
                        getattr(self.settings, "max_message_age_seconds", 180),
                    )
                ordered = bool(
                    source
                    and action["intent"] != "autonomous"
                    and source.user_id in self.settings.owner_set
                )
                defense = defense_only and not ordered
                reason = gate or self._permission(
                    mode,
                    defense,
                    ordered,
                    action,
                    source,
                    records,
                    len(actions) == 1,
                )
                if not reason and action["do"] == "mute":
                    # Deduplicate and report the effective duration, not an inflated request.
                    action["minutes"] = float(
                        max(1, min(round(action["minutes"]), QQ_MAX_MUTE_MINUTES))
                    )
                key = _action_key(action)
                if key in seen and not reason:
                    previous = seen[key]
                    results.append(
                        replace(
                            previous,
                            index=index,
                            action=action,
                            reason="duplicate",
                            duplicate_of=previous.index,
                        )
                    )
                    continue
                if count >= 3:
                    reason = "turn_limit"
                count += 1
            record = Receipt(
                rid,
                group_id,
                source.user_id if source else None,
                source.message_id if source else None,
                source.ts if source else None,
                now,
                compact(action),
                "unknown",
                "delivery_unknown",
            )
            if reason:
                result = ActionResult(index, group_id, action, "refused", reason)
            else:
                fingerprint = _action_key(record.action)
                previous = next(
                    (
                        r
                        for r in records
                        if r.status != "refused"
                        and _action_key(r.action) == fingerprint
                        and (r.same_source(source) or r.status == "unknown")
                    ),
                    None,
                )
                if previous:
                    result = ActionResult(
                        index,
                        group_id,
                        action,
                        previous.status,
                        "duplicate",
                        duplicate_of=-1,
                        receipt_id=previous.rid,
                    )
                    results.append(result)
                    seen[key] = result
                    continue
                # Persist uncertainty before sending so a lost final write cannot trigger a retry.
                await self._receipts.put(record)
                result = await self._execute(
                    index, group_id, action, mode, ordered, defense
                )
            result = replace(result, receipt_id=rid)
            record = replace(record, status=result.status, reason=result.reason)
            await self._receipts.put(record)
            records.insert(0, record)
            if action:
                seen[key] = result
            results.append(result)
        return results

    async def _execute(self, index, group_id, action, mode, ordered, defense):
        state = {"status": "refused", "reason": "guardrail"}
        token = _execution.set(state)
        what = None
        try:
            # Execution must always see QQ's current roles.
            roles, live = await self.members(group_id, fresh=True)
            if not live or not self._has_say(roles, live):
                state.update(status="refused", reason="live_permission")
            elif await self.paused():
                state.update(status="refused", reason="paused")
            else:
                what = await self._one(
                    group_id,
                    action,
                    roles,
                    live,
                    mode,
                    ordered,
                    defense,
                )
        except Exception:
            log.exception("manage action crashed group=%s", group_id)
            if state["status"] != "success":
                state.update(status="unknown", reason="execution_exception")
        finally:
            _execution.reset(token)
        status = (
            "already_satisfied"
            if what
            and action["do"] in ("admin", "unadmin")
            and what.endswith(":already")
            else "success"
            if what
            else state["status"]
        )
        return ActionResult(index, group_id, action, status, state["reason"], what)

    def _refuse(self, reason: str) -> None:
        """Record the real blocker so the reply can name it, not guess."""
        _outcome("refused", reason)

    def _allow(self, group_id: int, kind: str, limit: int, window: float) -> bool:
        now = time.time()
        times = [t for t in self._history.get((group_id, kind), []) if now - t < window]
        if len(times) >= max(0, int(limit)):
            log.info("manage capped group=%s kind=%s limit=%s", group_id, kind, limit)
            _outcome("refused", "capped")
            return False
        times.append(now)
        self._history[(group_id, kind)] = times
        return True

    async def _one(
        self,
        group_id: int,
        action: dict[str, Any],
        roles: dict[int, str],
        live: bool,
        mode: str,
        ordered: bool,
        defense: bool,
    ) -> str | None:
        do = str(action.get("do") or action.get("action") or "").strip().lower()
        if do in JOIN_ACTIONS:
            # An applicant is not a member yet: no member lookup for this one.
            return await self._join(group_id, action, mode, ordered, JOIN_ACTIONS[do])
        kind = TARGET_ACTIONS.get(do)
        settings = self.settings
        me = _to_int(getattr(self.client, "self_id", 0))

        group_kind = GROUP_ACTIONS.get(do)
        if group_kind == "notice":
            return await self._notice(group_id, action, roles, live, mode, ordered)
        if group_kind == "unnotice":
            return await self._unnotice(group_id, action, roles, live, mode, ordered)

        if kind:
            target = _to_int(
                action.get("qq")
                if action.get("qq") is not None
                else action.get("user_id")
            )
            if not target or target not in roles:
                log.info("manage skipped: %s target %s is not a member", do, target)
                return self._refuse("not_a_member")
            # Identity consistency only: never parse a request or infer its target here.
            label = action["target_name"].casefold()
            matches = {
                uid
                for uid, names in self._member_labels.get(group_id, {}).items()
                if any(name.casefold() == label for name in names)
            }
            if len(matches) > 1:
                return self._refuse("target_ambiguous")
            if matches != {target}:
                return self._refuse("target_mismatch")
            if do in ("title", "头衔", "称号"):
                # A label, not a punishment: it may go on anyone, the owner too.
                return await self._title(group_id, action, roles, live, target)
            if target in self._protected() and not (kind == "card" and target == me):
                untouchable = (
                    target == me
                    or kind in ("kick", "admin", "unadmin")
                    or bool(getattr(self.settings, "manage_protect_owner", True))
                )
                if untouchable:
                    log.info("manage refused: %s on protected %s", do, target)
                    return self._refuse("protected")
            me_role = roles.get(me)
            target_role = roles.get(target)
            punitive = kind in ("kick", "admin", "unadmin") or (
                kind == "mute" and _minutes_of(action) > 0
            )
            if punitive and target_role == "owner":
                log.info("manage refused: %s on group owner %s", do, target)
                return self._refuse("target_owner")
            if punitive and target_role == "admin" and me_role != "owner":
                # An admin cannot punish another admin. QQ accepts the packet
                # but silently drops it, so the receipt alone would lie.
                log.info(
                    "manage refused: %s on admin %s (bot is %s)",
                    do,
                    target,
                    me_role,
                )
                return self._refuse("admin_on_admin")
            if kind == "card" and target != me:
                # Nicknames of the group owner / fellow admins are off-limits
                # to an admin bot, matching the 「不能动」 rule in the roster.
                # Ask QQ directly again: a role change seconds ago must win
                # over any cached member list.
                live_role, _joined = await self._member_in_group(group_id, target)
                effective_role = live_role or target_role
                if effective_role == "owner":
                    log.info("manage refused: card on group owner %s", target)
                    return self._refuse("target_owner")
                if effective_role == "admin" and me_role != "owner":
                    log.info(
                        "manage refused: card on admin %s (bot is %s)",
                        target,
                        me_role,
                    )
                    return self._refuse("admin_on_admin")
            if mode == "command" and not ordered and not defense:
                # Not the owner's word, nor her own lightest self-defence
                # (defense turns bypass this gate but are already limited to
                # mute/unmute/card/title by the run() filter).
                log.info(
                    "manage refused in a command group: %s on %s without the "
                    "owner's word",
                    do,
                    target,
                )
                return self._refuse("owner_authorization")
            # When QQ's own list says she has no say here, she has no say.
            if live and roles.get(me) not in ("owner", "admin"):
                log.info("manage skipped: bot is %s here", roles.get(me))
                return self._refuse("live_permission")
            why = str(action.get("why") or action.get("reason") or "").strip()[:40]
            if kind == "mute":
                minutes = _minutes_of(action)
                if minutes > 0:
                    if not self._allow(
                        group_id, "mute", settings.manage_max_mutes_per_hour, HOUR
                    ):
                        return None
                    # Her own judgment and the owner's word both use the
                    # duration actually chosen; only QQ's 30-day ceiling clamps.
                    minutes = max(1, min(round(minutes), QQ_MAX_MUTE_MINUTES))
                    if await self._call(
                        "set_group_ban",
                        group_id,
                        {"user_id": target, "duration": minutes * 60},
                    ):
                        return self._done(
                            "mute", group_id, target, f"{minutes}min", why
                        )
                    return None

                # "minutes": 0 — the mute is meant to end
                kind = "unmute"
            if kind == "unmute":
                if not self._allow(group_id, "unmute", 20, HOUR):
                    return None
                if await self._call(
                    "set_group_ban", group_id, {"user_id": target, "duration": 0}
                ):
                    return self._done("unmute", group_id, target, "", why)
                return None
            if kind == "kick":
                if not ordered and not await self._spam_evidence(group_id, target):
                    return self._refuse("no_evidence")
                if not self._allow(
                    group_id, "kick", settings.manage_max_kicks_per_day, DAY
                ):
                    return None
                if await self._call(
                    "set_group_kick",
                    group_id,
                    {"user_id": target, "reject_add_request": False},
                ):
                    return self._done("kick", group_id, target, "", why)
                return None
            if kind in ("admin", "unadmin"):
                if not self._allow(
                    group_id,
                    "admin",
                    settings.manage_max_admin_changes_per_day,
                    DAY,
                ):
                    return None
                enable = kind == "admin"
                if (roles.get(target) == "admin") == enable or (
                    enable and roles.get(target) == "owner"
                ):
                    # Already as asked. Reported, not silent: the group is in
                    # the state the order wanted, so her line about it is true.
                    return self._done(kind, group_id, target, "already", why)
                if await self._call(
                    "set_group_admin", group_id, {"user_id": target, "enable": enable}
                ):
                    _outcome("unknown", "role_unverified")
                    applied = await self._confirm_role(
                        group_id, target, "admin" if enable else "member"
                    )
                    if applied is None:
                        return None
                    if not applied:
                        _outcome("failed", "qq_not_applied")
                        return None
                    _outcome("success", "executed")
                    roles[target] = "admin" if enable else "member"
                    return self._done(kind, group_id, target, "", why)
                return None
            # card
            if not self._allow(
                group_id,
                "card",
                settings.manage_max_card_changes_per_hour,
                HOUR,
            ):
                return None
            card = str(
                action.get("card") or action.get("nickname") or action.get("name") or ""
            ).strip()[:20]
            if not card:
                return self._refuse("bad_action")
            if await self._call(
                "set_group_card", group_id, {"user_id": target, "card": card}
            ):
                return self._done("card", group_id, target, card, why)
            return None

        if do in ("name", "rename", "group_name", "群名"):
            if not self._allow(
                group_id, "name", settings.manage_max_renames_per_day, DAY
            ):
                return None
            name = str(action.get("name") or action.get("group_name") or "").strip()[
                :30
            ]
            if not name:
                return self._refuse("bad_action")
            if await self._call("set_group_name", group_id, {"group_name": name}):
                return self._done("name", group_id, 0, name, "")
            return None

        if do in WHOLE_BAN_ACTIONS:
            enable = _to_bool(
                action.get("on") if "on" in action else action.get("enable"), True
            )
            if enable and not ordered:
                # Muting a whole group is a heavy hand: the owner's to order.
                # Lifting one is undoing, and is always hers.
                log.info(
                    "manage refused: whole_ban without the owner's word group=%s",
                    group_id,
                )
                return None
            if not self._allow(group_id, "whole_ban", 3, DAY):
                return None
            if await self._call("set_group_whole_ban", group_id, {"enable": enable}):
                return self._done(
                    "whole_ban", group_id, 0, "on" if enable else "off", ""
                )
            return None

        log.info("manage skipped: unknown action %r", do)
        return None

    # ---------- the door: join requests ----------

    def _join_policy(self) -> str:
        """known (default) / all / off; anything else reads as known."""
        policy = str(getattr(self.settings, "manage_join_policy", "known") or "")
        policy = policy.strip().lower()
        return policy if policy in ("off", "known", "all") else "known"

    async def heard_elsewhere(self, group_id: int, user_id: int) -> int:
        """How much this person has said in the other groups she is in. A
        name on some roster is not knowing someone; having heard them talk
        is."""
        count = getattr(self.store, "count_messages_elsewhere", None)
        if count is None:
            return 0
        try:
            return int(await count(int(group_id), int(user_id)))
        except Exception:  # noqa: BLE001 - unknown is a stranger
            return 0

    async def _keep_listed(self, group_id: int | None = None) -> None:
        """Copy what QQ lists as waiting into the store, so requests that
        arrived before she kept them (or while she was down) are hers to
        decide too. A kept request QQ no longer lists was settled elsewhere:
        by another admin, or it ran out."""
        fetch = getattr(self.client, "pending_join_requests", None)
        add = getattr(self.store, "add_join_request", None)
        if fetch is None or add is None:
            return
        try:
            listed = await fetch()
        except Exception:  # noqa: BLE001 - the kept list still stands
            return
        if listed is None:
            # QQ did not answer: nothing can be told about what is kept.
            return
        waiting: set[tuple[int, int]] = set()
        for item in listed:
            try:
                listed_group = int(item["group_id"])
                seq, user_id = int(item["seq"]), int(item["user_id"])
            except (KeyError, TypeError, ValueError):
                continue
            if not seq or not user_id:
                continue
            if group_id is not None and listed_group != int(group_id):
                continue
            waiting.add((listed_group, seq))
            try:
                await add(
                    listed_group,
                    seq,
                    user_id,
                    nickname=str(item.get("nickname") or ""),
                    comment=str(item.get("comment") or ""),
                )
            except Exception:
                log.exception("join request could not be kept group=%s", listed_group)
        kept = getattr(self.store, "pending_join_seqs", None)
        drop = getattr(self.store, "resolve_join_seq", None)
        if kept is None or drop is None:
            return
        now = time.time()
        try:
            rows = await kept(group_id)
        except Exception:  # noqa: BLE001 - the kept list still stands
            return
        for kept_group, seq, ts in rows:
            if (int(kept_group), int(seq)) in waiting or now - ts < LIST_SETTLE_SECONDS:
                continue
            await drop(int(kept_group), int(seq), "gone")

    async def _member_name(self, group_id: int, user_id: int) -> str:
        """A usable name of a member of this group ("" when there is none)."""
        try:
            qq_name, card, _names = await self.store.member_names_for(
                int(group_id), int(user_id)
            )
        except Exception:  # noqa: BLE001 - a name is a nicety
            return ""
        for candidate in (card, qq_name):
            if usable_name(str(candidate or "")):
                return str(candidate)
        return ""

    async def _door(
        self,
        group_id: int,
        user_id: int,
        *,
        comment: str,
        invitor_id: int,
        doubt: bool | None,
    ) -> tuple[str, str]:
        """What the rules alone say about someone at the door, and why:
        approve, reject, judge (the model's call, policy "all") or wait
        (the owner's). doubt is None for a request whose event never
        reached her (QQ's own list does not say whether it is risky)."""
        if self._join_policy() == "off":
            # The door is the owner's: nothing is decided here, either way.
            return "wait", "门不归她管"
        if _is_ad_spam(comment):
            return "reject", "广告"
        if doubt is not None:
            if invitor_id:
                return "approve", "群里的成员拉进来的"
            if await self.heard_elsewhere(group_id, user_id) >= KNOWN_MIN_MESSAGES:
                return "approve", "在别的群听过TA说话"
            if not doubt and self._join_policy() == "all":
                return "judge", ""
        if doubt:
            # QQ itself has doubts about this one.
            return "wait", "QQ觉得有风险"
        return "wait", "她没看清" if doubt is None else "不认识"

    def _spoken_name(self, name: str) -> str:
        """The applicant's name as she may say it aloud."""
        name = re.sub(r"\s+", " ", str(name or "")).strip()[:20]
        if (
            not usable_name(name)
            or re.search(r"\d{5,}", name)
            or "【" in name
            or has_bad_phrase(name)
            or is_blocked(name, getattr(self.settings, "blocked_keyword_list", ()))
        ):
            return "有个人"
        return name

    def door_line(self, kind: str, name: str = "") -> str:
        """What she says in the group about a request that waits for the
        owner, or an advertisement she turned away ("" when she has said
        enough about the door for one hour)."""
        if not self._allow(0, "join_line", 3, HOUR):
            return ""
        who = self._spoken_name(name)
        lines = {
            "wait": (
                f"{who}申请进群……我没见过这个人，主人你看放不放？",
                f"有个叫{who}的想进群。我不认识TA……主人定吧。",
                f"{who}想进群。我不认识这个人，先不放，主人说了算。",
            ),
            "doubt": (f"{who}申请进群，QQ说这个号有点问题……主人你来定吧。",),
            "recent": (
                f"{who}申请进群，我先压着没放，主人你看一下。",
                f"有个叫{who}的想进群，我先没放，主人确认一下吧。",
            ),
            "ad": (
                "有人申请进群，理由一看就是广告……我没放。",
                "门口来了个打广告的，想进群。拒掉了……",
            ),
        }[kind]
        return random.choice(lines)

    async def _member_in_group(
        self, group_id: int, user_id: int
    ) -> tuple[str, int | None]:
        """(role, join_time) from QQ's live member info, or ("", None) when
        they are not in the group. join_time is None if QQ did not include it."""
        info = getattr(self.client, "group_member_info", None)
        if info is not None:
            try:
                data = await info(int(group_id), int(user_id))
            except Exception:  # noqa: BLE001 - treat lookup failure as not a member
                return "", None
            if isinstance(data, dict):
                if not data:
                    return "", None
                role = str(data.get("role") or "member").strip().lower()
                joined = _to_int(data.get("join_time"))
                return role, (joined if joined > 0 else None)
            return ("member", None) if data else ("", None)
        lister = getattr(self.client, "group_member_list", None)
        if lister is None:
            return "", None
        try:
            members = await lister(int(group_id))
        except Exception:  # noqa: BLE001
            return "", None
        for item in members or []:
            if not isinstance(item, dict):
                continue
            try:
                if int(item.get("user_id") or 0) == int(user_id):
                    role = str(item.get("role") or "member").strip().lower()
                    joined = _to_int(item.get("join_time"))
                    return role, (joined if joined > 0 else None)
            except (TypeError, ValueError):
                continue
        return "", None

    async def _qq_level(self, user_id: int) -> int | None:
        """The applicant's QQ account level, or None if QQ did not answer."""
        lookup = getattr(self.client, "user_level", None)
        if lookup is not None:
            try:
                value = await lookup(int(user_id))
                return int(value) if value is not None else None
            except Exception:  # noqa: BLE001 - unknown level
                return None
        info_fn = getattr(self.client, "stranger_info", None)
        if info_fn is None:
            return None
        try:
            info = await info_fn(int(user_id))
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(info, dict):
            return None
        for key in ("level", "qq_level"):
            raw = info.get(key)
            if raw is not None and str(raw).strip().isdigit():
                return int(str(raw).strip())
        return None

    @staticmethod
    def _trust_reference(score: int, threshold: int, *, recent: bool = False) -> str:
        """Internal owner-facing trust hint; never spoken in the group."""
        if recent:
            return "待观察（近期加群）"
        if score >= threshold + 2:
            return "较高"
        if score >= threshold:
            return "达标"
        if score >= threshold - 1:
            return "偏低"
        return "较低"

    async def _membership_gate(
        self, group_id: int, user_id: int
    ) -> tuple[str, str] | None:
        """危险标准：白名单命中数 - 黑名单命中数 >= 阈值，并且 QQ 等级
        >= 下限，才算通过；否则拒绝。白名单群里的群主/管理员和特许白名单
        直接通过。近期刚加群的人不自动同意，加入参考群过多时交给主人并
        提醒管理员。Returns (approve/reject/wait, why), or None when no rule
        applies."""
        special = getattr(self.settings, "join_special_whitelist_set", set())
        if int(user_id) in special:
            log.info(
                "join risk standard group=%s applicant=%s -> approve (special whitelist)",
                group_id,
                user_id,
            )
            return "approve", "特许白名单"
        rules = getattr(self.settings, "join_risk_rule_map", {}) or {}
        rule = rules.get(int(group_id))
        if not rule:
            return None
        whitelist, blacklist, threshold, min_qq_level = rule
        hits: dict[int, str] = {}
        joins: dict[int, int | None] = {}
        for peer in sorted(whitelist | blacklist):
            role, joined = await self._member_in_group(peer, user_id)
            hits[peer] = role
            joins[peer] = joined
        role_peers = sorted(
            peer for peer in whitelist if hits.get(peer) in ("owner", "admin")
        )
        if role_peers:
            log.info(
                "join risk standard group=%s applicant=%s -> approve "
                "(whitelist group owner/admin %s)",
                group_id,
                user_id,
                role_peers,
            )
            return "approve", "白名单群管理员/群主"
        white_count = sum(1 for peer in whitelist if hits.get(peer))
        black_count = sum(1 for peer in blacklist if hits.get(peer))
        score = white_count - black_count
        threshold_i = int(threshold)
        recent_days = int(getattr(self.settings, "manage_join_recent_days", 7) or 0)
        recent_max = int(
            getattr(self.settings, "manage_join_recent_max_groups", 2) or 0
        )
        now_ts = int(time.time())
        recent_peers: list[int] = []
        if recent_days > 0:
            window = recent_days * 86400
            recent_peers = [
                peer
                for peer in sorted(whitelist | blacklist)
                if hits.get(peer)
                and joins.get(peer)
                and 0 <= now_ts - int(joins[peer]) <= window
            ]
        trust = self._trust_reference(
            score, threshold_i, recent=bool(recent_peers)
        )
        self._join_trust[(int(group_id), int(user_id))] = trust
        if recent_max > 0 and len(recent_peers) > recent_max:
            log.info(
                "join risk standard group=%s applicant=%s white=%s black=%s "
                "score=%s recent_joins=%s -> wait (rapid joins)",
                group_id,
                user_id,
                white_count,
                black_count,
                score,
                len(recent_peers),
            )
            return "wait", "近期加群过多"
        score_ok = score >= threshold_i
        qq_level = await self._qq_level(user_id)
        level_ok = (
            int(min_qq_level) <= 0
            or (qq_level is not None and qq_level >= int(min_qq_level))
        )
        passed = score_ok and level_ok
        if passed and recent_peers:
            log.info(
                "join risk standard group=%s applicant=%s score=%s threshold=%s "
                "recent_joins=%s -> wait (recent join)",
                group_id,
                user_id,
                score,
                threshold_i,
                len(recent_peers),
            )
            return "wait", "近期加群"
        level_text = "未知" if qq_level is None else str(qq_level)
        why = (
            f"危险标准 白名单{white_count}-黑名单{black_count}={score}"
            f"（阈值{threshold}），QQ等级{level_text}（需≥{min_qq_level}）；"
            f"信任参考 {trust}"
        )
        log.info(
            "join risk standard group=%s applicant=%s white=%s black=%s "
            "score=%s threshold=%s qq_level=%s min_qq_level=%s trust=%s -> %s",
            group_id,
            user_id,
            white_count,
            black_count,
            score,
            threshold,
            level_text,
            min_qq_level,
            trust,
            "approve" if passed else "reject",
        )
        return ("approve" if passed else "reject"), why

    async def _alert_join_admins(
        self, group_id: int, user_id: int, name: str
    ) -> None:
        """Warn the target group's admins about a rapid-join applicant. The
        message never mentions scores, reference groups or thresholds."""
        key = (int(group_id), int(user_id))
        now = time.time()
        if now - self._join_alerted.get(key, 0.0) < DAY:
            return
        send = getattr(self.client, "send_group_segments", None)
        if send is None:
            return
        if not self._allow(int(group_id), "join_alert", 3, HOUR):
            return
        try:
            roles, _live = await self.members(int(group_id), fresh=True)
        except Exception:  # noqa: BLE001 - still worth sending the warning
            roles = {}
        me = _to_int(getattr(self.client, "self_id", 0))
        admins = sorted(
            uid
            for uid, role in roles.items()
            if uid != me and role in ("owner", "admin")
        )
        spoken = self._spoken_name(name) if name else "有个人"
        lead = "刚才有人申请进群" if spoken == "有个人" else f"刚才 {spoken} 申请进群"
        text = (
            f"{lead}，我先压着没放；这位最近加群比较频繁，"
            "麻烦管理员们留意。"
        )
        segments: list[dict[str, Any]] = [
            {"type": "at", "data": {"qq": str(uid)}} for uid in admins
        ]
        if segments:
            segments.append({"type": "text", "data": {"text": "\n"}})
        segments.append({"type": "text", "data": {"text": text}})
        try:
            await send(int(group_id), segments)
            self._join_alerted[key] = now
            log.info(
                "join alert sent group=%s applicant=%s admins=%s",
                group_id,
                user_id,
                admins,
            )
        except Exception as exc:  # noqa: BLE001 - an alert must not break events
            log.warning(
                "join alert failed group=%s applicant=%s: %s",
                group_id,
                user_id,
                str(exc)[:160],
            )

    async def _live_member_roles(self, group_id: int) -> dict[int, str] | None:
        """A fresh {user_id: role} roster from QQ, or None when unavailable."""
        fetch = getattr(self.client, "group_member_list", None)
        if fetch is None:
            return None
        try:
            data = await fetch(int(group_id))
        except Exception:  # noqa: BLE001 - the report marks it unavailable
            return None
        if not isinstance(data, list):
            return None
        roles: dict[int, str] = {}
        for item in data:
            if not isinstance(item, dict):
                continue
            user_id = _to_int(item.get("user_id"))
            if user_id:
                roles[user_id] = str(item.get("role") or "member").strip().lower()
        return roles

    async def join_risk_report(
        self,
        group_id: int,
        rule: tuple[set[int], set[int], int, int] | None = None,
    ) -> dict[str, Any]:
        """Evaluate a join-risk rule against the target group's current
        members: average score, how many would pass/fail, and why. Uses live
        QQ member lists (the same membership data the door uses); an explicit
        rule lets the App test a draft threshold before saving it."""
        gid = int(group_id)
        if rule is None:
            rules = getattr(self.settings, "join_risk_rule_map", {}) or {}
            rule = rules.get(gid)
        if not rule:
            raise ValueError("这个群还没有入群危险标准")
        whitelist, blacklist, threshold, min_qq_level = rule
        threshold = int(threshold)
        min_qq_level = int(min_qq_level)
        special = set(
            getattr(self.settings, "join_special_whitelist_set", set()) or set()
        )
        target_roles = await self._live_member_roles(gid)
        if target_roles is None:
            raise ValueError("QQ 没有返回这个群的成员列表，请稍后再试")
        peer_ids = sorted(set(whitelist) | set(blacklist))
        sem = asyncio.Semaphore(4)

        async def load_peer(peer: int) -> tuple[int, dict[int, str] | None]:
            async with sem:
                return peer, await self._live_member_roles(peer)

        peer_roles: dict[int, dict[int, str]] = {}
        unavailable: list[int] = []
        for peer, roles in await asyncio.gather(*(load_peer(p) for p in peer_ids)):
            if roles is None:
                unavailable.append(peer)
            else:
                peer_roles[peer] = roles
        me = _to_int(getattr(self.client, "self_id", 0))
        members = [uid for uid in target_roles if uid != me]
        white_admin = {
            uid
            for peer in whitelist
            for uid, role in (peer_roles.get(peer) or {}).items()
            if role in ("owner", "admin")
        }
        details: list[dict[str, Any]] = []
        dist: dict[int, int] = {}
        direct_count = special_count = white_admin_count = 0
        raw_score_below = 0
        pending_level: list[int] = []
        for uid in members:
            white_hits = sum(
                1 for peer in whitelist if uid in (peer_roles.get(peer) or {})
            )
            black_hits = sum(
                1 for peer in blacklist if uid in (peer_roles.get(peer) or {})
            )
            score = white_hits - black_hits
            dist[score] = dist.get(score, 0) + 1
            if score < threshold:
                raw_score_below += 1
            is_special = uid in special
            is_whitelist_admin = uid in white_admin
            direct = is_special or is_whitelist_admin
            if direct:
                direct_count += 1
                if is_special:
                    special_count += 1
                elif is_whitelist_admin:
                    white_admin_count += 1
            elif score >= threshold and min_qq_level > 0:
                pending_level.append(uid)
            role = str(target_roles.get(uid) or "member").strip().lower()
            if role not in ("owner", "admin"):
                role = "member"
            details.append(
                {
                    "uid": uid,
                    "role": role,
                    "score": score,
                    "direct": direct,
                    "status": (
                        "direct"
                        if direct
                        else (
                            "score_fail"
                            if score < threshold
                            else ("pending_level" if min_qq_level > 0 else "pass")
                        )
                    ),
                }
            )
        level_fail = level_unknown = 0
        if pending_level:
            level_sem = asyncio.Semaphore(6)

            async def load_level(uid: int) -> tuple[int, int | None]:
                async with level_sem:
                    return uid, await self._qq_level(uid)

            levels = dict(
                await asyncio.gather(*(load_level(uid) for uid in pending_level))
            )
            by_uid = {item["uid"]: item for item in details}
            for uid in pending_level:
                value = levels.get(uid)
                if value is None:
                    level_fail += 1
                    level_unknown += 1
                    by_uid[uid]["status"] = "level_fail"
                elif value < min_qq_level:
                    level_fail += 1
                    by_uid[uid]["status"] = "level_fail"
                else:
                    by_uid[uid]["status"] = "pass"
        scores = [item["score"] for item in details]
        non_direct_scores = [item["score"] for item in details if not item["direct"]]
        direct_scores = [item["score"] for item in details if item["direct"]]
        fail_score = sum(1 for item in details if item["status"] == "score_fail")
        total = len(details)
        compliant = sum(
            1 for item in details if item["status"] in ("direct", "pass")
        )
        ordered = sorted(scores)
        if not ordered:
            median = 0.0
        elif len(ordered) % 2:
            median = float(ordered[len(ordered) // 2])
        else:
            mid = len(ordered) // 2
            median = (ordered[mid - 1] + ordered[mid]) / 2

        def avg(values: list[int]) -> float:
            return round(sum(values) / len(values), 2) if values else 0.0

        def passed(items: list[dict[str, Any]]) -> int:
            return sum(1 for item in items if item["status"] in ("direct", "pass"))

        def failed(items: list[dict[str, Any]]) -> int:
            return sum(
                1
                for item in items
                if item["status"] in ("score_fail", "level_fail")
            )

        role_breakdown: dict[str, dict[str, Any]] = {}
        for role in ("owner", "admin", "member"):
            items = [item for item in details if item["role"] == role]
            if not items:
                continue
            role_breakdown[role] = {
                "count": len(items),
                "avg_score": avg([item["score"] for item in items]),
                "compliant_count": passed(items),
                "non_compliant_count": failed(items),
            }
        staff = [item for item in details if item["role"] in ("owner", "admin")]
        plain = [item for item in details if item["role"] == "member"]

        report = {
            "ok": True,
            "group_id": gid,
            "rule": {
                "whitelist": sorted(int(x) for x in whitelist),
                "blacklist": sorted(int(x) for x in blacklist),
                "threshold": threshold,
                "min_qq_level": min_qq_level,
            },
            "total_members": total,
            "avg_score": avg(scores),
            "avg_score_non_direct": avg(non_direct_scores),
            "avg_score_direct": avg(direct_scores),
            "median_score": round(float(median), 2),
            "min_score": min(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
            "score_distribution": [
                {"score": score, "count": dist[score]} for score in sorted(dist)
            ],
            "score_below_threshold_count": raw_score_below,
            "direct_pass_count": direct_count,
            "direct_pass_breakdown": {
                "special_whitelist": special_count,
                "whitelist_group_admin": white_admin_count,
            },
            "compliant_count": compliant,
            "non_compliant_count": total - compliant,
            "compliance_rate": round(compliant / total, 4) if total else 0.0,
            "fail_reasons": {
                "score_below_threshold": fail_score,
                "qq_level_below_or_unknown": level_fail,
                "qq_level_unknown": level_unknown,
            },
            "role_breakdown": role_breakdown,
            "admin_count": len(staff),
            "admin_avg_score": avg([item["score"] for item in staff]),
            "admin_compliant_count": passed(staff),
            "admin_non_compliant_count": failed(staff),
            "member_count": len(plain),
            "member_avg_score": avg([item["score"] for item in plain]),
            "unavailable_groups": unavailable,
            "evaluated_at": int(time.time()),
        }
        log.info(
            "join risk report group=%s members=%s avg=%.2f admin_avg=%.2f "
            "compliant=%s non_compliant=%s direct=%s unavailable=%s",
            gid,
            total,
            report["avg_score"],
            report["admin_avg_score"],
            compliant,
            total - compliant,
            direct_count,
            unavailable,
        )
        return report

    async def join_request(self, request: Any) -> tuple[str, str]:
        """Someone asked to join a group she manages, or a member pulled
        them in. The request is kept. Returns (what happened, a line to say
        in the group about it, "" for nothing):

        ignored   not a group she manages, or she is paused
        waiting   kept for the owner: a group where she only acts on his
                  word, policy off, a stranger under "known", a request QQ
                  finds risky, or a decision QQ refused
        approved / rejected   settled by rule
        judge     policy "all" with a stranger whose text is clean: the
                  caller lets the model weigh it
        """
        group_id, user_id = int(request.group_id), int(request.user_id)
        door_group, _defense = await self.turn_authority(group_id, True)
        if not door_group or await self.paused():
            return "ignored", ""
        add = getattr(self.store, "add_join_request", None)
        lookup = getattr(self.store, "pending_join_request", None)
        if add is None or lookup is None:
            return "ignored", ""
        comment = str(request.comment or "")
        invitor_id = int(request.invitor_id or 0)
        doubt = bool(request.doubt)
        await add(
            group_id,
            int(request.seq),
            user_id,
            flag=str(request.flag),
            comment=comment,
            invitor_id=invitor_id,
            doubt=doubt,
            ts=int(request.ts or 0),
        )
        # QQ knows the applicant's name; the event does not carry it.
        await self._keep_listed(group_id)
        try:
            kept = await lookup(group_id, user_id) or {}
        except Exception:  # noqa: BLE001 - a name is a nicety
            kept = {}
        if self._join_policy() != "off":
            gate = await self._membership_gate(group_id, user_id)
            if gate is not None:
                verdict, why = gate
                if verdict != "reject" and _is_ad_spam(comment):
                    verdict, why = "reject", "广告"
                if verdict == "wait":
                    log.info(
                        "join request held group=%s applicant=%s why=%s (owner decides)",
                        group_id,
                        user_id,
                        why,
                    )
                    if why == "近期加群过多":
                        await self._alert_join_admins(
                            group_id, user_id, str(kept.get("nickname") or "")
                        )
                        return "waiting", ""
                    return "waiting", self.door_line(
                        "recent", str(kept.get("nickname") or "")
                    )
                if verdict == "approve" and doubt:
                    log.info(
                        "join membership gate passed but QQ doubts group=%s applicant=%s (owner decides)",
                        group_id,
                        user_id,
                    )
                    return "waiting", self.door_line(
                        "doubt", str(kept.get("nickname") or "")
                    )
                done = await self._settle_join(
                    group_id, user_id, str(request.flag), verdict == "approve", why
                )
                if done:
                    if verdict == "approve":
                        return "approved", ""
                    return "rejected", ""
                return "waiting", ""
        if door_group != "auto" or self._join_policy() == "off":
            log.info(
                "join request kept group=%s applicant=%s (the owner's to decide)",
                group_id,
                user_id,
            )
            return "waiting", ""
        verdict, why = await self._door(
            group_id, user_id, comment=comment, invitor_id=invitor_id, doubt=doubt
        )
        if verdict in ("approve", "reject"):
            done = await self._settle_join(
                group_id, user_id, str(request.flag), verdict == "approve", why
            )
            if done:
                if verdict == "approve":
                    return "approved", ""
                return "rejected", self.door_line("ad")
            return "waiting", ""
        if verdict == "judge":
            return "judge", ""
        log.info(
            "join request kept group=%s applicant=%s why=%s (the owner's to decide)",
            group_id,
            user_id,
            why,
        )
        kind = "doubt" if doubt else "wait"
        return "waiting", self.door_line(kind, str(kept.get("nickname") or ""))

    async def join_decide(
        self,
        group_id: int,
        user_id: int,
        approve: bool,
        *,
        why: str = "",
        by_owner: bool = False,
    ) -> bool:
        """Settle a waiting join request. On her own judgment she may turn
        anyone away (in a group she runs), but let in only someone the rules
        or the join policy allow: a request QQ finds risky, or a stranger
        under "known", waits for the owner. The owner's word decides
        anyone."""
        group_id, user_id = int(group_id), int(user_id)
        door_group, _defense = await self.turn_authority(group_id, True)
        if not door_group or await self.paused():
            return False
        waiting = await self._waiting_request(group_id, user_id)
        if waiting is None:
            log.info(
                "join decision skipped group=%s applicant=%s: no request waiting",
                group_id,
                user_id,
            )
            return False
        if not by_owner:
            verdict, rule = await self._door(
                group_id,
                user_id,
                comment=str(waiting.get("comment") or ""),
                invitor_id=int(waiting.get("invitor_id") or 0),
                doubt=waiting.get("doubt"),
            )
            hers = (
                door_group == "auto"
                and self._join_policy() != "off"
                and (not approve or verdict in ("approve", "judge"))
            )
            if not hers:
                log.info(
                    "join decision left to the owner group=%s applicant=%s "
                    "rule=%s wanted=%s",
                    group_id,
                    user_id,
                    rule,
                    "approve" if approve else "reject",
                )
                return False
        return await self._settle_join(
            group_id, user_id, str(waiting["flag"]), bool(approve), why
        )

    async def _waiting_request(
        self, group_id: int, user_id: int
    ) -> dict[str, Any] | None:
        """This person's join request here that is still waiting, or None.
        Kept requests first; else QQ's own list. One QQ no longer lists was
        settled elsewhere and is marked gone."""
        lookup = getattr(self.store, "pending_join_request", None)
        if lookup is None:
            return None
        group_id, user_id = int(group_id), int(user_id)
        kept = await lookup(group_id, user_id)
        if kept:
            return kept
        await self._keep_listed(group_id)
        return await lookup(group_id, user_id)

    async def _settle_join(
        self, group_id: int, user_id: int, flag: str, approve: bool, why: str
    ) -> bool:
        """Tell QQ the decision. False when there was nothing to decide on,
        the day's door decisions are used up, or QQ refused."""
        send = getattr(self.client, "group_add_request", None)
        if send is None or not flag:
            return False
        if not self._allow(int(group_id), "join", JOIN_MAX_PER_DAY, DAY):
            return False
        kind = "approve" if approve else "reject"
        _outcome("unknown", "delivery_unknown")
        error = await send(str(flag), bool(approve))
        if error:
            certain = bool(re.search(r"['\"]retcode['\"]\s*:\s*[1-9]\d*", str(error)))
            _outcome("failed" if certain else "unknown", "client_error")
            log.warning("manage failed group=%s action=%s: %s", group_id, kind, error)
            return False
        _outcome("success", "executed")
        resolve = getattr(self.store, "resolve_join_request", None)
        if resolve is not None:
            try:
                await resolve(int(group_id), int(user_id), kind + "d")
            except Exception:
                log.exception(
                    "join was executed but receipt storage failed group=%s", group_id
                )
        self._done(kind, int(group_id), int(user_id), "", str(why or ""))
        return True

    async def pending_joins_text(self, group_id: int) -> str:
        """Lines for the prompt: who is waiting at this group's door."""
        group_id = int(group_id)
        # QQ is asked at most every ten minutes, not on every turn.
        now = time.monotonic()
        if now - self._joins_synced.get(group_id, -1e9) > MEMBER_CACHE_SECONDS:
            self._joins_synced[group_id] = now
            try:
                await self._keep_listed(group_id)
            except Exception:
                log.exception("join requests could not be listed group=%s", group_id)
        listed = getattr(self.store, "pending_join_requests", None)
        if listed is None:
            return ""
        lines: list[str] = []
        for item in (await listed(group_id))[:8]:
            name = str(item.get("nickname") or "")
            if not usable_name(name):
                name = "申请人"
            invitor_id = int(item.get("invitor_id") or 0)
            if invitor_id:
                invitor = await self._member_name(group_id, invitor_id) or "群成员"
                how = f"群里的{invitor}【{invitor_id}】拉进来的"
            elif (
                await self.heard_elsewhere(group_id, item["user_id"])
                >= KNOWN_MIN_MESSAGES
            ):
                how = "她在别的群见过，听过TA说话"
            else:
                how = "陌生人，她不认识"
            if item.get("doubt"):
                how += "；QQ觉得这个申请有风险"
            elif item.get("doubt") is None:
                how += "；是她不在的时候申请的，她没看清"
            comment = str(item.get("comment") or "") or "（没写理由）"
            trust = self._join_trust.get((group_id, int(item["user_id"])))
            extra = f"；信任参考：{trust}" if trust else ""
            lines.append(
                f"- {name}【{item['user_id']}】{how}；申请理由：{comment[:40]}{extra}"
            )
        return "\n".join(lines)

    async def _join(
        self,
        group_id: int,
        action: dict[str, Any],
        mode: str,
        ordered: bool,
        approve: bool,
    ) -> str | None:
        """A join decision inside a turn. In a group where she only acts on
        the owner's word it takes his word; in a group she runs, his saying
        so in this turn decides anyone, otherwise her own judgment stands
        within the join policy."""
        user_id = _to_int(
            action.get("qq") if action.get("qq") is not None else action.get("user_id")
        )
        if not user_id:
            return None
        if mode == "command" and not ordered:
            log.info(
                "manage refused in a command group: join decision without "
                "the owner's word"
            )
            return None
        his_word = ordered
        if await self.join_decide(group_id, user_id, approve, by_owner=his_word):
            return ("approve" if approve else "reject") + f":{user_id}"
        return None

    def _has_say(self, roles: dict[int, str], live: bool) -> bool:
        """When QQ's own list says she has no say here, she has no say."""
        me = _to_int(getattr(self.client, "self_id", 0))
        if live and roles.get(me) not in ("owner", "admin"):
            log.info("manage skipped: bot is %s here", roles.get(me))
            return False
        return True

    async def _notice(
        self,
        group_id: int,
        action: dict[str, Any],
        roles: dict[int, str],
        live: bool,
        mode: str,
        ordered: bool,
    ) -> str | None:
        """Publish a group announcement: the loudest thing she can do, pinned
        for every member and not recallable the way a message is. Where she
        only acts on the owner's word it takes his word, and everywhere it
        takes someone bringing announcements up in this very turn."""
        if not self._has_say(roles, live):
            return None
        if (mode == "command" and not ordered) or action.get("intent") != "requested":
            log.info(
                "manage refused: notice without anyone asking for one (mode=%s)", mode
            )
            return None
        text = _notice_text(action, self.settings)
        if not text:
            log.info("manage skipped: notice text rejected")
            return None
        if not self._allow(group_id, "notice", NOTICE_MAX_PER_DAY, DAY):
            return None
        confirm = _to_bool(action.get("confirm"), False)
        if await self._call(
            "_send_group_notice",
            group_id,
            {
                "content": text,
                "pinned": True,
                "confirm_required": confirm,
                "is_show_edit_card": False,
                "tip_window": False,
                "send_new_member": False,
            },
        ):
            return self._done(
                "notice", group_id, 0, text[:24], "confirm" if confirm else ""
            )
        return None

    async def _unnotice(
        self,
        group_id: int,
        action: dict[str, Any],
        roles: dict[int, str],
        live: bool,
        mode: str,
        ordered: bool,
    ) -> str | None:
        """Take back an announcement — only one she posted herself, so a slip
        of hers can be undone while the owner's stay untouchable."""
        if not self._has_say(roles, live):
            return None
        if mode == "command" and not ordered:
            log.info(
                "manage refused in a command group: unnotice without the owner's word"
            )
            return None
        fetch = getattr(self.client, "group_notice_list", None)
        if fetch is None:
            return None
        try:
            notices = await fetch(group_id)
        except Exception:  # noqa: BLE001 - no list, nothing to delete
            notices = None
        me = _to_int(getattr(self.client, "self_id", 0))
        mine = sorted(
            (
                item
                for item in notices or []
                if isinstance(item, dict)
                and _to_int(item.get("sender_id")) == me
                and str(item.get("notice_id") or "")
            ),
            key=lambda item: _to_int(item.get("publish_time")),
            reverse=True,
        )
        wanted = str(action.get("id") or action.get("notice_id") or "").strip()
        target = None
        if wanted:
            target = next(
                (item for item in mine if str(item.get("notice_id")) == wanted), None
            )
        elif mine:
            target = mine[0]
        if target is None:
            log.info("manage skipped: no announcement of hers to delete")
            return None
        if await self._call(
            "_delete_group_notice",
            group_id,
            {"notice_id": str(target["notice_id"])},
        ):
            return self._done(
                "unnotice", group_id, 0, str(target["notice_id"])[:10], ""
            )
        return None

    async def _title(
        self,
        group_id: int,
        action: dict[str, Any],
        roles: dict[int, str],
        live: bool,
        target: int,
    ) -> str | None:
        """A special title (专属头衔). Only a group owner can grant one; an
        empty title takes the current one away."""
        if "title" not in action and "special_title" not in action:
            return None
        me = _to_int(getattr(self.client, "self_id", 0))
        if live and roles.get(me) != "owner":
            log.info(
                "manage skipped: titles need the owner, bot is %s here", roles.get(me)
            )
            return None
        if not self._allow(group_id, "title", 10, HOUR):
            return None
        raw = action.get("title") if "title" in action else action.get("special_title")
        title = str(raw or "").strip()[:18]
        if await self._call(
            "set_group_special_title",
            group_id,
            {"user_id": target, "special_title": title},
        ):
            return self._done("title", group_id, target, title or "(cleared)", "")
        return None

    async def _spam_evidence(self, group_id: int, target: int) -> bool:
        """Objective flooding from the stored real messages: SPAM_BURST lines
        within the last minute, or SPAM_REPEATS identical lines in ten minutes."""
        try:
            now = int(time.time())
            rows = await self.store.db.execute_fetchall(
                "SELECT ts, content FROM messages "
                "WHERE group_id=? AND user_id=? AND is_bot=0 AND ts>=?",
                (int(group_id), int(target), now - 600),
            )
        except Exception:  # noqa: BLE001 - no proof, no kick
            return False
        lines = [(int(row["ts"]), str(row["content"] or "")) for row in rows]
        lines = [(ts, content) for ts, content in lines if now - 600 <= ts <= now]
        burst = sum(1 for ts, _content in lines if now - 60 < ts <= now)
        repeats: dict[str, int] = {}
        for _ts, content in lines:
            if len(content) >= 4:
                repeats[content] = repeats.get(content, 0) + 1
        return burst >= SPAM_BURST or bool(
            repeats and max(repeats.values()) >= SPAM_REPEATS
        )

    async def _confirm_role(
        self, group_id: int, user_id: int, expected: str
    ) -> bool | None:
        """Re-read the member list after an admin change.

        QQ acknowledges admin packets even when it will not apply them. None
        means the change cannot be verified. Never resend the mutation here.
        """
        fetch = getattr(self.client, "group_member_list", None)
        if fetch is None:
            return None
        for attempt in range(2):
            if attempt:
                await asyncio.sleep(0.4)
            try:
                data = await fetch(int(group_id))
            except Exception:  # noqa: BLE001 - unavailable readback is not confirmation
                data = None
            role = (
                next(
                    (
                        row.get("role")
                        for row in data
                        if isinstance(row, dict)
                        and _to_int(row.get("user_id")) == user_id
                    ),
                    None,
                )
                if isinstance(data, list)
                else None
            )
            if role == expected:
                return True
        return False if role in ("member", "admin", "owner") else None

    async def _call(self, action: str, group_id: int, params: dict[str, Any]) -> bool:
        send = getattr(self.client, "group_manage", None)
        if send is None:
            return False
        _outcome("unknown", "delivery_unknown")
        error = await send(action, {"group_id": int(group_id), **params})
        if error:
            log.warning("manage failed group=%s action=%s: %s", group_id, action, error)
            # The current client returns exception strings too. Only a QQ
            # rejection is certain. Transport errors remain unknown.
            certain = bool(re.search(r"['\"]retcode['\"]\s*:\s*[1-9]\d*", str(error)))
            _outcome("failed" if certain else "unknown", "client_error")
            return False
        _outcome("success", "executed")
        return True

    def _done(
        self, kind: str, group_id: int, target: int, detail: str, why: str
    ) -> str:
        log.info(
            "manage action=%s group=%s target=%s detail=%s why=%s",
            kind,
            group_id,
            target,
            detail,
            why,
        )
        return f"{kind}:{target}" + (f":{detail}" if detail else "")
