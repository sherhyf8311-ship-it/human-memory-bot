"""Deterministic group prank interaction ("撅人"), no model calls.

Triggered by ``撅 @某人`` (or replying to someone with ``撅``). The reply is the
classic animated "do" meme GIF: a white seal body with the sender's avatar as
the head and the target's avatar on the butt, 3 frames / 50 ms, matching the
old another bot bot. Counts are stored per group/day for ranking/query.
"""

from __future__ import annotations

import io
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any

from .memory.identity import get_identity_index
from .memory.parse import usable_name

_RANK_WORDS = {"撅人排行", "撅人榜", "撅人排行榜", "撅榜", "撅人rank"}
_QUERY_PREFIXES = ("撅人查询", "查询被撅", "被撅查询", "撅人记录")
_HELP_WORDS = {"撅人帮助", "撅人说明", "撅人菜单", "撅人怎么玩"}
_AT_CQ = re.compile(r"\[CQ:at,qq=(\d+)[,\]]")
_ASSET_DIR = Path(__file__).resolve().parent / "assets" / "prank"
_SELF_LOCS = ((116, -8), (109, 3), (130, -10))
_USER_LOCS = ((2, 177), (12, 172), (6, 158))

_SUCCESS = (
    "经过深思熟虑，小助手把这盘龙吐珠端到了{target}面前，{target}被撅得原地转了三圈。",
    "小助手轻轻一撅，{target}当场变成了一枚圆滚滚的月团子。",
    "撅力注入 {magic}%：{target}被撅得在群名片上画了个弧线，晃了三下。",
    "{target}试图稳住下盘，结果被小助手一记回旋撅成了麻花。",
    "一道银光闪过，{target}被撅出了 {magic} 颗金币，小助手顺手收下。",
    "小助手发动「大力一撅」，{target}被撅得原地刷新了群聊坐标。",
    "撅气袭来，{target}被撅成了群里最圆的一只团子。",
    "小助手轻轻一抬袖，{target}就被撅成了月相图上的一个小光点。",
    "{target}被撅得语言模块重启，只会重复：今天天气真好。",
    "这一撅力道刚好，{target}被撅成了今天群里最蓬松的一朵云。",
    "{target}想躲，结果被小助手预判了走位，稳稳撅中。",
    "月华凝成一只小拳头，咚地一下把{target}撅成了猫咪坐姿。",
)
_REVERSE = (
    "{target}稳如磐石，反手把小助手撅成了一只小鸭子。",
    "撅力反弹！{target}毫发无伤，小助手被自己的力道弹飞到了天花板上。",
    "{target}早有准备，撑开一把小伞挡下撅击，小助手反而被溅了一脸月光。",
    "这一撅竟被{target}原地弹回，小助手抱着脑袋蹲了三秒。",
)
_WEIRD = (
    "撅到一半，{target}和小助手一起变成了两只叠在一起的团子，谁也没赢。",
    "撅力偏离目标砸中了路过的云朵，{target}在旁边看呆了。",
    "{target}被撅出了残影，但本人表示：还行，再来一下。",
    "小助手用力过猛，把自己撅成了一个银色的问号；{target}趁机溜走。",
)
_SELF = (
    "有人想撅小助手？她侧身一让，撅力原路弹回，只剩月辉晃了晃。",
    "小助手展开一只翅膀挡下撅击：想撅我，先排队拿号。",
    "撅人不成，反被小助手轻轻敲了一下脑袋——醒醒。",
    "小助手往门后面一躲：没撅到，略略略。",
)


@dataclass
class PrankReply:
    text: str = ""
    image: bytes | None = None
    target_id: int = 0
    target_name: str = ""


def _at_qqs(raw: Any) -> list[int]:
    if not isinstance(raw, dict):
        return []
    segments = raw.get("message")
    out: list[int] = []
    if isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict) or segment.get("type") != "at":
                continue
            data = segment.get("data") or {}
            qq = str(data.get("qq") or "").strip()
            if qq.isdigit():
                out.append(int(qq))
    elif isinstance(segments, str):
        for match in _AT_CQ.findall(segments):
            out.append(int(match))
    return out


class PrankSystem:
    def __init__(
        self,
        store: Any,
        settings: Any,
        rng: random.Random,
        tz: tzinfo,
    ) -> None:
        self.store = store
        self.settings = settings
        self.rng = rng
        self.tz = tz
        self._last: dict[int, float] = {}
        self._last_eat: dict[int, float] = {}
        self._avatars: dict[int, bytes | None] = {}
        self._http: Any = None

    async def close(self) -> None:
        if self._http is not None and not self._http.closed:
            await self._http.close()
            self._http = None

    def _day(self) -> str:
        return datetime.now(self.tz).strftime("%Y-%m-%d")

    async def _display_name(self, group_id: int, uid: int) -> str:
        try:
            qq_name, card, _ = await self.store.member_names_for(group_id, uid)
        except Exception:  # noqa: BLE001
            qq_name, card = "", ""
        for name in (card, qq_name):
            if name and usable_name(name):
                return str(name)[:30]
        try:
            profile = await self.store.get_profile(uid, raw=True)
        except Exception:  # noqa: BLE001
            profile = None
        if profile and profile.nickname and usable_name(profile.nickname):
            return str(profile.nickname)[:30]
        return "群友"

    async def _resolve_target(
        self,
        msg: Any,
        text: str,
        *,
        bot_id: int,
        allow_actor: bool = False,
    ) -> int:
        ats = _at_qqs(getattr(msg, "raw", {}))
        if ats:
            others = [q for q in ats if q != bot_id]
            if others:
                return others[0]
            if bot_id in ats:
                return bot_id
        reply_id = getattr(msg, "reply_id", None)
        if reply_id is not None:
            try:
                row = await self.store.get_message(msg.group_id, reply_id)
            except Exception:  # noqa: BLE001
                row = None
            if row is not None:
                return int(row.user_id)
        # Old-style plain text "撅@Vae." or "撅 小明" without a real at segment.
        remaining = text.strip()
        remaining = re.sub(r"^(?:撅|吃|人|一下)+\s*", "", remaining).strip()
        remaining = remaining.lstrip("@").strip(" ，,。.!！?？~～…")
        if remaining:
            try:
                idx = await get_identity_index(self.store)
                allowed = idx.uids_in_groups([msg.group_id])
                uid, _labels = idx.resolve(remaining, allowed_uids=allowed)
                if uid:
                    return int(uid)
            except Exception:  # noqa: BLE001
                pass
        return int(msg.user_id) if allow_actor else 0

    def _outcome(self, target: str, target_uid: int, bot_id: int) -> tuple[str, str]:
        if bot_id and target_uid == bot_id:
            return self.rng.choice(_SELF), "weird"
        roll = self.rng.random()
        if roll < 0.68:
            pool, kind = _SUCCESS, "success"
        elif roll < 0.88:
            pool, kind = _REVERSE, "reverse"
        else:
            pool, kind = _WEIRD, "weird"
        template = self.rng.choice(pool)
        return (
            template.format(target=target, magic=f"{self.rng.uniform(1, 99):.2f}"),
            kind,
        )

    # ---------- classic "撅" animated sticker ----------

    async def _avatar(self, uid: int) -> bytes | None:
        if uid in self._avatars:
            return self._avatars[uid]
        data: bytes | None = None
        try:
            import aiohttp

            if self._http is None or self._http.closed:
                self._http = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=8)
                )
            url = f"https://q1.qlogo.cn/g?b=qq&nk={int(uid)}&s=640"
            async with self._http.get(url) as response:
                if response.status == 200:
                    body = await response.read()
                    if body:
                        data = body
        except Exception:  # noqa: BLE001 - sticker falls back to a drawn avatar
            data = None
        self._avatars[uid] = data
        return data

    async def _avatar_raw(self, uid: int) -> Any:
        from PIL import Image, ImageDraw

        raw = await self._avatar(uid)
        if raw:
            try:
                return Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:  # noqa: BLE001
                pass
        placeholder = Image.new("RGB", (640, 640), (43, 54, 88))
        draw = ImageDraw.Draw(placeholder)
        draw.ellipse((40, 40, 600, 600), outline=(229, 199, 149), width=10)
        draw.text((320, 320), "?", fill=(239, 243, 255), anchor="mm")
        return placeholder

    @staticmethod
    def _circle_avatar(image: Any, size: int, angle: float) -> Any:
        from PIL import Image, ImageDraw, ImageOps

        image = image.convert("RGBA").resize((size, size), Image.LANCZOS)
        # Supersampled circular mask for a clean edge like pil_utils.circle().
        scale = 4
        mask = Image.new("L", (size * scale, size * scale), 0)
        ImageDraw.Draw(mask).ellipse(
            (0, 0, size * scale - 1, size * scale - 1), fill=255
        )
        mask = mask.resize((size, size), Image.LANCZOS)
        image.putalpha(mask)
        return image.rotate(angle, resample=Image.BICUBIC)

    async def _avatar_image(self, uid: int, size: int, angle: float) -> Any:
        raw = await self._avatar_raw(uid)
        return self._circle_avatar(raw, size, angle)

    async def render_eat_sticker(self, *, target_id: int) -> bytes | None:
        """Eat-animation sticker: target avatar inside the template's mouth.

        The character animation template is copyrighted and NOT bundled (see
        NOTICE); when absent this returns None and the command falls back to
        a text reply.
        """
        try:
            from PIL import Image
        except Exception:  # noqa: BLE001 - local test env may not have Pillow
            return None
        try:
            template_path = _ASSET_DIR / "eat_template.gif"
            if not template_path.is_file():
                return None
            avatar = await self._avatar_raw(int(target_id))
            template = Image.open(template_path)
            frames = []
            for index in range(int(getattr(template, "n_frames", 1))):
                template.seek(index)
                frame = template.convert("RGBA")
                mask_path = _ASSET_DIR / "masks" / f"{index}.png"
                if mask_path.is_file():
                    mask = Image.open(mask_path).convert("L")
                    bbox = mask.getbbox()
                    if bbox:
                        width = bbox[2] - bbox[0]
                        height = bbox[3] - bbox[1]
                        resized = avatar.resize((width, height), Image.LANCZOS)
                        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
                        layer.paste(resized.convert("RGBA"), (bbox[0], bbox[1]))
                        layer.putalpha(mask)
                        frame.alpha_composite(layer)
                frames.append(frame.convert("RGB"))
            if not frames:
                return None
            out = io.BytesIO()
            frames[0].save(
                out,
                format="GIF",
                save_all=True,
                append_images=frames[1:],
                duration=100,
                loop=0,
                disposal=2,
                optimize=True,
            )
            return out.getvalue()
        except Exception:  # noqa: BLE001 - sticker failure falls back to text
            return None

    @staticmethod
    def _paste(frame: Any, overlay: Any, loc: tuple[int, int]) -> None:
        x, y = loc
        if x < 0 or y < 0:
            left = max(0, -x)
            top = max(0, -y)
            overlay = overlay.crop((left, top, overlay.width, overlay.height))
            x = max(0, x)
            y = max(0, y)
        frame.alpha_composite(overlay, (x, y))

    async def render_sticker(
        self,
        *,
        sender_id: int,
        target_id: int,
    ) -> bytes | None:
        try:
            from PIL import Image
        except Exception:  # noqa: BLE001 - local test env may not have Pillow
            return None
        try:
            paths = [_ASSET_DIR / f"{index}.png" for index in range(3)]
            if not all(path.is_file() for path in paths):
                return None
            self_head = await self._avatar_image(int(sender_id), 122, 15)
            user_head = await self._avatar_image(int(target_id), 112, 90)
            frames = []
            for index, path in enumerate(paths):
                frame = Image.open(path).convert("RGBA")
                self._paste(frame, user_head, _USER_LOCS[index])
                self._paste(frame, self_head, _SELF_LOCS[index])
                frames.append(frame)
            out = io.BytesIO()
            frames[0].save(
                out,
                format="GIF",
                save_all=True,
                append_images=frames[1:],
                duration=50,
                loop=0,
                disposal=2,
                optimize=False,
            )
            return out.getvalue()
        except Exception:  # noqa: BLE001 - sticker failure must fall back to text
            return None

    async def handle(self, msg: Any, *, bot_id: int = 0) -> PrankReply | None:
        text = str(getattr(msg, "text", "") or "").strip()
        if not text:
            return None
        compact = re.sub(r"\s+", "", text)
        group_id = int(msg.group_id)

        if compact in _HELP_WORDS:
            return PrankReply(
                text=(
                    "【撅人】\n"
                    "撅 @某人：撅一下对方，会生成一张定制表情包；回复对方消息发「撅」也可以\n"
                    "撅人查询 @某人：查看被撅记录\n"
                    "撅人排行：查看今日被撅榜"
                )
            )

        if compact in _RANK_WORDS:
            ranking = await self.store.prank_ranking(group_id, self._day(), limit=5)
            if not ranking:
                return PrankReply(text="今天还没有人发起撅人，风平浪静。")
            lines = ["今日被撅榜："]
            for index, (uid, count) in enumerate(ranking, 1):
                name = await self._display_name(group_id, uid)
                lines.append(f"{index}. {name} —— {count} 次")
            return PrankReply(text="\n".join(lines))

        if any(compact.startswith(prefix) for prefix in _QUERY_PREFIXES):
            target = await self._resolve_target(
                msg, text, bot_id=bot_id, allow_actor=True
            )
            if target <= 0:
                target = int(msg.user_id)
            day = self._day()
            target_stats = await self.store.prank_target_stats(group_id, target, day)
            actor_stats = await self.store.prank_actor_stats(
                group_id, int(msg.user_id), day
            )
            name = await self._display_name(group_id, target)
            return PrankReply(
                text=(
                    f"「{name}」今日被撅 {target_stats['today']} 次，累计 {target_stats['total']} 次；"
                    f"你今日撅人 {actor_stats['today']} 次，累计 {actor_stats['total']} 次。"
                )
            )

        if re.match(r"^\s*吃(?:@|\s|$)", text):
            target = await self._resolve_target(msg, text, bot_id=bot_id)
            if target <= 0:
                return None
            now = time.monotonic()
            cooldown = float(
                getattr(self.settings, "prank_cooldown_seconds", 4.0) or 0
            )
            if now - self._last_eat.get(group_id, -1e9) < cooldown:
                return PrankReply(text="")
            self._last_eat[group_id] = now
            name = await self._display_name(group_id, target)
            image = await self.render_eat_sticker(target_id=target)
            return PrankReply(
                text=f"啊呜一口，把{name}吃掉了。",
                image=image,
                target_id=target,
                target_name=name,
            )

        if not re.match(r"^\s*撅", text):
            return None
        now = time.monotonic()
        cooldown = float(getattr(self.settings, "prank_cooldown_seconds", 4.0) or 0)
        if now - self._last.get(group_id, -1e9) < cooldown:
            return PrankReply(text="")
        target = await self._resolve_target(msg, text, bot_id=bot_id)
        if target <= 0:
            return None
        self._last[group_id] = now

        if bot_id and target == bot_id:
            line, _kind = self._outcome("小助手", target, bot_id)
            return PrankReply(text=line)

        try:
            if await self.store.is_optout(group_id, target):
                return PrankReply(text="对方已经设置了不被记录，还是换个人吧。")
        except Exception:  # noqa: BLE001
            pass
        name = await self._display_name(group_id, target)
        day = self._day()
        await self.store.add_prank_event(
            group_id, int(msg.user_id), target, day, int(time.time())
        )
        line, _kind = self._outcome(name, target, bot_id)
        stats = await self.store.prank_target_stats(group_id, target, day)
        if stats["today"] > 1:
            line += f"（今日第 {stats['today']} 次）"
        image = await self.render_sticker(
            sender_id=int(msg.user_id),
            target_id=target,
        )
        return PrankReply(
            text=line, image=image, target_id=target, target_name=name
        )
