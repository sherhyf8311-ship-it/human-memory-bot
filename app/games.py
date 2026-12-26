"""Deterministic text games: 猜数字 / 24点 / 五子棋.

Games are handled before the model and before messages enter memory, so a
guess or a coordinate never costs a model call. One game per group at a time;
state lives in SQLite so a container restart does not lose a board.
"""

from __future__ import annotations

import ast
import math
import random
import re
import time

_GAME_KINDS = ("number", "24", "gomoku")
_START = {
    "number": re.compile(
        r"(?:来|玩|开始|开)?(?:一局|个)?(?:猜数字|猜数)(?:吧|呗|吗|！|!|。)?"
    ),
    "24": re.compile(r"(?:来|玩|开始|开)?(?:一局|个)?24点(?:吧|呗|吗|！|!|。)?"),
    "gomoku": re.compile(
        r"(?:来|玩|开始|开)?(?:一局|个)?五子棋(?:吧|呗|吗|！|!|。)?"
    ),
}
_STOP = re.compile(r"(?:结束|停止|不玩|关)(?:游戏|了)?|不玩了")
_GUESS = re.compile(r"(?:我)?猜\s*(\d{1,3})")
_COORD_A = re.compile(r"(?:下|落子|放)?\s*([A-Oa-o])\s*(\d{1,2})")
_COORD_B = re.compile(r"(?:下|落子|放)?\s*(\d{1,2})\s*([A-Oa-o])")
_HELP = (
    "【游戏】猜数字 / 24点 / 五子棋。\n"
    "直接发游戏名开始；「结束游戏」停；「游戏排行」看赢榜。"
)


def _fmt(value: float) -> str:
    return str(int(value)) if abs(value - int(value)) < 1e-9 else f"{value:.3f}".rstrip("0")


def solve24(numbers: list[int]) -> str | None:
    """A human-readable expression using each number once, or None."""
    items = [(float(n), str(int(n))) for n in numbers]

    def rec(items):
        if len(items) == 1:
            value, expr = items[0]
            return expr if abs(value - 24) < 1e-6 else None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, ea = items[i]
                b, eb = items[j]
                rest = [items[k] for k in range(len(items)) if k not in (i, j)]
                candidates = [
                    (a + b, f"({ea}+{eb})"),
                    (a * b, f"({ea}*{eb})"),
                    (a - b, f"({ea}-{eb})"),
                    (b - a, f"({eb}-{ea})"),
                ]
                if abs(b) > 1e-12:
                    candidates.append((a / b, f"({ea}/{eb})"))
                if abs(a) > 1e-12:
                    candidates.append((b / a, f"({eb}/{ea})"))
                seen = set()
                for value, expr in candidates:
                    key = round(value, 9)
                    if key in seen:
                        continue
                    seen.add(key)
                    found = rec(rest + [(value, expr)])
                    if found:
                        return found
        return None

    return rec(items)


def _extract_expression(text: str) -> str | None:
    value = (
        text.replace("×", "*")
        .replace("÷", "/")
        .replace("（", "(")
        .replace("）", ")")
        .replace("－", "-")
        .replace("＋", "+")
    )
    value = re.sub(r"=\s*24(?:\.0+)?\s*$", "", value.strip())
    pieces = re.findall(r"[0-9+\-*/().]+", value)
    best = ""
    for piece in pieces:
        if len(piece) > len(best) and re.search(r"\d", piece) and re.search(r"[+\-*/]", piece):
            best = piece
    return best or None


def _eval_expression(expr: str, numbers: list[int]) -> tuple[float | None, str]:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None, "syntax"
    allowed = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.USub,
        ast.UAdd,
        ast.Load,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            return None, "syntax"
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return None, "syntax"
    used: list[float] = []

    def walk(node) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            value = float(node.value)
            used.append(value)
            return value
        if isinstance(node, ast.UnaryOp):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left = walk(node.left)
            right = walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if abs(right) < 1e-12:
                raise ZeroDivisionError
            return left / right
        raise ValueError("bad expression")

    try:
        value = walk(tree)
    except (ValueError, ZeroDivisionError):
        return None, "math"
    if sorted(round(x, 6) for x in used) != sorted(round(float(n), 6) for n in numbers):
        return None, "numbers"
    return value, "ok"


class GameManager:
    def __init__(self, store, settings, rng: random.Random | None = None):
        self.store = store
        self.settings = settings
        self.rng = rng or random.Random()

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.settings, "games_enabled", True))

    async def _active(self, group_id: int, now: int):
        row = await self.store.load_game(group_id)
        if not row:
            return None
        idle = int(getattr(self.settings, "game_idle_seconds", 900) or 900)
        if now - int(row["updated_at"] or 0) > idle or row["kind"] not in _GAME_KINDS:
            await self.store.clear_game(group_id)
            return None
        return row

    def _start_kind(self, text: str) -> str | None:
        value = text.strip().lstrip("/").lower()
        for kind, pattern in _START.items():
            if pattern.fullmatch(value):
                return kind
        return None

    async def _name(self, group_id: int, user_id: int) -> str:
        nick, card, names = await self.store.member_names_for(group_id, user_id)
        for value in (card, nick, *(names or [])):
            if isinstance(value, str) and value.strip():
                return value.strip()[:20]
        if user_id in getattr(self.settings, "owner_set", set()):
            return "主人"
        return "群友"

    async def handle(
        self, group_id: int, user_id: int, nickname: str, text: str, now: int
    ) -> str | None:
        if not self.enabled:
            return None
        value = (text or "").strip()
        if not value or value.startswith("/"):
            return None
        if value in ("游戏排行", "排行榜"):
            return await self._leaderboard(group_id)
        if value in ("游戏", "玩游戏"):
            return _HELP
        active = await self._active(group_id, now)
        if active is None:
            kind = self._start_kind(value)
            if kind is None:
                return None
            return await self._start(group_id, user_id, kind, now)

        state = dict(active["state"])
        kind = active["kind"]
        if _STOP.fullmatch(value):
            if user_id != state.get("starter") and user_id not in getattr(
                self.settings, "owner_set", set()
            ) | getattr(self.settings, "admin_qq_set", set()):
                return "这局是别人开的，等对方结束或超时吧。"
            await self.store.clear_game(group_id)
            return "好，这局就到这儿。"
        if self._start_kind(value):
            return "这局还没结束，先发「结束游戏」再开新的。"
        if kind == "number":
            return await self._guess_number(group_id, user_id, value, state, now)
        if kind == "24":
            return await self._solve_24(group_id, user_id, value, state, now)
        return await self._gomoku(group_id, user_id, value, state, now)

    async def command(self, group_id: int, user_id: int, arg: str) -> str | None:
        if not self.enabled:
            return None
        value = (arg or "").strip()
        if not value or value.lower() in ("help", "帮助", "列表"):
            return _HELP
        if value in ("结束", "停止", "不玩"):
            active = await self._active(group_id, int(time.time()))
            if not active:
                return "现在没有进行中的游戏。"
            state = dict(active["state"])
            if user_id != state.get("starter") and user_id not in getattr(
                self.settings, "owner_set", set()
            ) | getattr(self.settings, "admin_qq_set", set()):
                return "这局是别人开的，等对方结束或超时吧。"
            await self.store.clear_game(group_id)
            return "好，这局就到这儿。"
        if value in ("排行", "排行榜", "榜"):
            return await self._leaderboard(group_id)
        kind = self._start_kind(value)
        if kind is None:
            return _HELP
        active = await self._active(group_id, int(time.time()))
        if active:
            return "这局还没结束，先发「结束游戏」再开新的。"
        return await self._start(group_id, user_id, kind, int(time.time()))

    async def _start(self, group_id: int, user_id: int, kind: str, now: int) -> str:
        if kind == "number":
            state = {
                "starter": user_id,
                "secret": self.rng.randint(1, 100),
                "low": 1,
                "high": 100,
                "tries": 0,
            }
            await self.store.save_game(group_id, kind, state, now)
            return "好，我心里想了一个 1 到 100 的数。直接发数字来猜，我告诉你大了还是小了。"
        if kind == "24":
            numbers = [self.rng.randint(1, 13) for _ in range(4)]
            for _ in range(300):
                if solve24(numbers):
                    break
                numbers = [self.rng.randint(1, 13) for _ in range(4)]
            if not solve24(numbers):
                numbers = [3, 3, 8, 8]
            state = {"starter": user_id, "numbers": numbers, "tries": 0}
            await self.store.save_game(group_id, kind, state, now)
            return (
                "24点："
                + "、".join(str(n) for n in numbers)
                + "。用 + - × ÷ 和括号，每个数用一次，把算式发我。"
            )
        state = {
            "starter": user_id,
            "board": [0] * 225,
            "players": [None, None],
            "turn": 0,
        }
        await self.store.save_game(group_id, kind, state, now)
        return "五子棋，15×15。发「下 H8」落子；先手 ●，第二个人接 ○。"

    async def _guess_number(
        self, group_id: int, user_id: int, text: str, state: dict, now: int
    ) -> str | None:
        match = _GUESS.fullmatch(text) or re.fullmatch(r"\d{1,3}", text)
        if not match:
            return None
        guess = int(match.group(1) if match.lastindex else match.group(0))
        low, high = int(state["low"]), int(state["high"])
        if not low <= guess <= high:
            return f"在 {low}～{high} 之间。"
        state["tries"] = int(state.get("tries") or 0) + 1
        secret = int(state["secret"])
        if guess == secret:
            await self.store.clear_game(group_id)
            await self.store.add_game_score(group_id, user_id, "number", won=True, ts=now)
            return f"中了！就是 {secret}，一共猜了 {state['tries']} 次。"
        if guess < secret:
            state["low"] = guess + 1
            await self.store.save_game(group_id, "number", state, now)
            return f"小了，现在是 {state['low']}～{high}。"
        state["high"] = guess - 1
        await self.store.save_game(group_id, "number", state, now)
        return f"大了，现在是 {low}～{state['high']}。"

    async def _solve_24(
        self, group_id: int, user_id: int, text: str, state: dict, now: int
    ) -> str | None:
        numbers = [int(n) for n in state.get("numbers") or []]
        if len(numbers) != 4:
            await self.store.clear_game(group_id)
            return "这局的数据坏了，重新开一局吧。"
        expr = _extract_expression(text)
        if expr is None:
            return None
        value, why = _eval_expression(expr, numbers)
        state["tries"] = int(state.get("tries") or 0) + 1
        if value is None:
            if why == "numbers":
                return "只能用给出的四个数，每个用一次。"
            if why == "math":
                return "这个算式算不出来，检查一下括号和除数。"
            return "算式没看懂，用 + - × ÷ 和括号写成一个式子。"
        if abs(value - 24) < 1e-6:
            await self.store.clear_game(group_id)
            await self.store.add_game_score(group_id, user_id, "24", won=True, ts=now)
            return f"对了！{expr} = 24。"
        if state["tries"] >= 20:
            answer = solve24(numbers)
            await self.store.clear_game(group_id)
            return (
                f"这局先算了，{expr} 算出来是 {_fmt(value)}。"
                + (f"一个答案是 {answer}。" if answer else "")
            )
        await self.store.save_game(group_id, "24", state, now)
        return f"算出来是 {_fmt(value)}，不是 24，再试试。"

    async def _gomoku(
        self, group_id: int, user_id: int, text: str, state: dict, now: int
    ) -> str | None:
        match = _COORD_A.fullmatch(text) or _COORD_B.fullmatch(text)
        if not match:
            return None
        if _COORD_A.fullmatch(text):
            col = "ABCDEFGHIJKLMNO".index(match.group(1).upper())
            row = int(match.group(2))
        else:
            row = int(match.group(1))
            col = "ABCDEFGHIJKLMNO".index(match.group(2).upper())
        if not 1 <= row <= 15:
            return "行号是 1～15。"
        board = [int(x) for x in state.get("board") or [0] * 225]
        players = list(state.get("players") or [None, None])
        turn = int(state.get("turn") or 0)
        index = (row - 1) * 15 + col
        if board[index]:
            return "那儿已经有子了。"
        if players[0] is None:
            players[0] = user_id
            symbol = 1
        elif players[1] is None:
            if user_id == players[0]:
                return "等对手加入，对方发一个坐标就接白子。"
            players[1] = user_id
            symbol = 2
            if turn == 0:
                return "等先手落子。"
        elif user_id == players[0]:
            if turn != 0:
                return "等对方落子。"
            symbol = 1
        elif user_id == players[1]:
            if turn != 1:
                return "还没轮到你。"
            symbol = 2
        else:
            return f"这局是 {await self._name(group_id, players[0])} 和 {await self._name(group_id, players[1])} 在下。"
        board[index] = symbol
        state["board"] = board
        state["players"] = players
        won = self._five(board, index, symbol)
        draw = not won and all(board)
        if won or draw:
            await self.store.clear_game(group_id)
            if won:
                await self.store.add_game_score(group_id, user_id, "gomoku", won=True, ts=now)
            return self._board_text(board) + (
                f"\n{'●' if symbol == 1 else '○'} 五子连珠，"
                + (await self._name(group_id, user_id))
                + " 赢了！"
                if won
                else "\n棋盘满了，和棋。"
            )
        state["turn"] = 1 - turn
        await self.store.save_game(group_id, "gomoku", state, now)
        nxt = players[state["turn"]]
        turn_text = f"轮到 {'●' if state['turn'] == 0 else '○'}"
        if nxt is None:
            turn_text += "，等对手加入"
        else:
            turn_text += f"：{await self._name(group_id, nxt)}"
        return self._board_text(board) + "\n" + turn_text

    @staticmethod
    def _five(board: list[int], index: int, symbol: int) -> bool:
        row, col = divmod(index, 15)
        for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
            count = 1
            for sign in (1, -1):
                nr, nc = row + dr * sign, col + dc * sign
                while 0 <= nr < 15 and 0 <= nc < 15 and board[nr * 15 + nc] == symbol:
                    count += 1
                    nr += dr * sign
                    nc += dc * sign
            if count >= 5:
                return True
        return False

    @staticmethod
    def _board_text(board: list[int]) -> str:
        marks = {0: "·", 1: "●", 2: "○"}
        lines = ["    " + " ".join("ABCDEFGHIJKLMNO")]
        for row in range(15):
            cells = " ".join(marks[board[row * 15 + col]] for col in range(15))
            lines.append(f"{row + 1:>2}  {cells}")
        return "\n".join(lines)

    async def _leaderboard(self, group_id: int) -> str:
        rows = await self.store.game_leaderboard(group_id, "gomoku")
        rows += await self.store.game_leaderboard(group_id, "number")
        rows += await self.store.game_leaderboard(group_id, "24")
        if not rows:
            return "这个群还没有赢家。"
        # One line per person, summing games they won.
        totals: dict[int, int] = {}
        for row in rows:
            totals[int(row["user_id"])] = totals.get(int(row["user_id"]), 0) + int(row["wins"])
        ordered = sorted(totals.items(), key=lambda item: item[1], reverse=True)[:5]
        lines = []
        for user_id, wins in ordered:
            lines.append(f"{await self._name(group_id, user_id)}：{wins} 胜")
        return "【游戏排行】\n" + "\n".join(lines)
