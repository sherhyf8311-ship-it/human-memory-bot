"""Lightweight current-weather context for chats (Open-Meteo, no API key).

The bot is not a weather app: this fetches a short current + today/tomorrow
summary every 15 minutes, caches it, and backs off on failure so a network
blip never adds latency or noise to every reply.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import tzinfo
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp

log = logging.getLogger(__name__)

# WMO weather codes used by Open-Meteo.
WMO_DESCRIPTIONS: dict[int, str] = {
    0: "晴",
    1: "晴间多云",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "雾凇",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "大毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "米雪",
    80: "小阵雨",
    81: "阵雨",
    82: "强阵雨",
    85: "小阵雪",
    86: "大阵雪",
    95: "雷暴",
    96: "雷暴伴冰雹",
    99: "强雷暴伴冰雹",
}


def weather_description(code: Any) -> str:
    try:
        value = int(code)
    except (TypeError, ValueError):
        return "天气"
    return WMO_DESCRIPTIONS.get(value, "天气")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_weather(
    data: dict[str, Any],
    *,
    city: str,
    tz: tzinfo,
    now: float | None = None,
) -> str:
    """One compact Chinese line from an Open-Meteo forecast payload."""
    if not isinstance(data, dict):
        return ""
    current = data.get("current")
    if not isinstance(current, dict):
        return ""
    temp = _num(current.get("temperature_2m"))
    if temp is None:
        return ""
    desc = weather_description(current.get("weather_code"))
    # Deliberately no clock here: Open-Meteo can lag a few minutes; the chat
    # prompt already carries an exact 【当前时间】 line.
    head = f"{city}：{desc}，气温 {temp:.1f}°C"
    feels = _num(current.get("apparent_temperature"))
    if feels is not None and abs(feels - temp) >= 0.5:
        head += f"（体感 {feels:.1f}°C）"
    humidity = _num(current.get("relative_humidity_2m"))
    if humidity is not None:
        head += f"，湿度 {humidity:.0f}%"
    wind = _num(current.get("wind_speed_10m"))
    if wind is not None:
        head += f"，风速 {wind:.0f} km/h"
    parts = [head]
    daily = data.get("daily")
    if isinstance(daily, dict):
        highs = daily.get("temperature_2m_max")
        lows = daily.get("temperature_2m_min")
        precs = daily.get("precipitation_probability_max")
        for idx, label in ((0, "今天"), (1, "明天")):
            hi = _num(highs[idx]) if isinstance(highs, list) and idx < len(highs) else None
            lo = _num(lows[idx]) if isinstance(lows, list) and idx < len(lows) else None
            if hi is None or lo is None:
                continue
            line = f"{label} {lo:.0f}~{hi:.0f}°C"
            precip = (
                _num(precs[idx])
                if isinstance(precs, list) and idx < len(precs)
                else None
            )
            if precip is not None:
                line += f"，降水概率 {precip:.0f}%"
            parts.append(line)
    return "；".join(parts)


class WeatherService:
    """Cached weather-to-text service; all failures are silent (empty string)."""

    def __init__(self, settings: Any, *, tz: tzinfo | None = None):
        self.settings = settings
        if tz is None:
            try:
                tz = ZoneInfo(str(getattr(settings, "group_timezone", "Asia/Shanghai")))
            except Exception:  # noqa: BLE001
                tz = ZoneInfo("Asia/Shanghai")
        self.tz = tz
        self._cache = ""
        self._cache_at = 0.0
        self._failed_at = 0.0
        self._lock = asyncio.Lock()

    def enabled(self) -> bool:
        return bool(getattr(self.settings, "weather_enabled", False))

    async def summary(self, *, now: float | None = None) -> str:
        if not self.enabled():
            return ""
        now_ts = time.time() if now is None else float(now)
        ttl = max(60, int(getattr(self.settings, "weather_cache_seconds", 900)))
        retry = max(30, int(getattr(self.settings, "weather_retry_seconds", 120)))
        if self._cache and now_ts - self._cache_at < ttl:
            return self._cache
        if now_ts - self._failed_at < retry:
            return self._cache
        async with self._lock:
            now_ts = time.time() if now is None else float(now)
            if self._cache and now_ts - self._cache_at < ttl:
                return self._cache
            if now_ts - self._failed_at < retry:
                return self._cache
            try:
                text = await self._fetch()
            except Exception as exc:  # noqa: BLE001 - weather is optional
                self._failed_at = time.time()
                log.warning("weather fetch failed: %s", str(exc)[:200])
                return self._cache
            if not text:
                self._failed_at = time.time()
                return self._cache
            self._cache = text
            self._cache_at = time.time()
            return text

    async def _fetch(self) -> str:
        s = self.settings
        url = str(
            getattr(
                s,
                "weather_api_url",
                "https://api.open-meteo.com/v1/forecast",
            )
            or "https://api.open-meteo.com/v1/forecast"
        )
        params = {
            "latitude": float(getattr(s, "weather_latitude", 31.2304)),
            "longitude": float(getattr(s, "weather_longitude", 121.4737)),
            "current": (
                "temperature_2m,apparent_temperature,relative_humidity_2m,"
                "weather_code,wind_speed_10m"
            ),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": str(getattr(s, "group_timezone", "Asia/Shanghai") or "Asia/Shanghai"),
            "forecast_days": 2,
        }
        timeout = aiohttp.ClientTimeout(
            total=max(1.0, float(getattr(s, "weather_timeout_seconds", 5.0)))
        )
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(
                url,
                params=params,
                headers={"User-Agent": "longmemory-bot/1.0"},
            ) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                data = await response.json()
        city = str(getattr(s, "weather_city", "上海") or "上海").strip() or "上海"
        return format_weather(data, city=city, tz=self.tz)
