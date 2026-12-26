from __future__ import annotations

import time
from zoneinfo import ZoneInfo

from app.prompts import build_private_messages, build_speak_messages
from app.weather import WeatherService, format_weather
from tests.helpers import make_settings


SAMPLE = {
    "current": {
        "time": "2026-12-15T19:30",
        "temperature_2m": 6.2,
        "apparent_temperature": 3.5,
        "relative_humidity_2m": 78,
        "weather_code": 3,
        "wind_speed_10m": 10.6,
    },
    "daily": {
        "temperature_2m_max": [8.6, 9.4],
        "temperature_2m_min": [4.1, 2.2],
        "precipitation_probability_max": [20, 10],
    },
}


def test_format_weather_compact_chinese_line():
    text = format_weather(
        SAMPLE, city="上海", tz=ZoneInfo("Asia/Shanghai")
    )
    assert text.startswith("上海：阴，气温 6.2°C")
    assert "体感 3.5°C" in text
    assert "湿度 78%" in text
    assert "风速 11 km/h" in text
    assert "今天 4~9°C，降水概率 20%" in text
    assert "明天 2~9°C，降水概率 10%" in text


def test_format_weather_empty_when_missing_current():
    assert format_weather({}, city="上海", tz=ZoneInfo("Asia/Shanghai")) == ""
    assert format_weather(
        {"current": {"weather_code": 0}}, city="上海", tz=ZoneInfo("Asia/Shanghai")
    ) == ""


async def test_weather_service_caches_and_falls_back_on_failure():
    calls = {"n": 0}
    mode = {"fail": False}

    class Service(WeatherService):
        async def _fetch(self) -> str:
            calls["n"] += 1
            if mode["fail"]:
                raise RuntimeError("offline")
            return "上海：阴，气温 6.2°C"

    settings = make_settings(
        weather_enabled=True,
        weather_city="上海",
        weather_cache_seconds=900,
        weather_retry_seconds=120,
    )
    service = Service(settings, tz=ZoneInfo("Asia/Shanghai"))
    assert await service.summary() == "上海：阴，气温 6.2°C"
    assert await service.summary() == "上海：阴，气温 6.2°C"
    assert calls["n"] == 1

    # Expire the cache; a failed refresh returns the stale weather once and
    # then backs off instead of hammering the API on every chat turn.
    service._cache_at = time.time() - 1000
    mode["fail"] = True
    assert await service.summary() == "上海：阴，气温 6.2°C"
    assert calls["n"] == 2
    assert await service.summary() == "上海：阴，气温 6.2°C"
    assert calls["n"] == 2


def test_prompts_inject_weather_and_forbid_guessing():
    tz = ZoneInfo("Asia/Shanghai")
    weather = "上海：阴，气温 6.2°C"
    private = build_private_messages(
        persona="p",
        settings=make_settings(),
        history=[],
        text="今天天气怎么样",
        name="甲",
        is_owner=False,
        tz=tz,
        weather=weather,
    )
    assert "【当前天气】" + weather in private[1]["content"]
    assert "不要编具体天气" in private[0]["content"]

    speak = build_speak_messages(
        persona="p",
        settings=make_settings(),
        group_id=1,
        burst_text="甲: 今天天气怎么样",
        directed=False,
        profile_facts=[],
        profile_summary="",
        speaker="甲",
        group_notes=[],
        recent=[],
        tz=tz,
        weather=weather,
    )
    assert "【当前天气】" + weather in speak[1]["content"]
    assert "不要编具体天气" in speak[0]["content"]
