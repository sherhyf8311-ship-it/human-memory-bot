from __future__ import annotations

import pytest
import pytest_asyncio

from app.memory.db import Store
from tests.helpers import make_settings


@pytest.fixture
def settings():
    return make_settings()


@pytest_asyncio.fixture
async def store(tmp_path):
    instance = Store(str(tmp_path / "bot.db"))
    await instance.init()
    try:
        yield instance
    finally:
        await instance.close()
