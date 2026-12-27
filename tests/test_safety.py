from __future__ import annotations

from app.safety import has_keyword, is_blocked, is_question


def test_is_blocked():
    words = ["开盒", "真实身份", "线下"]
    assert is_blocked("我把他的真实身份发给你", words) is True
    assert is_blocked("今天某游戏更新了", words) is False


def test_is_question():
    assert is_question("你今天怎么这么晚睡？") is True
    assert is_question("有人打某游戏吗") is True
    assert is_question("某游戏今天更新了") is False


def test_has_keyword():
    words = ["某游戏", "阿尔法", "星星"]
    assert has_keyword("阿尔法真好看", words) is True
    assert has_keyword("今天吃什么", words) is False
