from datetime import date

import pytest

from core.config import Settings
from core.guard import Guard, GuardError, Quota


def make(**kw):
    return Guard(Settings(**kw))


def test_rejects_empty_and_long_input():
    g = make(max_input_chars=10)
    with pytest.raises(GuardError):
        g.check_message("s", "   ")
    with pytest.raises(GuardError):
        g.check_message("s", "x" * 11)


def test_per_session_cap_counts_across_agents_and_is_per_session():
    g = make(max_messages_per_session=3)
    for _ in range(3):
        g.check_message("a", "hi")
    with pytest.raises(GuardError):
        g.check_message("a", "hi")  # the 4th, whichever agent sent it
    g.check_message("b", "hi")  # another session is unaffected
    assert g.remaining("a") == 0 and g.remaining("b") == 2


def test_refused_message_is_not_counted():
    g = make(max_messages_per_session=2, max_input_chars=5)
    with pytest.raises(GuardError):
        g.check_message("a", "too long text")
    assert g.remaining("a") == 2


def test_daily_cap_resets_next_day():
    today = [date(2026, 1, 1)]
    g = Guard(Settings(max_messages_per_day=2, max_messages_per_session=99), today=lambda: today[0])
    g.check_message("a", "1")
    g.check_message("b", "2")
    with pytest.raises(GuardError):
        g.check_message("c", "3")
    today[0] = date(2026, 1, 2)
    g.check_message("c", "3")


def test_upload_cap():
    g = make(max_pdf_uploads_per_session=1)
    g.check_upload("a")
    with pytest.raises(GuardError):
        g.check_upload("a")


def test_quota_daily():
    today = [date(2026, 1, 1)]
    q = Quota(1, today=lambda: today[0])
    assert q.try_take() and not q.try_take()
    today[0] = date(2026, 1, 2)
    assert q.try_take()


def test_settings_repr_hides_keys():
    assert "sk-secret" not in repr(Settings(openai_api_key="sk-secret"))
