"""Tests use a fake backend, so they never call the real API."""
import pytest
from pydantic import ValidationError

from src.classifier import FALLBACK_LABEL, BackendResponse, LLMClassifier
from src.costs import cost_usd
from src.schema import TicketPriority


class ScriptedBackend:
    """Returns scripted responses in order. An Exception item is raised instead."""

    def __init__(self, items):
        self.items = list(items)
        self.calls = []

    def generate(self, system_prompt, user_message):
        self.calls.append(user_message)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return BackendResponse(item, 100, 10)


def make(items, **kw):
    backend = ScriptedBackend(items)
    clf = LLMClassifier(backend, "system", sleep_fn=lambda s: None, **kw)
    return clf, backend


def test_valid_response_is_accepted():
    clf, backend = make(['{"priority": "High"}'])
    res = clf.classify("Checkout page is broken")
    assert res.priority == "High" and res.attempts == 1 and not res.fallback
    assert (res.input_tokens, res.output_tokens) == (100, 10)
    assert "<ticket>" in backend.calls[0]


def test_invalid_label_fails_schema():
    with pytest.raises(ValidationError):
        TicketPriority.model_validate_json('{"priority": "Urgent"}')


def test_invalid_output_is_retried_with_error_message():
    clf, backend = make(['{"priority": "Urgent"}', '{"priority": "Critical"}'])
    res = clf.classify("Site is down")
    assert res.priority == "Critical" and res.attempts == 2 and not res.fallback
    assert "previous answer was invalid" in backend.calls[1]
    assert res.input_tokens == 200  # tokens from both attempts are counted


def test_fallback_after_all_retries_fail():
    clf, _ = make(["not json", "still not json", "{}"], max_retries=2)
    res = clf.classify("anything")
    assert res.fallback and res.priority == FALLBACK_LABEL and res.attempts == 3


def test_api_error_is_retried():
    clf, _ = make([TimeoutError("timeout"), '{"priority": "Low"}'])
    res = clf.classify("Change button colour")
    assert res.priority == "Low" and res.attempts == 2 and not res.fallback


def test_api_error_every_time_uses_fallback_and_records_error():
    clf, _ = make([RuntimeError("429")] * 3, max_retries=2)
    res = clf.classify("x")
    assert res.fallback and "RuntimeError" in res.error


def test_cost_formula():
    # 1,000,000 input tokens at $0.30 + 1,000,000 output tokens at $2.50
    assert cost_usd(1_000_000, 1_000_000, price_in=0.30, price_out=2.50) == pytest.approx(2.80)
    assert cost_usd(0, 0) == 0
