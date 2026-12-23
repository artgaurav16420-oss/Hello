import osqp_preimport  # noqa: F401 # MUST be first to prevent Windows Access Violation

import pytest
import requests

import shared_utils
from shared_utils import fetch_nse_csv


class _FakeResponse:
    def __init__(self, content: bytes = b"", status_error=None):
        self.content = content
        self.status_error = status_error
        self.raise_for_status_calls = 0

    def raise_for_status(self):
        self.raise_for_status_calls += 1
        if self.status_error is not None:
            raise self.status_error


class _FakeSession:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _capture_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(shared_utils.time, "sleep", sleeps.append)
    return sleeps


def test_fetch_nse_csv_success_merges_headers_and_parses_csv(monkeypatch):
    calls = []
    response = _FakeResponse(b"Symbol,Company\nABC.NS,Alpha\nXYZ.NS,Beta\n")

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr(requests, "get", fake_get)
    sleep_calls = _capture_sleep(monkeypatch)

    df = fetch_nse_csv(
        "https://example.invalid/indices/list.csv",
        timeout=7.5,
        headers={"Referer": "https://custom.invalid/", "X-Test": "1"},
        backoff_seconds=0.0,
    )

    assert list(df.columns) == ["Symbol", "Company"]
    assert df["Symbol"].tolist() == ["ABC.NS", "XYZ.NS"]
    assert df["Company"].tolist() == ["Alpha", "Beta"]
    assert response.raise_for_status_calls == 1
    assert sleep_calls == []

    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url == "https://example.invalid/indices/list.csv"
    assert kwargs["timeout"] == 7.5
    merged = kwargs["headers"]
    assert merged["User-Agent"] == shared_utils.NSE_DEFAULT_HEADERS["User-Agent"]
    assert merged["Accept"] == shared_utils.NSE_DEFAULT_HEADERS["Accept"]
    assert merged["Referer"] == "https://custom.invalid/"
    assert merged["X-Test"] == "1"
    # Caller-supplied headers and module defaults must not be mutated.
    assert "X-Test" not in shared_utils.NSE_DEFAULT_HEADERS
    assert shared_utils.NSE_DEFAULT_HEADERS["Referer"] == "https://www.nseindia.com/"


def test_fetch_nse_csv_uses_provided_session(monkeypatch):
    response = _FakeResponse(b"Symbol,Company\nABC.NS,Alpha\n")
    session = _FakeSession([response])

    def fail_if_called(*args, **kwargs):
        raise AssertionError("module-level requests.get must not be used with a session")

    monkeypatch.setattr(requests, "get", fail_if_called)
    _capture_sleep(monkeypatch)

    df = fetch_nse_csv(
        "https://example.invalid/list.csv",
        session=session,
        headers={"Accept": "text/csv"},
        timeout=3.0,
    )

    assert df["Symbol"].tolist() == ["ABC.NS"]
    assert len(session.calls) == 1
    url, kwargs = session.calls[0]
    assert url == "https://example.invalid/list.csv"
    assert kwargs["timeout"] == 3.0
    assert kwargs["headers"]["Accept"] == "text/csv"
    assert kwargs["headers"]["User-Agent"] == shared_utils.NSE_DEFAULT_HEADERS["User-Agent"]
    assert response.raise_for_status_calls == 1


def test_fetch_nse_csv_retries_transient_failures_with_backoff(monkeypatch):
    failures = [
        requests.ConnectionError("transient-1"),
        requests.Timeout("transient-2"),
        requests.HTTPError("503 challenge"),
    ]
    response = _FakeResponse(b"Symbol\nABC.NS\n")
    responses = [
        failures[0],
        failures[1],
        _FakeResponse(b"", status_error=failures[2]),
        response,
    ]
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(requests, "get", fake_get)
    sleep_calls = _capture_sleep(monkeypatch)

    df = fetch_nse_csv(
        "https://example.invalid/list.csv",
        retries=4,
        backoff_seconds=0.25,
    )

    assert df["Symbol"].tolist() == ["ABC.NS"]
    assert len(calls) == 4
    assert sleep_calls == [0.25, 0.5, 1.0]


def test_fetch_nse_csv_raises_last_error_when_retries_exhausted(monkeypatch):
    errors = [
        requests.ConnectionError("attempt-1"),
        requests.Timeout("attempt-2"),
        requests.ConnectionError("attempt-3"),
    ]
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        raise errors[len(calls) - 1]

    monkeypatch.setattr(requests, "get", fake_get)
    sleep_calls = _capture_sleep(monkeypatch)

    with pytest.raises(requests.ConnectionError, match="attempt-3") as exc_info:
        fetch_nse_csv("https://example.invalid/list.csv", retries=3, backoff_seconds=0.5)

    assert exc_info.value is errors[-1]
    assert len(calls) == 3
    assert sleep_calls == [0.5, 1.0]


def test_fetch_nse_csv_retries_zero_still_attempts_once(monkeypatch):
    calls = []
    response = _FakeResponse(b"Symbol\nABC.NS\n")

    def fake_get(url, **kwargs):
        calls.append(url)
        return response

    monkeypatch.setattr(requests, "get", fake_get)
    sleep_calls = _capture_sleep(monkeypatch)

    df = fetch_nse_csv("https://example.invalid/list.csv", retries=0, backoff_seconds=5.0)

    assert df["Symbol"].tolist() == ["ABC.NS"]
    assert len(calls) == 1
    assert sleep_calls == []

    def failing_get(url, **kwargs):
        calls.append(url)
        raise requests.ConnectionError("single-attempt")

    monkeypatch.setattr(requests, "get", failing_get)
    with pytest.raises(requests.ConnectionError, match="single-attempt"):
        fetch_nse_csv("https://example.invalid/list.csv", retries=0, backoff_seconds=5.0)
    assert len(calls) == 2
    assert sleep_calls == []


@pytest.mark.parametrize(
    "payload",
    [
        b"<!DOCTYPE html><html><body>blocked</body></html>",
        b"<html><head><title>Challenge</title></head></html>",
        b"<script>window.location='captcha'</script>",
        b"<meta http-equiv='refresh' content='0'>",
        b"<?xml version='1.0'?><error>challenge</error>",
        b"<HTML><BODY>UPPERCASE CHALLENGE</BODY></HTML>",
    ],
)
def test_fetch_nse_csv_rejects_html_or_xml_challenge_without_retry(monkeypatch, payload):
    calls = []
    response = _FakeResponse(payload)

    def fake_get(url, **kwargs):
        calls.append(url)
        return response

    monkeypatch.setattr(requests, "get", fake_get)
    sleep_calls = _capture_sleep(monkeypatch)

    with pytest.raises(ValueError, match="HTML/XML"):
        fetch_nse_csv("https://example.invalid/list.csv", retries=5, backoff_seconds=1.0)

    assert len(calls) == 1
    assert sleep_calls == []


def test_fetch_nse_csv_decodes_latin1_when_utf8_parse_fails(monkeypatch):
    content = "Symbol,Company\nABC.NS,Caf\xe9\n".encode("latin-1")
    response = _FakeResponse(content)
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: response)
    sleep_calls = _capture_sleep(monkeypatch)

    df = fetch_nse_csv("https://example.invalid/list.csv")

    assert df["Symbol"].tolist() == ["ABC.NS"]
    assert df["Company"].tolist() == ["Caf\xe9"]
    assert sleep_calls == []


def test_fetch_nse_csv_honours_explicit_encoding(monkeypatch):
    content = "Symbol,Company\nABC.NS,Alpha\n".encode("utf-16")
    response = _FakeResponse(content)
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: response)
    sleep_calls = _capture_sleep(monkeypatch)

    df = fetch_nse_csv("https://example.invalid/list.csv", encoding="utf-16")

    assert df["Symbol"].tolist() == ["ABC.NS"]
    assert df["Company"].tolist() == ["Alpha"]
    assert sleep_calls == []
