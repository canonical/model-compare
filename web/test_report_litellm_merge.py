"""Tests for web/report_litellm_merge.py."""

import http.client
import json

import report_litellm_merge as report


def _status(needed=True):
    return {
        "_meta": {
            "generated_at": "2026-11-08T00:00:00+00:00",
            "source_revision": "deadbee",
        },
        "upstream": {
            "url": "https://example/upstream.json",
            "sha256": "a" * 64,
            "entries": 4871,
        },
        "merged": {
            "status": "frozen",
            "reason": "collision",
            "sha256": "b" * 64,
            "entries": 4871,
            "rate_card_sha256": "c" * 64,
        },
        "collisions": ["openrouter/z-ai/glm-5.3"],
        "upstream_fetch_failures": 1,
        "report": {"needed": needed, "reason": "collision"},
    }


def test_should_report_only_when_needed():
    assert report.should_report({"report": {"needed": False}}) is False
    assert report.should_report({"report": {"needed": True}}) is True


def test_should_close_only_when_merged_is_ok():
    assert report.should_close({"merged": {"status": "ok"}}) is False
    assert report.should_close({"merged": {"status": "ok"}}, allow_close=True) is True
    assert (
        report.should_close({"merged": {"status": "frozen"}}, allow_close=True) is False
    )
    assert (
        report.should_close({"merged": {"status": "skipped"}}, allow_close=True)
        is False
    )
    assert report.should_close({}, allow_close=True) is False


def test_issue_body_highlights_blocking_diff():
    status = _status()
    status["collision_details"] = [
        {
            "key": "openrouter/google/gemini-4-hydrogen",
            "resolution": "blocked",
            "price_equal": False,
            "overridden": False,
            "differences": [
                {
                    "field": "input_cost_per_token",
                    "from_tokens": 0,
                    "model_compare": 7.5e-7,
                    "upstream": 1.5e-6,
                },
                {
                    "field": "output_cost_per_token",
                    "from_tokens": 0,
                    "model_compare": 3.75e-6,
                    "upstream": 7.5e-6,
                },
            ],
        }
    ]
    body = report.issue_body(status, "https://example/run")
    assert "Blocking collisions" in body
    assert "| Key | Resolution | Field |" in body
    assert (
        "| `openrouter/google/gemini-4-hydrogen` | blocked | "
        "`input_cost_per_token` |" in body
    )
    assert "$0.75" in body
    assert "$1.5" in body
    assert "$3.75" in body
    assert "$7.5" in body
    assert "https://example/run" in body


def test_issue_body_lists_auto_resolved_collisions():
    status = _status()
    status["collision_details"] = [
        {
            "key": "openrouter/openai/gpt-6.2-sol",
            "resolution": "upstream",
            "price_equal": True,
            "overridden": False,
            "differences": [],
        },
        {
            "key": "openrouter/openai/gpt-6.2-astra",
            "resolution": "fragment",
            "price_equal": False,
            "overridden": True,
            "override_reason": "baseline price is intentional",
            "differences": [
                {
                    "field": "input_cost_per_token",
                    "from_tokens": 0,
                    "model_compare": 7.5e-7,
                    "upstream": 1.5e-6,
                }
            ],
        },
        {
            "key": "openrouter/google/gemini-4-hydrogen",
            "resolution": "upstream",
            "price_equal": False,
            "overridden": True,
            "differences": [],
        },
    ]
    body = report.issue_body(status, "")
    assert "Auto-resolved collisions" in body
    assert "same prices" in body
    assert "reviewed override; model-compare entry kept" in body
    assert "reviewed override; LiteLLM upstream entry kept" in body
    assert "baseline price is intentional" in body
    assert "| model-compare | `input_cost_per_token` |" in body
    assert "$0.75" in body
    assert "$1.5" in body


def test_noops_without_token(monkeypatch, tmp_path):
    path = tmp_path / "status.json"
    path.write_text(json.dumps(_status()))
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    assert report.main(["--status", str(path)]) == 0


def test_noops_when_not_needed(monkeypatch, tmp_path):
    path = tmp_path / "status.json"
    path.write_text(json.dumps(_status(needed=False)))
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")
    calls = []
    monkeypatch.setattr(report, "_request", lambda *a, **k: calls.append(a) or [])
    assert report.main(["--status", str(path)]) == 0
    assert calls == []


def test_creates_issue_when_none_matches(monkeypatch, tmp_path):
    path = tmp_path / "status.json"
    path.write_text(json.dumps(_status()))
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")
    calls = []

    def fake_request(method, url, payload=None):
        calls.append((method, url, payload))
        if method == "GET":
            return []
        return {"number": 7}

    monkeypatch.setattr(report, "_request", fake_request)
    assert report.main(["--status", str(path)]) == 0
    assert any(method == "POST" and url.endswith("/issues") for method, url, _ in calls)


def _alert_issue(number=7, **overrides):
    issue = {
        "number": number,
        "title": report.ISSUE_TITLE,
        "labels": [{"name": report.ISSUE_LABEL}],
        "body": f"Alert\n\n{report.ISSUE_MARKER}",
        "user": {"login": "github-actions[bot]"},
        "author_association": "NONE",
    }
    issue.update(overrides)
    return issue


def test_comments_when_issue_exists(monkeypatch, tmp_path):
    path = tmp_path / "status.json"
    path.write_text(json.dumps(_status()))
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")
    calls = []

    def fake_request(method, url, payload=None):
        calls.append((method, url, payload))
        if method == "GET":
            return [_alert_issue(7)]
        return {"number": 7}

    monkeypatch.setattr(report, "_request", fake_request)
    assert report.main(["--status", str(path)]) == 0
    assert any(
        method == "POST" and url.endswith("/issues/7/comments")
        for method, url, _ in calls
    )


def test_http_failure_is_a_warning(monkeypatch, tmp_path):
    path = tmp_path / "status.json"
    path.write_text(json.dumps(_status()))
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")

    def broken(*args, **kwargs):
        raise OSError("network down")

    monkeypatch.setattr(report, "_request", broken)
    assert report.main(["--status", str(path)]) == 0


def test_http_exception_is_a_warning(monkeypatch, tmp_path):
    path = tmp_path / "status.json"
    path.write_text(json.dumps(_status()))
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")

    def broken(*args, **kwargs):
        raise http.client.IncompleteRead(b"part", 10)

    monkeypatch.setattr(report, "_request", broken)
    assert report.main(["--status", str(path)]) == 0


def test_missing_status_file_is_a_noop(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")
    assert report.main(["--status", str(tmp_path / "missing.json")]) == 0


def test_closes_issue_when_map_is_healthy(monkeypatch, tmp_path):
    status = _status(needed=False)
    status["merged"]["status"] = "ok"
    status["report"] = {"needed": False, "reason": None}
    path = tmp_path / "status.json"
    path.write_text(json.dumps(status))
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")
    calls = []

    def fake_request(method, url, payload=None):
        calls.append((method, url, payload))
        if method == "GET":
            return [_alert_issue(7)]
        return {"number": 7}

    monkeypatch.setattr(report, "_request", fake_request)
    assert report.main(["--status", str(path), "--allow-close"]) == 0
    assert any(
        method == "PATCH"
        and url.endswith("/issues/7")
        and payload == {"state": "closed", "state_reason": "completed"}
        for method, url, payload in calls
    )


def test_does_not_close_issue_without_allow_close(monkeypatch, tmp_path):
    status = _status(needed=False)
    status["merged"]["status"] = "ok"
    status["report"] = {"needed": False, "reason": None}
    path = tmp_path / "status.json"
    path.write_text(json.dumps(status))
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")
    calls = []

    def fake_request(method, url, payload=None):
        calls.append((method, url, payload))
        if method == "GET":
            return [_alert_issue(7)]
        return {"number": 7}

    monkeypatch.setattr(report, "_request", fake_request)
    assert report.main(["--status", str(path)]) == 0
    assert not any(method == "PATCH" for method, _, _ in calls)
    assert calls == []


def test_does_not_close_issue_when_map_is_frozen(monkeypatch, tmp_path):
    status = _status(needed=False)
    path = tmp_path / "status.json"
    path.write_text(json.dumps(status))
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")
    calls = []

    def fake_request(method, url, payload=None):
        calls.append((method, url, payload))
        if method == "GET":
            return [_alert_issue(7)]
        return {"number": 7}

    monkeypatch.setattr(report, "_request", fake_request)
    assert report.main(["--status", str(path), "--allow-close"]) == 0
    assert not any(method == "PATCH" for method, _, _ in calls)


def test_find_open_issue_ignores_spoofed_issues_and_paginates(monkeypatch):
    monkeypatch.setenv("GITHUB_API_URL", "https://api.github.com")
    page1 = [
        # External user spoofing the title (missing label/marker/trusted author)
        {
            "number": 1,
            "title": report.ISSUE_TITLE,
            "labels": [],
            "body": report.ISSUE_MARKER,
            "user": {"login": "random-external-user"},
            "author_association": "NONE",
        },
        *[
            {
                "number": n,
                "title": f"other {n}",
                "labels": [{"name": "bug"}],
                "body": "",
            }
            for n in range(2, 101)
        ],
    ]
    page2 = [_alert_issue(150)]
    urls = []

    def fake_request(method, url, payload=None):
        urls.append(url)
        if "&page=1" in url:
            return page1
        if "&page=2" in url:
            return page2
        return []

    monkeypatch.setattr(report, "_request", fake_request)
    found = report.find_open_issue("canonical/model-compare")
    assert found is not None and found["number"] == 150
    assert len(urls) == 2


def test_api_base_refuses_non_https_github_api_url(monkeypatch):
    import urllib.error
    import pytest

    monkeypatch.setenv("GITHUB_API_URL", "http://evil.example.test")
    with pytest.raises(urllib.error.URLError, match="non-HTTPS URL"):
        report._api_base()


def test_issue_body_includes_authenticity_marker():
    assert report.ISSUE_MARKER in report.issue_body(_status(), "")


def test_find_open_issue_accepts_preexisting_bot_issue_without_marker(monkeypatch):
    monkeypatch.setenv("GITHUB_API_URL", "https://api.github.com")
    preexisting_bot = {
        "number": 42,
        "title": report.ISSUE_TITLE,
        "labels": [{"name": report.ISSUE_LABEL}],
        "body": "Legacy bot alert without marker",
        "user": {"login": "github-actions[bot]"},
        "author_association": "NONE",
    }
    squatter_with_marker = {
        "number": 99,
        "title": report.ISSUE_TITLE,
        "labels": [{"name": report.ISSUE_LABEL}],
        "body": f"Spoof {report.ISSUE_MARKER}",
        "user": {"login": "external-squatter"},
        "author_association": "NONE",
    }
    monkeypatch.setattr(
        report,
        "_request",
        lambda method, url, payload=None: [squatter_with_marker, preexisting_bot],
    )
    found = report.find_open_issue("canonical/model-compare")
    assert found is not None and found["number"] == 42


def test_report_main_handles_truncated_gzip_and_refuses_post_redirects(
    monkeypatch, tmp_path, capsys
):
    import gzip as _gzip
    import io
    import urllib.error
    import urllib.request
    import pytest
    import http_safety

    # Truncated gzip (BadGzipFile / EOFError) is handled as a warning, exit 0.
    path = tmp_path / "status.json"
    path.write_text(json.dumps(_status()))
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "canonical/model-compare")
    truncated = _gzip.compress(b"[]")[:-4]

    class TruncResp:
        headers = {}

        def __init__(self):
            self._bio = io.BytesIO(truncated)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def geturl(self):
            return "https://api.github.com/repos/canonical/model-compare/issues"

        def read(self, n=-1):
            return self._bio.read(n)

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *h: type(
            "O", (), {"open": lambda self, req, timeout=None: TruncResp()}
        )(),
    )
    assert report.main(["--status", str(path)]) == 0
    err = capsys.readouterr().err
    assert "GitHub API failed" in err and "end-of-stream" in err

    # Same-origin POST/PATCH redirects via actual create_issue / comment_issue / close_issue
    # paths are refused (preventing silent conversion to bodyless GET).
    captured_handlers = []

    def inspect_opener(*handlers):
        captured_handlers.append(handlers)

        class Opener:
            def open(self, req, timeout=None):
                handler = next(
                    h
                    for h in handlers
                    if isinstance(h, http_safety.HTTPSRedirectHandler)
                )
                handler.redirect_request(
                    req,
                    None,
                    302,
                    "Found",
                    {},
                    req.full_url + "/redirected",
                )
                raise AssertionError("redirect should have been refused")

        return Opener()

    monkeypatch.setenv("GITHUB_API_URL", "https://api.github.com")
    monkeypatch.setattr(urllib.request, "build_opener", inspect_opener)
    with pytest.raises(urllib.error.URLError, match="authenticated POST"):
        report.create_issue("canonical/model-compare", "body")
    with pytest.raises(urllib.error.URLError, match="authenticated POST"):
        report.comment_issue("canonical/model-compare", 7, "body")
    assert len(captured_handlers) == 2
