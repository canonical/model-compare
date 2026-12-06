"""Tests for the web/publish.py orchestrator (all subprocesses stubbed)."""

import hashlib
import http.client
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import publish


class _FakeResp:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def geturl(self):
        return "https://x/history.json"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _TruncatedResp:
    def read(self):
        raise http.client.IncompleteRead(b"part", 10)

    def geturl(self):
        return "https://x/history.json"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


STAMP = "2026-09-28T06:00:00Z"
BEST = "openrouter/z-ai/glm-5.3-flash"
# What resolve_revision's git rev-parse stub answers in pipeline tests.
STUB_REV = "deadbee"


def _write_artifacts(out_dir, overrides=None, best_id="z-ai/glm-5.3-flash"):
    """Write minimal valid build_site_data artifacts sharing one stamp.

    `overrides` maps an artifact name to replacement text (for mismatch and
    malformed-JSON cases); these stubs only feed publish's stamp and best
    gates. `best_id` is the bare catalog id ranked first for balanced, so it
    must match what the stubbed `--best` run wrote to best.txt.
    """
    docs = {
        "data.json": {
            "schema_version": 4,
            "generated_at": STAMP,
            "source_revision": STUB_REV,
        },
        "catalog.json": {
            "generated_at": STAMP,
            "models": [],
            "rankings": {"balanced": [best_id]},
        },
        "history.json": {"updated_at": STAMP, "snapshots": {}},
        "highlights.json": {"generated_at": "2026-09-27T00:00:00Z"},
    }
    for name, doc in docs.items():
        text = (overrides or {}).get(name)
        (out_dir / name).write_text(json.dumps(doc) if text is None else text)


def _write_litellm_artifacts(out_dir, stamp=STAMP, merged_state="skipped"):
    """Write the three required LiteLLM artifacts with matching hashes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rate_bytes = b"{}\n"
    (out_dir / "litellm_rate_card.json").write_bytes(rate_bytes)
    rate_hash = hashlib.sha256(rate_bytes).hexdigest()
    merged_bytes = b"{}\n" if merged_state in ("ok", "frozen") else None
    if merged_bytes is not None:
        (out_dir / "litellm.json").write_bytes(merged_bytes)
    steering = {
        "_meta": {
            "schema_version": 1,
            "generated_at": stamp,
            "source_revision": STUB_REV,
            "catalog_schema_version": 6,
            "rate_card_sha256": rate_hash,
            "entries": 0,
            "warnings": [],
        }
    }
    (out_dir / "litellm_steering.json").write_text(json.dumps(steering))
    merged = {
        "status": merged_state,
        "reason": "no_previous_map" if merged_state == "skipped" else None,
        "sha256": (
            hashlib.sha256(merged_bytes).hexdigest()
            if merged_bytes is not None
            else None
        ),
        "entries": len(json.loads(merged_bytes)) if merged_bytes is not None else None,
        "rate_card_sha256": rate_hash,
    }
    status = {
        "_meta": {
            "schema_version": 1,
            "generated_at": stamp,
            "source_revision": STUB_REV,
            "catalog_schema_version": 6,
        },
        "rate_card": {"sha256": rate_hash, "entries": 0},
        "upstream": {
            "url": "https://example/upstream.json",
            "sha256": None,
            "entries": None,
        },
        "merged": merged,
        "collisions": [],
        "upstream_fetch_failures": 0,
        "report": {"needed": False, "reason": None},
    }
    (out_dir / "litellm_merge_status.json").write_text(json.dumps(status))


# What the stubbed `model_compare.py --catalog` run prints: the AA and
# endpoint-drop gates read it from scratch before any other step runs.
# Catalog v5 shape: the keyed run's chain is "aa", its three disjoint match
# buckets sum to the pool's matched entries (12 + 0 + 8 = 20), and the
# depth coverage counts are candidate-scoped (40 rows over 12 models, all
# 20 candidates carrying a default-effort main score).
HEALTHY_AA = {
    "mode": "aa",
    "matched_aa": 12,
    "matched_catalog": 0,
    "matched_openrouter": 8,
    "depth_rows": 40,
    "matched_depth": 12,
    "matched_default": 20,
    "catalog_generated_at": None,
    "intelligence_index_version": 4.3,
}

# The scratch catalog's pool (Task 8): 20 candidates entered the endpoint
# stage and none dropped for endpoint reasons -- the healthy happy path.
HEALTHY_POOL = {
    "candidates": 20,
    "dropped": {
        reason: 0
        for reason in (
            "no_baseline_eligible_endpoint",
            "endpoint_fetch_failed",
        )
    },
}


@pytest.fixture(autouse=True)
def _no_aa_key(monkeypatch):
    # The AA gate depends on AA_API_KEY; keep the suite hermetic. Gate tests
    # set the key explicitly.
    monkeypatch.delenv("AA_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _no_github_sha(monkeypatch):
    # Same hermeticity for the ambient CI environment: resolve_revision
    # prefers GITHUB_SHA over the stubbed `git rev-parse`, so a leaked
    # runner SHA would replace STUB_REV in the pipeline's --revision
    # argument and reroute resolve_revision away from the git stubs. The
    # resolve_revision tests set GITHUB_SHA explicitly.
    monkeypatch.delenv("GITHUB_SHA", raising=False)


def _is_catalog_run(cmd):
    return Path(cmd[1]).name == "model_compare.py" and "--catalog" in cmd


def _catalog_payload(cmd, aa=HEALTHY_AA, pool=HEALTHY_POOL):
    """A catalog payload that satisfies both endpoint and non-ZDR checks."""
    doc = {
        "generated_at": STAMP,
        "sources": {"aa": aa},
        "pool": pool,
        "models": [],
    }
    if "--no-zdr" in cmd:
        doc["parameters"] = {"zdr_required": False}
        doc["sources"]["zdr"] = "skipped"
        doc["models"] = [
            {
                "id": f"acme/model-{i}",
                "zdr": None,
                "safety_retention": None,
            }
            for i in range(pool["candidates"])
        ]
    return json.dumps(doc)


def _fake_run(
    calls,
    simulate_build_site_data=True,
    overrides=None,
    best=BEST,
    aa=HEALTHY_AA,
    pool=HEALTHY_POOL,
    merged_state="skipped",
):
    def fake_run(
        cmd,
        cwd=None,
        stdout=None,
        check=True,
        capture_output=False,
        text=False,
        **kwargs,
    ):
        if Path(cmd[0]).name == "git":
            # resolve_revision's git rev-parse (capture_output, no stdout
            # file): never part of the recorded pipeline, it only supplies
            # the data.json stamp value.
            return subprocess.CompletedProcess(cmd, 0, stdout=STUB_REV + "\n")
        calls.append(cmd)

        def emit(payload):
            if stdout is not None:
                stdout.write(payload)
                return subprocess.CompletedProcess(cmd, 0)
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")

        if Path(cmd[1]).name == "build_site_data.py":
            if "--validate-catalog" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if simulate_build_site_data:
                _write_artifacts(Path(cmd[cmd.index("--output") + 1]).parent, overrides)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if _is_catalog_run(cmd):
            return emit(_catalog_payload(cmd, aa, pool))
        if "--json" in cmd and "--no-zdr" in cmd:
            return emit("[]")
        if "--best" in cmd:
            return emit(best + "\n")
        if Path(cmd[1]).name == "build_litellm_artifacts.py":
            _write_litellm_artifacts(
                Path(cmd[cmd.index("--output-dir") + 1]),
                merged_state=merged_state,
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return fake_run


def test_build_site_pipeline_order_and_assembly(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _fake_run(calls))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    out = tmp_path / "site"

    publish.build_site(out)

    scripts = [Path(cmd[1]).name for cmd in calls]
    assert scripts == [
        "model_compare.py",  # --catalog (first: primes the shared caches)
        "model_compare.py",  # --catalog --allow-unscored (detail only)
        "build_site_data.py",  # --validate-catalog catalog-unscored.json
        "model_compare.py",  # --best
        "model_compare.py",  # balanced --json --top 20
        "model_compare.py",  # price --json --top 20
        "model_compare.py",  # quality --json --top 20
        "model_compare.py",  # balanced --json --only-unscored
        "model_compare.py",  # price --json --only-unscored
        "model_compare.py",  # quality --json --only-unscored
        "generate_highlights.py",
        "build_litellm_artifacts.py",
        "model_compare.py",  # --catalog --no-zdr (All providers detail)
        "model_compare.py",  # --catalog --no-zdr --allow-unscored
        "build_site_data.py",  # --validate-catalog catalog-nonzdr.json
        "build_site_data.py",  # --validate-catalog catalog-unscored-nonzdr.json
        "model_compare.py",  # balanced --no-zdr (All providers rows)
        "model_compare.py",  # price --no-zdr
        "model_compare.py",  # quality --no-zdr
        "model_compare.py",  # balanced --no-zdr --only-unscored
        "model_compare.py",  # price --no-zdr --only-unscored
        "model_compare.py",  # quality --no-zdr --only-unscored
        "build_site_data.py",  # the data.json build
    ]
    assert "--catalog" in calls[0]
    assert "--best" in calls[3]
    best_cmd = next(cmd for cmd in calls if "--best" in cmd)
    assert not any(a == "--priority" for a in best_cmd)
    catalog_calls = [
        cmd
        for cmd in calls
        if Path(cmd[1]).name == "model_compare.py" and "--catalog" in cmd
    ]
    assert len(catalog_calls) == 4
    assert sum(1 for cmd in catalog_calls if "--no-zdr" in cmd) == 2
    assert sum(1 for cmd in catalog_calls if "--allow-unscored" in cmd) == 2
    json_calls = [cmd for cmd in calls if "--json" in cmd]
    assert [
        json_calls[i][json_calls[i].index("--priority") + 1]
        for i in range(len(json_calls))
    ] == ["balanced", "balanced", "price", "price", "quality", "quality"] * 2
    assert (out / "best.txt").read_text().strip() == "openrouter/z-ai/glm-5.3-flash"
    # Every ranking run must agree on the safety-retention mode: --best off one
    # setting and the tables off another lets best.txt name an unranked model.
    model_compare_calls = [
        cmd for cmd in calls if Path(cmd[1]).name == "model_compare.py"
    ]
    assert len(model_compare_calls) == 17
    for cmd in model_compare_calls:
        assert cmd[cmd.index("--safety-retention") + 1] == "google"
    for cmd in json_calls:
        assert cmd[cmd.index("--top") + 1] == "20"
        if "--only-unscored" in cmd:
            assert "--allow-unscored" not in cmd
        else:
            assert "--allow-unscored" not in cmd
            assert "--only-unscored" not in cmd
    best_call = next(cmd for cmd in model_compare_calls if "--best" in cmd)
    assert "--allow-unscored" not in best_call
    assert "--only-unscored" not in best_call
    assert (out / "index.html").is_file()
    assert (out / "style.css").is_file()
    assert (out / "app.js").is_file()
    assert (out / "litellm_rate_card.json").is_file()
    assert (out / "litellm_steering.json").is_file()
    assert (out / "litellm_merge_status.json").is_file()
    for name in FAVICON_FILES:
        assert (out / name).is_file()

    # Downstream argument wiring is the riskiest surface: pin it exactly.
    gh_cmd = next(cmd for cmd in calls if Path(cmd[1]).name == "generate_highlights.py")
    assert gh_cmd[2::2] == ["--catalog", "--history", "--prev-highlights", "--output"]
    gh_paths = [Path(p) for p in gh_cmd[3::2]]
    assert gh_paths[0].name == "catalog.json"
    assert gh_paths[3].name == "highlights-new.json"
    assert all(p.parent == gh_paths[0].parent for p in gh_paths)

    nonzdr_calls = [cmd for cmd in calls if "--no-zdr" in cmd]
    assert nonzdr_calls
    for cmd in nonzdr_calls:
        assert "--zdr-facts" in cmd, cmd

    validate_cmds = [cmd for cmd in calls if "--validate-catalog" in cmd]
    assert len(validate_cmds) == 3
    validated = {
        Path(cmd[cmd.index("--validate-catalog") + 1]).name for cmd in validate_cmds
    }
    assert validated == {
        "catalog-unscored.json",
        "catalog-nonzdr.json",
        "catalog-unscored-nonzdr.json",
    }
    bsd_cmd = next(
        cmd
        for cmd in calls
        if Path(cmd[1]).name == "build_site_data.py" and "--validate-catalog" not in cmd
    )
    assert bsd_cmd[2:14:2] == [
        "--best-file",
        "--output",
        "--catalog-file",
        "--nonzdr-catalog-file",
        "--history-prev-file",
        "--highlights-file",
    ]
    bsd_paths = [Path(p) for p in bsd_cmd[3:15:2]]
    scratch_dir = gh_paths[0].parent
    assert bsd_paths[0] == scratch_dir / "best.txt"
    assert bsd_paths[1] == scratch_dir / "data.json"
    assert bsd_paths[2] == scratch_dir / "catalog.json"
    assert bsd_paths[3] == scratch_dir / "catalog-nonzdr.json"
    assert bsd_cmd[14:16] == ["--revision", STUB_REV]
    tail = bsd_cmd[16:]
    priority_values = [tail[i + 1] for i, arg in enumerate(tail) if arg == "--priority"]
    nonzdr_values = [
        tail[i + 1] for i, arg in enumerate(tail) if arg == "--nonzdr-priority"
    ]
    assert [p.split("=", 1)[0] for p in priority_values] == [
        "balanced",
        "price",
        "quality",
    ]
    assert [p.split("=", 1)[0] for p in nonzdr_values] == [
        "balanced",
        "price",
        "quality",
    ]
    unscored_values = [
        tail[i + 1] for i, arg in enumerate(tail) if arg == "--unscored-priority"
    ]
    nonzdr_unscored_values = [
        tail[i + 1] for i, arg in enumerate(tail) if arg == "--nonzdr-unscored-priority"
    ]
    assert [p.split("=", 1)[0] for p in unscored_values] == [
        "balanced",
        "price",
        "quality",
    ]
    assert [p.split("=", 1)[0] for p in nonzdr_unscored_values] == [
        "balanced",
        "price",
        "quality",
    ]
    assert all(
        Path(p.split("=", 1)[1]).parent == gh_paths[0].parent
        for p in priority_values
        + nonzdr_values
        + unscored_values
        + nonzdr_unscored_values
    )


def test_build_site_deploys_ok_merged_litellm_map(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _fake_run(calls, merged_state="ok"))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    out = tmp_path / "site"
    publish.build_site(out)
    assert (out / "litellm.json").is_file()
    assert json.loads((out / "litellm.json").read_text()) == {}


def test_build_site_degrades_when_litellm_upstream_fails(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _fake_run(calls))

    def fetch(url):
        if url == publish.LITELLM_UPSTREAM_URL:
            raise RuntimeError("upstream down")
        return None

    monkeypatch.setattr(publish, "fetch_prev", fetch)
    out = tmp_path / "site"
    publish.build_site(out)
    assert (out / "data.json").is_file()


def test_build_site_aborts_when_previous_history_fails(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _fake_run(calls))

    def fetch(url):
        if url == publish.PREV_HISTORY_URL:
            raise RuntimeError("previous artifact unavailable")
        return None

    monkeypatch.setattr(publish, "fetch_prev", fetch)
    with pytest.raises(RuntimeError, match="previous artifact"):
        publish.build_site(tmp_path / "site")


def test_run_validate_catalog_rejects_a_malformed_document(tmp_path):
    # The publish path must invoke the real validator, not no-op it.
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"schema_version": 6}))
    with pytest.raises(subprocess.CalledProcessError):
        publish.run_validate_catalog(
            Path(__file__).resolve().parent / "build_site_data.py", path
        )


def test_build_site_removes_stale_merged_map(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _fake_run(calls))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    out = tmp_path / "site"
    out.mkdir()
    (out / "litellm.json").write_text("{}")
    publish.build_site(out)
    assert not (out / "litellm.json").exists()


def test_build_site_fails_loudly(tmp_path, monkeypatch):
    def boom(cmd, cwd=None, stdout=None, check=True, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(publish.subprocess, "run", boom)
    with pytest.raises(subprocess.CalledProcessError):
        publish.build_site(tmp_path / "site")


def test_fetch_prev_retries_transient_failures(monkeypatch):
    attempts = []
    sleeps = []

    def flaky(req, timeout=None):
        attempts.append(1)
        if len(attempts) < 3:
            raise urllib.error.URLError("transient")
        return _FakeResp(b"cached")

    monkeypatch.setattr(publish, "_open_prev", flaky)
    monkeypatch.setattr(publish.time, "sleep", sleeps.append)
    assert publish.fetch_prev("https://x/history.json") == b"cached"
    assert len(attempts) == 3
    assert sleeps == [1, 2]


def test_fetch_prev_gives_up_after_attempts(monkeypatch):
    attempts = []

    def down(req, timeout=None):
        attempts.append(1)
        raise urllib.error.URLError("down")

    monkeypatch.setattr(publish, "_open_prev", down)
    monkeypatch.setattr(publish.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="previous artifact"):
        publish.fetch_prev("https://x/history.json")
    assert len(attempts) == 3


def test_fetch_prev_handles_truncated_body(monkeypatch):
    attempts = []

    def truncated(req, timeout=None):
        attempts.append(1)
        return _TruncatedResp()

    monkeypatch.setattr(publish, "_open_prev", truncated)
    monkeypatch.setattr(publish.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="previous artifact"):
        publish.fetch_prev("https://x/history.json")
    assert len(attempts) == 3


def test_fetch_prev_returns_none_on_404(monkeypatch):
    def missing(req, timeout=None):
        raise urllib.error.HTTPError(
            "https://x/history.json", 404, "not found", {}, None
        )

    monkeypatch.setattr(publish, "_open_prev", missing)
    monkeypatch.setattr(publish.time, "sleep", lambda s: None)
    assert publish.fetch_prev("https://x/history.json") is None


def test_fetch_prev_raises_on_transient_error(monkeypatch):
    def boom(req, timeout=None):
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(publish, "_open_prev", boom)
    monkeypatch.setattr(publish.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="previous artifact"):
        publish.fetch_prev("https://x/history.json")


def test_fetch_prev_rejects_plaintext_redirect(monkeypatch):
    handler = publish._HTTPSOnlyRedirectHandler()
    req = urllib.request.Request(
        "https://canonical.github.io/model-compare/history.json"
    )
    with pytest.raises(urllib.error.URLError, match="non-HTTPS"):
        handler.redirect_request(
            req,
            None,
            301,
            "Moved",
            {},
            "http://model-compare.dev/history.json",
        )


def test_fetch_success_feeds_prev_files_to_generators(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, cwd=None, stdout=None, check=True, **kwargs):
        if Path(cmd[0]).name == "git":
            return subprocess.CompletedProcess(cmd, 0, stdout=STUB_REV + "\n")
        if _is_catalog_run(cmd):
            payload = _catalog_payload(cmd)
            if stdout is None:
                return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")
            stdout.write(payload)
        if "--best" in cmd:
            if stdout is None:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="openrouter/x/y\n", stderr=""
                )
            stdout.write("openrouter/x/y\n")
        if "--json" in cmd and stdout is None:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if Path(cmd[1]).name == "build_litellm_artifacts.py":
            _write_litellm_artifacts(Path(cmd[cmd.index("--output-dir") + 1]))
        if Path(cmd[1]).name == "build_site_data.py":
            if "--validate-catalog" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            prev_arg = Path(cmd[cmd.index("--history-prev-file") + 1])
            # read during the call: the scratch dir is removed afterwards
            seen["history_bytes"] = prev_arg.read_bytes() if prev_arg.exists() else None
            _write_artifacts(Path(cmd[cmd.index("--output") + 1]).parent, best_id="x/y")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(publish.subprocess, "run", fake_run)
    monkeypatch.setattr(publish, "fetch_prev", lambda url: b'{"snapshots": []}')
    publish.build_site(tmp_path / "site")
    assert seen["history_bytes"] == b'{"snapshots": []}'


def test_build_site_fails_when_expected_artifacts_missing(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, cwd=None, stdout=None, check=True, **kwargs):
        if Path(cmd[0]).name == "git":
            return subprocess.CompletedProcess(cmd, 0, stdout=STUB_REV + "\n")
        calls.append(cmd)
        if _is_catalog_run(cmd):
            payload = _catalog_payload(cmd)
            if stdout is None:
                return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")
            stdout.write(payload)
        if "--best" in cmd:
            stdout.write("openrouter/x/y\n")
        if "--json" in cmd and stdout is None:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(publish.subprocess, "run", fake_run)
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    with pytest.raises(RuntimeError):
        publish.build_site(tmp_path / "site")


@pytest.mark.parametrize(
    "name, doc",
    [
        (
            "data.json",
            {
                "schema_version": 4,
                "generated_at": "2026-09-27T06:00:00Z",
                "source_revision": STUB_REV,
            },
        ),
        ("history.json", {"updated_at": "2026-09-27T06:00:00Z", "snapshots": {}}),
    ],
)
def test_build_site_fails_on_generated_at_mismatch(tmp_path, monkeypatch, name, doc):
    overrides = {name: json.dumps(doc)}
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], overrides=overrides))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    with pytest.raises(RuntimeError, match="generated_at mismatch") as exc:
        publish.build_site(tmp_path / "site")
    assert "2026-09-27T06:00:00Z" in str(exc.value)
    assert STAMP in str(exc.value)


def test_build_site_ignores_highlights_stamp(tmp_path, monkeypatch):
    # highlights.json keeps its own writing time (24h LLM-reuse window).
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([]))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    publish.build_site(tmp_path / "site")


@pytest.mark.parametrize("name", ["data.json", "catalog.json", "history.json"])
def test_build_site_fails_on_malformed_artifact(tmp_path, monkeypatch, name):
    overrides = {name: "{not json"}
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], overrides=overrides))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    with pytest.raises(RuntimeError, match=name):
        publish.build_site(tmp_path / "site")


@pytest.mark.parametrize(
    "name, doc",
    [
        ("history.json", {"snapshots": {}}),
        ("history.json", {"updated_at": STAMP}),
        ("data.json", {}),
        (
            "data.json",
            {"generated_at": STAMP, "source_revision": STUB_REV},
        ),  # missing only schema_version
        # missing only source_revision
        ("data.json", {"schema_version": 4, "generated_at": STAMP}),
        (
            "data.json",
            {"schema_version": 2, "generated_at": STAMP, "source_revision": STUB_REV},
        ),
        # strict identity: 3.0 compares equal to 3 but is not v3; True is a
        # bool, not an int
        (
            "data.json",
            {
                "schema_version": True,
                "generated_at": STAMP,
                "source_revision": STUB_REV,
            },
        ),
        (
            "data.json",
            {"schema_version": 3.0, "generated_at": STAMP, "source_revision": STUB_REV},
        ),
        ("catalog.json", []),
        # the best.txt gate reads rankings; a catalog without them is broken
        ("catalog.json", {"generated_at": STAMP, "models": []}),
    ],
)
def test_build_site_fails_on_missing_stamp_fields(tmp_path, monkeypatch, name, doc):
    overrides = {name: json.dumps(doc)}
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], overrides=overrides))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    with pytest.raises(RuntimeError, match=name):
        publish.build_site(tmp_path / "site")


def test_build_site_requires_data_json_schema_version(tmp_path, monkeypatch):
    # Regression pin for the required-tuple half of the gate: a data.json
    # missing only schema_version must fail at load ("lacks"), not slip
    # through to a later check -- reverting the tuple to ("generated_at",)
    # must turn this red. The version VALUE (now 3) is pinned separately in
    # test_data_json_version_pin_is_3.
    overrides = {
        "data.json": json.dumps({"generated_at": STAMP, "source_revision": STUB_REV})
    }
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], overrides=overrides))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    with pytest.raises(RuntimeError, match="data.json lacks schema_version"):
        publish.build_site(tmp_path / "site")


def test_build_site_requires_data_json_source_revision(tmp_path, monkeypatch):
    # Regression pin for the required-tuple half of the gate: a data.json
    # missing only source_revision must fail at load ("lacks"), not slip
    # through to a later check -- reverting the tuple to
    # ("schema_version", "generated_at") must turn this red. _load_artifact
    # names every absent key at once, so the exact one-key message proves
    # the other two were present.
    overrides = {"data.json": json.dumps({"schema_version": 4, "generated_at": STAMP})}
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], overrides=overrides))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    with pytest.raises(RuntimeError, match="data.json lacks source_revision"):
        publish.build_site(tmp_path / "site")


def test_data_json_version_pin_is_3(tmp_path, monkeypatch):
    # publish imports nothing from build_site_data, so check_stamps pins the
    # expected data.json version itself: a stale v1 document must fail, the
    # pinned v3 must pass.
    overrides = {
        "data.json": json.dumps(
            {"schema_version": 1, "generated_at": STAMP, "source_revision": STUB_REV}
        )
    }
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], overrides=overrides))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    with pytest.raises(RuntimeError, match="data.json schema_version must be 4, got 1"):
        publish.build_site(tmp_path / "site")
    # v3 passes: rerun with the happy-path fixtures (no v1 override).
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], overrides=None))
    publish.build_site(tmp_path / "site")


def _pool_catalog(candidates=0, no_baseline=0, fetch_failed=0, extra_dropped=None):
    """A scratch catalog carrying the pool the endpoint-drop gate reads."""
    dropped = {
        "no_baseline_eligible_endpoint": no_baseline,
        "endpoint_fetch_failed": fetch_failed,
    }
    dropped.update(extra_dropped or {})
    return {
        "generated_at": STAMP,
        "pool": {"candidates": candidates, "dropped": dropped},
    }


def test_endpoint_drop_rate_gate_passes_under_threshold(tmp_path):
    # 2% of entered candidates dropped is provider churn, not an exodus;
    # exactly the 5% threshold passes too (the gate is strict >).
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(_pool_catalog(candidates=98, no_baseline=1, fetch_failed=1))
    )
    publish.check_endpoint_drops(path)  # must not raise
    path.write_text(
        json.dumps(
            _pool_catalog(
                candidates=95,
                no_baseline=3,
                fetch_failed=2,
                extra_dropped={"context": 100},
            )
        )
    )
    publish.check_endpoint_drops(path)  # must not raise


def test_endpoint_drop_rate_gate_accepts_endpoint_state_churn(tmp_path):
    # 4 semantic + 2 fetch drops of 100 is ordinary endpoint-state churn.
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(_pool_catalog(candidates=94, no_baseline=4, fetch_failed=2))
    )
    publish.check_endpoint_drops(path)


def test_endpoint_drop_rate_gate_accepts_the_live_capability_drops(tmp_path):
    # The live ZDR pool: 31 of 87 entered models have no endpoint that meets
    # the 1M prompt/tool/policy gates. That is expected filtering, not a wipe.
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(_pool_catalog(candidates=56, no_baseline=31)))
    publish.check_endpoint_drops(path)


def test_endpoint_drop_rate_gate_counts_post_stage_no_quality(tmp_path):
    # Six fetch drops among 90 scored survivors plus 30 no-quality drops is
    # 6/126 = 4.76%, under the 5% limit; omitting no-quality would read 6/96
    # and fail.
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            _pool_catalog(
                candidates=90,
                fetch_failed=6,
                extra_dropped={"no quality": 30},
            )
        )
    )
    publish.check_endpoint_drops(path)


def test_nonzdr_drop_gate_counts_post_stage_no_quality(tmp_path):
    doc = _nonzdr_catalog(20, no_baseline=30, **{"no quality": 50})
    path = tmp_path / "catalog-nonzdr.json"
    path.write_text(json.dumps(doc))
    # 30/100 = 30%, under the 50% wipe gate; omitting no-quality would read
    # 30/50 and fail.
    publish.check_nonzdr_catalog(path)


def test_endpoint_drop_rate_gate_fails_on_fetch_churn(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(_pool_catalog(candidates=90, fetch_failed=6)))
    with pytest.raises(RuntimeError, match="endpoint fetches dropped"):
        publish.check_endpoint_drops(path)


def test_endpoint_drop_rate_gate_fails_on_semantic_mass_drop(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(_pool_catalog(candidates=20, no_baseline=80)))
    with pytest.raises(RuntimeError, match="endpoint stage dropped"):
        publish.check_endpoint_drops(path)


def test_endpoint_drop_rate_gate_zero_denominator_safe(tmp_path):
    # Unreachable in a real publish (check_best fails on empty rankings
    # first) but the gate must still not divide by zero if reached.
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(_pool_catalog()))
    publish.check_endpoint_drops(path)  # must not raise


def _catalog_ranking(balanced):
    return json.dumps(
        {"generated_at": STAMP, "models": [], "rankings": {"balanced": balanced}}
    )


@pytest.mark.parametrize(
    "best", ["z-ai/glm-5.3-flash", "openrouter/z-ai/glm-5.3-flash"]
)
def test_best_gate_accepts_bare_and_qualified_ids(tmp_path, monkeypatch, best):
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], best=best))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    publish.build_site(tmp_path / "site")  # must not raise


@pytest.mark.parametrize(
    "best",
    [
        "openrouter/acme/other",
        # exact membership, never prefix stripping
        "openrouter/openrouter/z-ai/glm-5.3-flash",
        "z-ai/glm-5.3",
    ],
)
def test_best_gate_rejects_mismatch_naming_both(tmp_path, monkeypatch, best):
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], best=best))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    with pytest.raises(RuntimeError, match="best.txt") as exc:
        publish.build_site(tmp_path / "site")
    assert best in str(exc.value)
    assert "z-ai/glm-5.3-flash" in str(exc.value)


@pytest.mark.parametrize(
    "catalog_text",
    [
        pytest.param(_catalog_ranking([]), id="empty"),
        pytest.param(
            json.dumps({"generated_at": STAMP, "rankings": {}}), id="no-balanced"
        ),
        pytest.param(
            json.dumps({"generated_at": STAMP, "rankings": ["x"]}), id="not-dict"
        ),
        pytest.param(_catalog_ranking([7]), id="non-string-top"),
    ],
)
def test_best_gate_rejects_unusable_rankings(tmp_path, monkeypatch, catalog_text):
    overrides = {"catalog.json": catalog_text}
    monkeypatch.setattr(publish.subprocess, "run", _fake_run([], overrides=overrides))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    with pytest.raises(RuntimeError, match="rankings.balanced"):
        publish.build_site(tmp_path / "site")


def _catalog_run(aa, calls):
    """Stub the pipeline; the --catalog run prints the given AA sources."""
    return _fake_run(calls, aa=aa)


PUBLISH_ARTIFACTS = (
    "data.json",
    "catalog.json",
    "history.json",
    "highlights.json",
    "best.txt",
    "index.html",
    "plugin.html",
    "how-to-use.html",
    "faq.html",
    "style.css",
    "app.js",
    "plugin.js",
    "favicon.svg",
    "favicon-16x16.png",
    "favicon-32x32.png",
    "apple-touch-icon.png",
    "picks-dialog.png",
    "report-dialog.png",
)

# The favicon set copies with the site assets; pinned here and in
# publish.build_site so a renamed icon fails the publish, not the tab.
FAVICON_FILES = (
    "favicon.svg",
    "favicon-16x16.png",
    "favicon-32x32.png",
    "apple-touch-icon.png",
)


def _litellm_catalog():
    return {"generated_at": STAMP, "models": []}


def test_check_litellm_accepts_skipped(tmp_path):
    _write_litellm_artifacts(tmp_path)
    publish.check_litellm(tmp_path, _litellm_catalog())


def test_check_litellm_rejects_hash_mismatch(tmp_path):
    _write_litellm_artifacts(tmp_path)
    steering = json.loads((tmp_path / "litellm_steering.json").read_text())
    steering["_meta"]["rate_card_sha256"] = "0" * 64
    (tmp_path / "litellm_steering.json").write_text(json.dumps(steering))
    with pytest.raises(RuntimeError, match="rate_card_sha256"):
        publish.check_litellm(tmp_path, _litellm_catalog())


def test_check_litellm_rejects_missing_map_when_ok(tmp_path):
    _write_litellm_artifacts(tmp_path)
    status = json.loads((tmp_path / "litellm_merge_status.json").read_text())
    status["merged"]["status"] = "ok"
    (tmp_path / "litellm_merge_status.json").write_text(json.dumps(status))
    with pytest.raises(RuntimeError):
        publish.check_litellm(tmp_path, _litellm_catalog())


def test_check_litellm_rejects_present_map_when_skipped(tmp_path):
    _write_litellm_artifacts(tmp_path)
    (tmp_path / "litellm.json").write_text("{}")
    with pytest.raises(RuntimeError):
        publish.check_litellm(tmp_path, _litellm_catalog())


def test_check_litellm_accepts_frozen_map_with_old_keys(tmp_path):
    _write_litellm_artifacts(tmp_path)
    merged = b'{"old/key": {}}\n'
    (tmp_path / "litellm.json").write_bytes(merged)
    status = json.loads((tmp_path / "litellm_merge_status.json").read_text())
    status["merged"].update(
        {
            "status": "frozen",
            "reason": "collision",
            "sha256": hashlib.sha256(merged).hexdigest(),
            "entries": 1,
            "rate_card_sha256": "0" * 64,
        }
    )
    status["collisions"] = ["openrouter/z-ai/glm-5.3"]
    (tmp_path / "litellm_merge_status.json").write_text(json.dumps(status))
    publish.check_litellm(tmp_path, _litellm_catalog())


def test_check_litellm_rejects_missing_rate_card(tmp_path):
    _write_litellm_artifacts(tmp_path)
    (tmp_path / "litellm_rate_card.json").unlink()
    with pytest.raises(RuntimeError, match="litellm_rate_card.json"):
        publish.check_litellm(tmp_path, _litellm_catalog())


def test_check_litellm_rejects_key_parity_drift(tmp_path):
    _write_litellm_artifacts(tmp_path)
    steering = json.loads((tmp_path / "litellm_steering.json").read_text())
    steering["openrouter/ghost/model"] = {"provider": {}}
    (tmp_path / "litellm_steering.json").write_text(json.dumps(steering))
    with pytest.raises(RuntimeError, match="keys do not match"):
        publish.check_litellm(tmp_path, _litellm_catalog())


def test_check_litellm_rejects_stale_steering_stamp(tmp_path):
    _write_litellm_artifacts(tmp_path)
    steering = json.loads((tmp_path / "litellm_steering.json").read_text())
    steering["_meta"]["generated_at"] = "2000-01-01T00:00:00+00:00"
    (tmp_path / "litellm_steering.json").write_text(json.dumps(steering))
    with pytest.raises(RuntimeError, match="generated_at"):
        publish.check_litellm(tmp_path, _litellm_catalog())


def test_check_litellm_rejects_stale_status_stamp(tmp_path):
    _write_litellm_artifacts(tmp_path)
    status = json.loads((tmp_path / "litellm_merge_status.json").read_text())
    status["_meta"]["generated_at"] = "2000-01-01T00:00:00+00:00"
    (tmp_path / "litellm_merge_status.json").write_text(json.dumps(status))
    with pytest.raises(RuntimeError, match="generated_at"):
        publish.check_litellm(tmp_path, _litellm_catalog())


def test_check_litellm_rejects_frozen_hash_mismatch(tmp_path):
    _write_litellm_artifacts(tmp_path)
    (tmp_path / "litellm.json").write_bytes(b'{"old/key": {}}\n')
    status = json.loads((tmp_path / "litellm_merge_status.json").read_text())
    status["merged"] = {
        "status": "frozen",
        "reason": "collision",
        "sha256": "0" * 64,
        "entries": 1,
        "rate_card_sha256": "0" * 64,
    }
    (tmp_path / "litellm_merge_status.json").write_text(json.dumps(status))
    with pytest.raises(RuntimeError, match="merged hash does not match"):
        publish.check_litellm(tmp_path, _litellm_catalog())


def test_publish_workflow_has_litellm_reporting():
    repo = Path(__file__).resolve().parent.parent
    text = (repo / ".github" / "workflows" / "publish.yml").read_text()
    assert "permissions: {}" in text
    assert "persist-credentials: false" in text
    assert "--require-hashes -r requirements-test.txt" in text
    assert "issues: write" in text
    assert "retention-days: 1" in text
    assert "report_litellm_merge.py" in text
    assert "if: always()" in text
    assert "needs.deploy.result" in text
    assert "--allow-close" in text
    # Least-privilege job isolation: test/build/deploy/report are separate jobs
    # and the secret-bearing build job neither installs pytest nor holds
    # issues: write or pages: write.
    build_section = text[text.index("  build:\n") : text.index("  deploy:\n")]
    assert "if: github.ref == 'refs/heads/main'" in build_section
    assert "pip install" not in build_section
    assert "issues: write" not in build_section
    assert "pages: write" not in build_section
    assert "AA_API_KEY" in build_section
    test_section = text[text.index("  test:\n") : text.index("  build:\n")]
    assert "AA_API_KEY" not in test_section
    assert "OPENROUTER_API_KEY" not in test_section
    assert "issues: write" not in test_section


def test_publish_copies_the_faq_page(tmp_path, monkeypatch):
    # The FAQ is a static sibling of index.html; a page that is not in the
    # copy list and the artifact check would 404 in production while
    # passing every local test (issue #20).
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _fake_run(calls))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    out = tmp_path / "site"
    publish.build_site(out)
    assert (out / "faq.html").is_file()


def test_faq_explains_safety_retention_without_cli_flags():
    site = Path(__file__).resolve().parent / "site"
    faq = (site / "faq.html").read_text(encoding="utf-8")
    assert "Safety Retention" in faq
    assert "--safety-retention" not in faq


def test_faq_page_is_linked_from_the_index_footer_and_answers_routing():
    site = Path(__file__).resolve().parent / "site"
    faq = (site / "faq.html").read_text(encoding="utf-8")
    howto = (site / "how-to-use.html").read_text(encoding="utf-8")
    index = (site / "index.html").read_text(encoding="utf-8")
    # Linked from the tab bar on every page, not buried in a section.
    nav_at = index.index('<nav class="sitenav"')
    assert 'href="faq.html"' in index[nav_at : index.index("</nav>", nav_at)]
    assert 'href="how-to-use.html"' in index[nav_at : index.index("</nav>", nav_at)]
    # Same shell as the index page: shared stylesheet, same CSP posture.
    assert 'href="style.css?v=0.8.0-11"' in faq
    assert "Content-Security-Policy" in faq
    assert "default-src 'none'" in faq
    # Conceptual table questions are on FAQ (without unexplained CLI flags);
    # procedural guides (OpenCode, steering, endpoint verification, published
    # JSON feeds, and LiteLLM) are on How to use.
    for needle in ("PREC", "cheapest", "#max", ":free", "ZDR", "model_compare.py"):
        assert needle in faq, needle
    for cli_jargon in ("--input-share", "--min-context", "--exclude-free"):
        assert cli_jargon not in faq, cli_jargon
    for needle in (
        "best.txt",
        "data.json",
        "catalog.json",
        "steering",
        "extra_body",
        "provider",
        "litellm.json",
        "LITELLM_MODEL_COST_MAP_URL",
    ):
        assert needle in howto, needle
    assert "copy-model" not in howto


def test_publish_healthy_aa_v5_fixture(tmp_path, monkeypatch):
    # The fixture every pipeline test publishes through the AA gate must
    # stay producer-faithful: exactly the v5 sources.aa shape build_catalog
    # emits for a keyed run, and the gate accepts it with the key set.
    assert set(HEALTHY_AA) == {
        "mode",
        "matched_aa",
        "matched_catalog",
        "matched_openrouter",
        "depth_rows",
        "matched_depth",
        "matched_default",
        "catalog_generated_at",
        "intelligence_index_version",
    }
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _catalog_run(HEALTHY_AA, calls))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    monkeypatch.setenv("AA_API_KEY", "dummy-key")
    publish.build_site(tmp_path / "site")


@pytest.mark.parametrize("matched_aa", [12, 1])
def test_build_site_aa_gate_passes_live_aa(tmp_path, monkeypatch, matched_aa):
    # The only live shape: the AA chain ran (mode "aa") and at least one
    # model's quality came from it (matched_aa > 0).
    calls = []
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        _catalog_run(
            {
                "mode": "aa",
                "matched_aa": matched_aa,
                "depth_rows": 10,
                "matched_default": matched_aa,
            },
            calls,
        ),
    )
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    monkeypatch.setenv("AA_API_KEY", "dummy-key")
    publish.build_site(tmp_path / "site")


def test_build_site_aa_gate_fails_when_aa_absent_despite_key(tmp_path, monkeypatch):
    # mode "none" says no live AA data stands behind the quality -- a keyed
    # publish must not deploy it.
    calls = []
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        _catalog_run({"mode": "none", "matched_aa": 0}, calls),
    )
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    monkeypatch.setenv("AA_API_KEY", "dummy-key")
    with pytest.raises(RuntimeError, match="AA_API_KEY is set"):
        publish.build_site(tmp_path / "site")


def test_build_site_aa_gate_fails_when_aa_yields_no_matches(tmp_path, monkeypatch):
    # Regression (the v3 gate read the fallback label alone): mode "aa"
    # with zero AA-matched models means the quality actually came from
    # OpenRouter's snapshot, not from the live AA API the key paid for.
    calls = []
    monkeypatch.setattr(
        publish.subprocess, "run", _catalog_run({"mode": "aa", "matched_aa": 0}, calls)
    )
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    monkeypatch.setenv("AA_API_KEY", "dummy-key")
    with pytest.raises(RuntimeError, match="AA_API_KEY is set") as exc:
        publish.build_site(tmp_path / "site")
    assert "matched_aa" in str(exc.value)


def test_check_aa_source_requires_depth_rows_and_default_matches(
    tmp_path, monkeypatch, capsys
):
    # The v6 depth gates: a keyed publish must prove the AA API produced
    # per-effort rows and at least one candidate has quality coverage.
    # Coverage below 25% is a warning, never a failure.
    monkeypatch.setenv("AA_API_KEY", "dummy-key")
    path = tmp_path / "catalog.json"

    def write(aa, candidates=20):
        path.write_text(
            json.dumps({"sources": {"aa": aa}, "pool": {"candidates": candidates}})
        )

    healthy = {**HEALTHY_AA, "depth_rows": 10, "matched_default": 10}
    write({**healthy, "depth_rows": 0})
    with pytest.raises(RuntimeError, match="depth_rows"):
        publish.check_aa_source(path)
    write({**healthy, "matched_default": 0})
    with pytest.raises(RuntimeError, match="matched_default"):
        publish.check_aa_source(path)
    write({**healthy, "matched_default": 4})  # 4/20 = 20% < 25%
    publish.check_aa_source(path)
    err = capsys.readouterr().err
    assert "quality-coverage is 4 of 20 candidates" in err
    assert "quality records cover few candidates" in err
    assert "25%" in err


@pytest.mark.parametrize(
    "aa",
    [
        {},  # the block is missing entirely
        {"mode": None, "matched_aa": 3},  # mode is not a chain name
        # the page scrape was removed; its label can no longer be produced
        {"mode": "scrape", "matched_aa": 3},
        {"mode": "psychic", "matched_aa": 1},  # unknown chain
        {"mode": "aa", "matched_aa": "3"},  # a count that is not an integer
        {"mode": "aa", "matched_aa": True},  # bools are not counts
    ],
)
def test_build_site_aa_gate_fails_closed_on_unusable_block(tmp_path, monkeypatch, aa):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _catalog_run(aa, calls))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    monkeypatch.setenv("AA_API_KEY", "dummy-key")
    with pytest.raises(RuntimeError, match="AA_API_KEY is set"):
        publish.build_site(tmp_path / "site")


@pytest.mark.parametrize("key", [None, ""])
def test_build_site_aa_gate_inactive_without_key(tmp_path, monkeypatch, key):
    calls = []
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        _catalog_run({"mode": "none", "matched_aa": 0}, calls),
    )
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    if key is not None:
        monkeypatch.setenv("AA_API_KEY", key)
    publish.build_site(tmp_path / "site")


def test_build_site_aa_gate_inactive_without_key_even_if_block_unusable(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _catalog_run({}, calls))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    publish.build_site(tmp_path / "site")


def test_build_site_aa_gate_runs_before_any_artifact_is_written(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        _catalog_run({"mode": "none", "matched_aa": 0}, calls),
    )
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    monkeypatch.setenv("AA_API_KEY", "dummy-key")
    out = tmp_path / "site"
    with pytest.raises(RuntimeError, match="AA_API_KEY is set"):
        publish.build_site(out)
    assert [name for name in PUBLISH_ARTIFACTS if (out / name).exists()] == []
    # nothing after the --catalog run may have started
    assert len(calls) == 1 and _is_catalog_run(calls[0])


def test_build_site_endpoint_gate_runs_before_any_artifact_is_written(
    tmp_path, monkeypatch
):
    # Both gates read the scratch catalog before anything else runs: a
    # drop-rate exodus must write no publish artifacts to output_dir.
    exodus = {
        "candidates": 90,
        "dropped": {
            "no_baseline_eligible_endpoint": 0,
            "endpoint_fetch_failed": 6,
        },
    }
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _fake_run(calls, pool=exodus))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    out = tmp_path / "site"
    with pytest.raises(RuntimeError, match="endpoint fetches dropped"):
        publish.build_site(out)
    assert [name for name in PUBLISH_ARTIFACTS if (out / name).exists()] == []
    assert len(calls) == 1 and _is_catalog_run(calls[0])


def test_main_output_dir(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(publish, "build_site", lambda out: seen.setdefault("out", out))
    rc = publish.main(["--output-dir", str(tmp_path / "deploy")])
    assert rc == 0
    assert seen["out"] == tmp_path / "deploy"


def test_main_output_dir_default(monkeypatch):
    seen = {}
    monkeypatch.setattr(publish, "build_site", lambda out: seen.setdefault("out", out))
    rc = publish.main([])
    assert rc == 0
    assert seen["out"] == publish.REPO_ROOT / "_site"


# ---------------------------------------------------------------------------
# resolve_revision: the site's source stamp (GITHUB_SHA, else git HEAD)
# ---------------------------------------------------------------------------


def test_resolve_revision_prefers_github_sha(monkeypatch):
    # CI's checkout SHA wins over the local HEAD, and only the first 7
    # characters are kept (the short-hash form stamped into data.json).
    monkeypatch.setenv("GITHUB_SHA", "fedcba9876543210fedcba9876543210fedcba98")
    assert publish.resolve_revision() == "fedcba9"


def test_resolve_revision_rejects_malformed_github_sha(monkeypatch):
    # Garbage must fail before the git fallback is consulted: in CI the
    # fallback would silently attribute the deploy to whatever the
    # runner's checkout HEAD happens to be. The raiser proves the fallback
    # never runs -- consulting it would surface "cannot resolve site
    # revision" from the OSError instead of the hash verdict.
    monkeypatch.setenv("GITHUB_SHA", "not-a-hash")
    monkeypatch.setattr(publish.subprocess, "run", _raise(OSError("git: not found")))
    with pytest.raises(RuntimeError, match="not a hex commit hash"):
        publish.resolve_revision()


def test_resolve_revision_falls_back_to_git_head(monkeypatch):
    monkeypatch.delenv("GITHUB_SHA", raising=False)

    def fake_run(cmd, cwd, check, capture_output, text):
        assert cmd == ["git", "rev-parse", "--short=7", "HEAD"]
        assert cwd == publish.REPO_ROOT
        return subprocess.CompletedProcess(cmd, 0, stdout=STUB_REV + "\n")

    monkeypatch.setattr(publish.subprocess, "run", fake_run)
    assert publish.resolve_revision() == STUB_REV


def test_resolve_revision_rejects_malformed_git_output(monkeypatch):
    # The fallback's stdout is validated like GITHUB_SHA: anything that is
    # not a hex commit hash must fail rather than stamp a dead footer link.
    monkeypatch.delenv("GITHUB_SHA", raising=False)

    def fake_run(cmd, cwd, check, capture_output, text):
        return subprocess.CompletedProcess(cmd, 0, stdout="not-a-hash\n")

    monkeypatch.setattr(publish.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="not a hex commit hash"):
        publish.resolve_revision()


def test_resolve_revision_fails_loudly_when_git_unavailable(monkeypatch):
    # An unattributable deploy is treated like any other unexpected
    # result: the run must fail before anything is published.
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        _raise(OSError("git: not found")),
    )
    with pytest.raises(RuntimeError, match="cannot resolve site revision"):
        publish.resolve_revision()


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(OSError("git: not found"), id="git-missing"),
        pytest.param(
            subprocess.CalledProcessError(
                128, ["git", "rev-parse", "--short=7", "HEAD"]
            ),
            id="git-exit-128",
        ),
    ],
)
def test_resolve_revision_fails_loudly_on_any_git_failure(monkeypatch, exc):
    # Every git failure mode (binary absent, non-zero exit) funnels into
    # the same RuntimeError so the deploy fails before anything publishes.
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    monkeypatch.setattr(publish.subprocess, "run", _raise(exc))
    with pytest.raises(RuntimeError, match="cannot resolve site revision"):
        publish.resolve_revision()


def _raise(exc):
    def _run(*args, **kwargs):
        raise exc

    return _run


# ---------------------------------------------------------------------------
# The four pages and their shared tab bar

PAGE_FILES = ("index.html", "plugin.html", "how-to-use.html", "faq.html")


def _sitenav(html):
    return re.search(r'<nav class="sitenav".*?</nav>', html, re.DOTALL).group(0)


def test_all_pages_share_one_tab_bar():
    site = Path(__file__).resolve().parent / "site"
    seen = set()
    for name in PAGE_FILES:
        block = re.sub(r"\s+", " ", _sitenav((site / name).read_text(encoding="utf-8")))
        block = re.sub(r"\s+>", ">", block)
        seen.add(
            block.replace(' class="active"', "").replace(' aria-current="page"', "")
        )
    assert len(seen) == 1


def test_each_page_marks_its_own_tab():
    site = Path(__file__).resolve().parent / "site"
    for name in PAGE_FILES:
        block = _sitenav((site / name).read_text(encoding="utf-8"))
        assert block.count('aria-current="page"') == 1
        active = re.search(
            r'<a class="active" href="([^"]+)" aria-current="page"', block
        )
        assert active and active.group(1) == name


def test_each_page_carries_the_shared_header():
    site = Path(__file__).resolve().parent / "site"
    for name in PAGE_FILES:
        html = (site / name).read_text(encoding="utf-8")
        assert "<h1>model-compare</h1>" in html
        assert "Best value-for-money LLM on OpenRouter" in html


def test_plugin_page_answers_the_plugin_questions():
    plugin = (Path(__file__).resolve().parent / "site" / "plugin.html").read_text(
        encoding="utf-8"
    )
    for needle in (
        "<h3>Installation</h3>",
        "<h3>The aliases</h3>",
        "<h3>TUI features</h3>",
        "model-compare-opencode-plugin",
        "openrouter/model-compare/balanced",
        "openrouter/model-compare/price",
        "openrouter/model-compare/quality",
        "opencode run --model",
        'alt="',
        "picks-dialog.png",
        "report-dialog.png",
        'id="lightbox"',
        "alt+m",
        "alt+u",
        "alt+e",
        "alt+shift+m",
    ):
        assert needle in plugin, needle
    assert "What it is for" not in plugin


def test_every_published_site_file_exists():
    site = Path(__file__).resolve().parent / "site"
    missing = [name for name in publish.SITE_FILES if not (site / name).is_file()]
    assert missing == []


def test_publish_copies_every_page(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _fake_run(calls))
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    out = tmp_path / "site"
    publish.build_site(out)
    for name in publish.SITE_FILES:
        assert (out / name).is_file(), name


def test_every_asset_the_pages_reference_is_published():
    # The anti-goal: a page or asset the pages request but SITE_FILES omits
    # 404s in production while every other test stays green (issue #20).
    site = Path(__file__).resolve().parent / "site"
    refs = set()
    for name in PAGE_FILES:
        html = (site / name).read_text(encoding="utf-8")
        for ref in re.findall(r'(?:href|src)="([^"]+)"', html):
            if ref.startswith(("http://", "https://", "#", "mailto:")):
                continue
            # Cache-busting query strings are not part of the file name.
            refs.add(ref.split("?", 1)[0])
    assert sorted(refs - set(publish.SITE_FILES)) == []


# ---------------------------------------------------------------------------
# All-providers pool plumbing (Task 6)
# ---------------------------------------------------------------------------


def test_run_pool_json_empty_pool_writes_empty_list(tmp_path, monkeypatch):
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            [], 2, stdout="", stderr="warning: no models satisfy the filters"
        ),
    )
    out = tmp_path / "rows.json"
    assert publish.run_pool_json(Path("m.py"), ["--json"], out) == []
    assert json.loads(out.read_text()) == []


def test_run_pool_json_endpoint_wipe_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            [], 2, stdout="", stderr="warning: no models after the endpoint stage"
        ),
    )
    with pytest.raises(RuntimeError, match="pool query failed"):
        publish.run_pool_json(Path("m.py"), ["--json"], tmp_path / "rows.json")


def test_run_pool_json_other_nonzero_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess([], 1, stdout="", stderr="boom"),
    )
    with pytest.raises(RuntimeError, match="boom"):
        publish.run_pool_json(Path("m.py"), ["--json"], tmp_path / "rows.json")


def _nonzdr_catalog(candidates, **dropped):
    reasons = {
        "no_baseline_eligible_endpoint": 0,
        "endpoint_fetch_failed": 0,
    }
    reasons.update(dropped)
    return {
        "generated_at": STAMP,
        "parameters": {"zdr_required": False},
        "sources": {"zdr": "skipped"},
        "pool": {
            "listed": candidates + sum(reasons.values()),
            "candidates": candidates,
            "dropped": reasons,
        },
        "models": [
            {
                "id": f"acme/model-{i}",
                "zdr": None,
                "safety_retention": None,
            }
            for i in range(candidates)
        ],
    }


def test_nonzdr_catalog_rejects_a_zdr_catalog(tmp_path):
    doc = _nonzdr_catalog(1)
    doc["parameters"]["zdr_required"] = True
    doc["sources"]["zdr"] = "ok"
    doc["models"][0]["zdr"] = True
    doc["models"][0]["safety_retention"] = False
    path = tmp_path / "catalog-nonzdr.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(RuntimeError, match="not a non-ZDR catalog"):
        publish.check_nonzdr_catalog(path)


def test_nonzdr_catalog_rejects_malformed_parameters(tmp_path):
    doc = _nonzdr_catalog(1)
    doc["parameters"] = []
    path = tmp_path / "catalog-nonzdr.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(RuntimeError, match="parameters is not an object"):
        publish.check_nonzdr_catalog(path)


def test_nonzdr_catalog_rejects_a_zdr_sourced_artifact(tmp_path):
    doc = _nonzdr_catalog(1)
    doc["sources"]["zdr"] = "ok"
    path = tmp_path / "catalog-nonzdr.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(RuntimeError, match="sources.zdr is not 'skipped'"):
        publish.check_nonzdr_catalog(path)


def test_nonzdr_catalog_rejects_a_wipe(tmp_path):
    path = tmp_path / "catalog-nonzdr.json"
    path.write_text(json.dumps(_nonzdr_catalog(1, no_baseline_eligible_endpoint=3)))
    with pytest.raises(RuntimeError, match="50%"):
        publish.check_nonzdr_catalog(path)


def test_nonzdr_catalog_accepts_the_live_rate(tmp_path):
    path = tmp_path / "catalog-nonzdr.json"
    path.write_text(json.dumps(_nonzdr_catalog(11, no_baseline_eligible_endpoint=4)))
    publish.check_nonzdr_catalog(path)


def test_faq_explains_the_retention_view_and_free_listings():
    site = Path(__file__).resolve().parent / "site"
    faq = (site / "faq.html").read_text(encoding="utf-8")
    for needle in (
        "All providers",
        "Can free models appear?",
        "What are the ZDR and SR badges?",
        "Why can I see cheaper prices in All providers?",
        "Safety Retention",
    ):
        assert needle in faq, needle
    how_to = (site / "how-to-use.html").read_text(encoding="utf-8")
    assert "ZDR view" in how_to


def test_preview_fallback_quality_effort_is_known():
    # The offline preview's synthetic rows must satisfy the catalog contract:
    # an OpenRouter-sourced quality is always measured at "none".
    script = (Path(__file__).resolve().parent / "preview.sh").read_text(
        encoding="utf-8"
    )
    assert '"quality_source": "openrouter"' in script
    assert '"quality_effort": "none"' in script


def test_build_site_isolates_xdg_cache_and_cleans_stale_output_files(
    tmp_path, monkeypatch
):
    seen_envs = []

    def tracking_run(cmd, cwd=None, stdout=None, check=True, **kwargs):
        if Path(cmd[1]).name == "model_compare.py":
            seen_envs.append(kwargs.get("env", {}).get("XDG_CACHE_HOME"))
        return base_run(cmd, cwd=cwd, stdout=stdout, check=check, **kwargs)

    calls = []
    base_run = _fake_run(calls)
    monkeypatch.setattr(publish.subprocess, "run", tracking_run)
    monkeypatch.setattr(publish, "fetch_prev", lambda url: None)
    out = tmp_path / "site"
    out.mkdir()
    stale = out / "stale-old-page.html"
    stale.write_text("stale")
    publish.build_site(out)
    assert not stale.exists()
    assert seen_envs and all(p is not None for p in seen_envs)
    assert (
        len(set(seen_envs)) == 1
    )  # all 9 invocations share one isolated scratch cache


def test_build_site_aborts_on_corrupt_http_200_prev_artifact(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", _fake_run(calls))
    monkeypatch.setattr(
        publish,
        "fetch_prev",
        lambda url: (
            b"<html>maintenance</html>" if url == publish.PREV_HISTORY_URL else None
        ),
    )
    out = tmp_path / "site"
    with pytest.raises(RuntimeError, match="history-prev.json is not JSON"):
        publish.build_site(out)
    assert not out.exists()


def test_fetch_prev_rejects_non_https_url_and_oversized_response(monkeypatch):
    with pytest.raises(RuntimeError, match="non-HTTPS URL"):
        publish.fetch_prev("http://model-compare.dev/history.json", attempts=1)
    monkeypatch.setattr(publish, "MAX_HTTP_RESPONSE_BYTES", 16)

    class BigResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def geturl(self):
            return "https://model-compare.dev/history.json"

        def read(self, n=-1):
            return b"x" * 32

    monkeypatch.setattr(publish, "_open_prev", lambda req, timeout: BigResp())
    with pytest.raises(RuntimeError, match="exceeded 16 bytes"):
        publish.fetch_prev("https://model-compare.dev/history.json", attempts=1)


def test_fetch_prev_retries_truncated_gzip_and_rejects_many_members(monkeypatch):
    import gzip as _gzip
    import io
    import http_safety

    truncated = _gzip.compress(b'{"snapshots": {}}')[:-4]
    attempts = []

    class TruncGzipResp:
        def __init__(self):
            self._bio = io.BytesIO(truncated)

        def __enter__(self):
            attempts.append(1)
            return self

        def __exit__(self, *a):
            return False

        def geturl(self):
            return "https://model-compare.dev/history.json"

        def read(self, n=-1):
            return self._bio.read(n)

    monkeypatch.setattr(publish, "_open_prev", lambda req, timeout: TruncGzipResp())
    monkeypatch.setattr(publish.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="end-of-stream"):
        publish.fetch_prev("https://model-compare.dev/history.json", attempts=2)
    assert len(attempts) == 2  # retried cleanly rather than raising raw EOFError

    # Many concatenated empty gzip members are capped in O(N).
    many_empty = _gzip.compress(b"") * (http_safety.MAX_GZIP_MEMBERS + 50)
    with pytest.raises(ValueError, match="exceeded .* members"):
        http_safety.decompress_gzip_bounded(many_empty)


def test_http_safety_redirect_fp_close_bounded_body_and_ports():
    import urllib.error
    import urllib.request
    import http_safety

    class FakeFP:
        def __init__(self, body=b""):
            self._buf = body
            self._pos = 0
            self.closed = False

        def read(self, n=-1):
            if self._pos >= len(self._buf):
                return b""
            end = len(self._buf) if n < 0 else self._pos + n
            chunk = self._buf[self._pos : end]
            self._pos = end
            return chunk

        def close(self):
            self.closed = True

    handler = http_safety.HTTPSRedirectHandler(allow_cross_origin=False)
    req = urllib.request.Request("https://api.example.test/a")
    fp1 = FakeFP(b"body")
    with pytest.raises(urllib.error.URLError):
        handler.http_error_302(
            req, fp1, 302, "Found", {"location": "https://evil.example.test/b"}
        )
    assert fp1.closed is True

    fp2 = FakeFP(b"z" * (http_safety.MAX_REDIRECT_BODY_BYTES + 100))
    handler.parent = type("P", (), {"open": lambda self, r, timeout=None: None})()
    with pytest.raises(ValueError, match="exceeded"):
        handler.http_error_302(
            req, fp2, 302, "Found", {"location": "https://api.example.test/b"}
        )
    assert fp2.closed is True

    for bad in (
        "https://api.example.test:0/x",
        "https://api.example.test:99999/x",
        "https://api.example.test:notaport/x",
    ):
        with pytest.raises(urllib.error.URLError, match="invalid port"):
            http_safety.require_https_url(bad)
        with pytest.raises(urllib.error.URLError, match="invalid port"):
            http_safety._origin(bad)


def test_commit_staged_artifacts_permissions_symlinks_and_preserves_subdirs(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "a.txt").write_text("new-a")
    (scratch / "b.txt").write_text("new-b")

    # Fresh directory uses umask-respecting modes (never 0o700/0o600 under standard umask).
    umask = publish._current_umask()
    fresh = tmp_path / "fresh"
    publish._commit_staged_artifacts(scratch, fresh, ("a.txt", "b.txt"))
    assert (fresh.stat().st_mode & 0o777) == (0o777 & ~umask)
    assert ((fresh / "a.txt").stat().st_mode & 0o777) == (0o666 & ~umask)

    # Broken and live symlinks are refused fail-closed.
    broken_link = tmp_path / "broken-site"
    broken_link.symlink_to(tmp_path / "nonexistent")
    with pytest.raises(RuntimeError, match="symlink"):
        publish._commit_staged_artifacts(scratch, broken_link, ("a.txt",))

    live_link = tmp_path / "live-site"
    live_link.symlink_to(fresh)
    with pytest.raises(RuntimeError, match="symlink"):
        publish._commit_staged_artifacts(scratch, live_link, ("a.txt",))

    # Existing directory removes stale regular files, preserves arbitrary subdirs,
    # and applies umask-respecting file permissions.
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "stale.txt").write_text("old")
    keep_dir = existing / "keep-subdir"
    keep_dir.mkdir()
    (keep_dir / "nested.txt").write_text("untouched")
    publish._commit_staged_artifacts(scratch, existing, ("a.txt", "b.txt"))
    assert not (existing / "stale.txt").exists()
    assert (keep_dir / "nested.txt").read_text() == "untouched"
    assert ((existing / "a.txt").stat().st_mode & 0o777) == (0o666 & ~umask)
