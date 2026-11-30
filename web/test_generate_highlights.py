"""Tests for generate_highlights.py -- diff builder and fallback templates."""

import datetime
import json

import pytest

import generate_highlights as gh


def make_diff_history(**snap_overrides):
    base = {
        "generated_at": "2026-08-26T09:15:00+00:00",
        "pool_ids": ["acme/gone", "acme/model-a", "acme/model-b", "acme/old"],
        "tabs": {
            "balanced": [
                {"id": "acme/model-a", "rank": 1, "quality": 55.0, "blended": 1.25},
                {"id": "acme/model-b", "rank": 2, "quality": 68.4, "blended": 2.5},
            ],
            "price": [],
            "quality": [],
        },
        "aa": {"acme/model-a": 55.0, "acme/model-b": 60.0},
        "prices": {
            "acme/model-a": [1.0, 2.0, 1.25, None],
            "acme/model-b": [2.0, 4.0, 2.5, None],
        },
    }
    base.update(snap_overrides)
    return {"snapshots": {"2026-08-26": base}}


def make_diff_catalog():
    return {
        "generated_at": "2026-09-02T09:15:00+00:00",
        "models": [
            {
                "id": "acme/model-b",
                "quality": 68.4,
                "scores": {
                    "overall": {"balanced": 68.4, "price": 68.4, "quality": 68.4}
                },
                "aa": {
                    "intelligence_index": 68.4,
                    "coding_index": 74.8,
                    "agentic_index": 59.1,
                },
                "pricing": {
                    "input_per_1m": 1.6,
                    "output_per_1m": 3.2,
                    "blended_per_1m": 2.6,
                },
                "discount": None,
            },
            {
                "id": "acme/model-a",
                "quality": 55.0,
                "scores": {
                    "overall": {"balanced": 55.0, "price": 55.0, "quality": 55.0}
                },
                "aa": {
                    "intelligence_index": 55.0,
                    "coding_index": None,
                    "agentic_index": None,
                },
                "pricing": {
                    "input_per_1m": 0.8,
                    "output_per_1m": 1.6,
                    "blended_per_1m": 1.0,
                },
                "discount": 0.5,
            },
            {
                "id": "acme/fresh",
                "quality": 40.0,
                "scores": {
                    "overall": {"balanced": 40.0, "price": 40.0, "quality": 40.0}
                },
                "aa": {
                    "intelligence_index": 40.0,
                    "coding_index": None,
                    "agentic_index": None,
                },
                "pricing": {
                    "input_per_1m": 0.5,
                    "output_per_1m": 1.0,
                    "blended_per_1m": 0.62,
                },
                "discount": None,
            },
        ],
        "filtered": [{"id": "acme/gone", "name": "Gone", "reasons": ["context"]}],
    }


def test_seven_days_before():
    assert gh.seven_days_before("2026-09-02") == "2026-08-26"


def test_build_diff_against_exact_baseline():
    diff = gh.build_diff(make_diff_catalog(), make_diff_history())
    assert diff["baseline_present"] is True
    assert diff["new_pool_ids_count"] == 1
    assert diff["new_pool_id_sample"] == ["acme/fresh"]
    btab = diff["tabs"]["balanced"]
    by_id = {e["id"]: e for e in btab["entries"]}
    assert by_id["acme/model-b"]["rank"] == 1
    assert by_id["acme/model-b"]["prev_rank"] == 2
    assert by_id["acme/model-b"]["delta"] == 1
    assert by_id["acme/model-a"]["rank"] == 2
    assert by_id["acme/model-a"]["prev_rank"] == 1
    assert by_id["acme/model-a"]["delta"] == -1
    assert "acme/fresh" in btab["new_ids"]
    assert diff["aa_movers"]["up"][0]["id"] == "acme/model-b"
    assert diff["aa_movers"]["up"][0]["delta"] == pytest.approx(8.4)
    assert diff["price_moves"]["down"][0]["id"] == "acme/model-a"
    assert diff["discounts"]["appeared"] == ["acme/model-a"]


def test_build_diff_missing_baseline():
    diff = gh.build_diff(make_diff_catalog(), {"snapshots": {}})
    assert diff["baseline_present"] is False
    assert diff["tabs"]["balanced"]["entries"] == []


@pytest.mark.parametrize(
    "mutate",
    [
        # pool_ids may hold unhashables or non-strings in a tampered file
        lambda snap: snap.update(pool_ids=[["unhashable"], "acme/model-a"]),
        lambda snap: snap.update(pool_ids="garbage"),
        # tabs rows may lack ids, be non-dicts, or hold non-int ranks
        lambda snap: snap["tabs"]["balanced"].__setitem__(0, {"rank": 1}),
        lambda snap: snap["tabs"]["balanced"].__setitem__(0, "not-a-dict"),
        lambda snap: snap["tabs"]["balanced"][0].update(rank="1"),
        lambda snap: snap.update(tabs="garbage"),
        # aa values may be strings; aa itself may not be a dict
        lambda snap: snap["aa"].__setitem__("acme/model-a", "55"),
        lambda snap: snap.update(aa="garbage"),
        # prices rows may be short, non-lists, or hold non-numeric elements
        lambda snap: snap["prices"].__setitem__("acme/model-a", [1.0, 2.0]),
        lambda snap: snap["prices"].__setitem__("acme/model-a", "nope"),
        lambda snap: snap["prices"].__setitem__("acme/model-a", [1.0, 2.0, "x", None]),
        lambda snap: snap.update(prices="garbage"),
    ],
)
def test_build_diff_tolerates_malformed_baseline(mutate):
    history = make_diff_history()
    mutate(history["snapshots"]["2026-08-26"])
    diff = gh.build_diff(make_diff_catalog(), history)  # must not raise
    assert diff["baseline_present"] is True
    assert len(diff["tabs"]["balanced"]["entries"]) == 3


def test_build_diff_baseline_without_tabs_degrades_gracefully():
    history = make_diff_history()
    del history["snapshots"]["2026-08-26"]["tabs"]
    diff = gh.build_diff(make_diff_catalog(), history)  # must not raise
    assert diff["baseline_present"] is True
    assert diff["tabs"]["balanced"]["entries"][0]["prev_rank"] is None


def test_fallback_texts_grounding():
    diff = gh.build_diff(make_diff_catalog(), make_diff_history())
    texts = gh.fallback_texts(diff)
    assert set(texts) == {"week", "intelligence", "prices"}
    for text in texts.values():
        assert "`acme/" in text or len(diff["tabs"]["balanced"]["entries"]) == 0
        assert text.strip()  # non-empty


def test_fallback_texts_first_week():
    diff = gh.build_diff(make_diff_catalog(), {"snapshots": {}})
    texts = gh.fallback_texts(diff)
    assert "building up" in texts["week"]


def make_aa_catalog(entries):
    """Minimal catalog whose models the AA mover diff reads.

    entries maps id -> (aa intelligence index, blended price).
    """
    return {
        "generated_at": "2026-09-02T09:15:00+00:00",
        "models": [
            {
                "id": model_id,
                "scores": {
                    "overall": {"balanced": 50.0, "price": 50.0, "quality": 50.0}
                },
                "aa": {"intelligence_index": aa},
                "pricing": {
                    "input_per_1m": 1.0,
                    "output_per_1m": 2.0,
                    "blended_per_1m": blended,
                },
                "discount": None,
            }
            for model_id, (aa, blended) in entries.items()
        ],
        "filtered": [],
    }


def make_aa_history(entries):
    """Baseline whose aa and prices cover entries id -> (aa, blended)."""
    return {
        "snapshots": {
            "2026-08-26": {
                "generated_at": "2026-08-26T09:15:00+00:00",
                "pool_ids": sorted(entries),
                "tabs": {"balanced": [], "price": [], "quality": []},
                "aa": {model_id: aa for model_id, (aa, _) in entries.items()},
                "prices": {
                    model_id: [1.0, 2.0, blended, None]
                    for model_id, (_, blended) in entries.items()
                },
            }
        }
    }


def test_unchanged_aa_index_is_not_reported_as_a_mover():
    catalog = make_aa_catalog(
        {
            "anthropic/claude-opus-5": (70.0, 1.5),
            "anthropic/claude-sonnet-5": (65.0, 1.5),
        }
    )
    history = make_aa_history(
        {
            "anthropic/claude-opus-5": (70.0, 1.5),
            "anthropic/claude-sonnet-5": (65.0, 1.5),
        }
    )
    diff = gh.build_diff(catalog, history)
    assert diff["aa_movers"] == {"up": [], "down": []}
    intelligence = gh.fallback_texts(diff)["intelligence"]
    assert intelligence == "No AA intelligence changes this week."
    assert "0.0" not in intelligence


def test_aa_movers_do_not_repeat_across_up_and_down():
    catalog = make_aa_catalog(
        {
            "acme/gainer": (79.0, 1.5),
            "acme/loser": (61.0, 1.5),
        }
    )
    history = make_aa_history(
        {
            "acme/gainer": (70.0, 1.5),
            "acme/loser": (65.0, 1.5),
        }
    )
    diff = gh.build_diff(catalog, history)
    assert [m["id"] for m in diff["aa_movers"]["up"]] == ["acme/gainer"]
    assert [m["id"] for m in diff["aa_movers"]["down"]] == ["acme/loser"]
    intelligence = gh.fallback_texts(diff)["intelligence"]
    assert intelligence.count("`acme/gainer`") == 1
    assert intelligence.count("`acme/loser`") == 1


def test_unchanged_blended_price_is_not_a_price_move():
    catalog = make_aa_catalog({"acme/steady": (70.0, 1.5)})
    history = make_aa_history({"acme/steady": (70.0, 1.5)})
    diff = gh.build_diff(catalog, history)
    assert diff["price_moves"] == {"down": [], "up": []}
    assert gh.fallback_texts(diff)["prices"] == "No notable price moves this week."


def test_fallback_prices_report_rises_and_ended_discounts():
    catalog = make_aa_catalog(
        {
            "acme/cheaper": (70.0, 1.0),
            "acme/pricier": (70.0, 3.0),
            "acme/promo-new": (70.0, 1.5),
            "acme/promo-gone": (70.0, 1.5),
        }
    )
    history = make_aa_history(
        {
            "acme/cheaper": (70.0, 2.0),
            "acme/pricier": (70.0, 2.0),
            "acme/promo-new": (70.0, 1.5),
            "acme/promo-gone": (70.0, 1.5),
        }
    )
    by_id = {m["id"]: m for m in catalog["models"]}
    by_id["acme/promo-new"]["discount"] = 0.2
    history["snapshots"]["2026-08-26"]["prices"]["acme/promo-gone"][3] = 0.3
    diff = gh.build_diff(catalog, history)
    texts = gh.fallback_texts(diff)
    prices = texts["prices"]
    assert "`acme/cheaper` 2.0 -> 1.0" in prices
    assert "`acme/pricier` rose 2.0 -> 3.0" in prices
    assert "discount appeared for `acme/promo-new`" in prices
    assert "discount ended for `acme/promo-gone`" in prices
    assert prices.startswith("Blended price moves: ") and prices.endswith(".")
    assert prices.count("`acme/pricier`") == 1
    # Other sections keep their shape.
    assert texts["intelligence"] == "No AA intelligence changes this week."
    assert texts["week"].startswith("This week: ")


def test_fallback_prices_rise_only_week_is_not_reported_as_quiet():
    catalog = make_aa_catalog({"acme/pricier": (70.0, 3.0)})
    history = make_aa_history({"acme/pricier": (70.0, 2.0)})
    diff = gh.build_diff(catalog, history)
    prices = gh.fallback_texts(diff)["prices"]
    assert prices != "No notable price moves this week."
    assert prices == "Blended price moves: `acme/pricier` rose 2.0 -> 3.0."


def test_fallback_prices_ended_discount_only_week_is_not_reported_as_quiet():
    catalog = make_aa_catalog({"acme/promo-gone": (70.0, 1.5)})
    history = make_aa_history({"acme/promo-gone": (70.0, 1.5)})
    history["snapshots"]["2026-08-26"]["prices"]["acme/promo-gone"][3] = 0.3
    diff = gh.build_diff(catalog, history)
    prices = gh.fallback_texts(diff)["prices"]
    assert prices == "Blended price moves: discount ended for `acme/promo-gone`."


# ---------------------------------------------------------------------------
# LLM client + reuse rule
# ---------------------------------------------------------------------------


def make_prev_highlights(source, generated_at):
    return {
        "schema_version": 1,
        "generated_at": generated_at,
        "source": source,
        "sections": {"week": "w", "intelligence": "i", "prices": "p"},
    }


def test_reuses_recent_llm_output(monkeypatch, tmp_path):
    prev = make_prev_highlights(
        "openrouter",
        datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    )
    prev_file = tmp_path / "prev.json"
    prev_file.write_text(json.dumps(prev))
    monkeypatch.setattr(
        gh, "generate_with_llm", lambda *a, **k: pytest.fail("must not call LLM")
    )
    out = tmp_path / "out.json"
    assert (
        gh.main(
            [
                "--catalog",
                str(_write_catalog(tmp_path)),
                "--history",
                str(_write_empty_history(tmp_path)),
                "--prev-highlights",
                str(prev_file),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    written = json.loads(out.read_text())
    assert written["sections"] == prev["sections"]
    assert written["source"] == "openrouter"
    assert written["generated_at"] == prev["generated_at"]


def test_reuses_recent_llm_output_with_z_timestamp(monkeypatch, tmp_path):
    # The published artifact may stamp generated_at with a trailing Z;
    # fromisoformat before Python 3.11 rejects it.
    prev = make_prev_highlights(
        "openrouter",
        datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    prev_file = tmp_path / "prev.json"
    prev_file.write_text(json.dumps(prev))
    monkeypatch.setattr(
        gh, "generate_with_llm", lambda *a, **k: pytest.fail("must not call LLM")
    )
    out = tmp_path / "out.json"
    assert (
        gh.main(
            [
                "--catalog",
                str(_write_catalog(tmp_path)),
                "--history",
                str(_write_empty_history(tmp_path)),
                "--prev-highlights",
                str(prev_file),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["sections"] == prev["sections"]


def test_regenerates_fallback_output_regardless_of_age(monkeypatch, tmp_path):
    prev = make_prev_highlights("fallback", "2026-08-01T00:00:00+00:00")
    prev_file = tmp_path / "prev.json"
    prev_file.write_text(json.dumps(prev))
    monkeypatch.setattr(
        gh,
        "generate_with_llm",
        lambda diff, key: {"week": "w2", "intelligence": "i2", "prices": "p2"},
    )
    out = tmp_path / "out.json"
    assert (
        gh.main(
            [
                "--catalog",
                str(_write_catalog(tmp_path)),
                "--history",
                str(_write_empty_history(tmp_path)),
                "--prev-highlights",
                str(prev_file),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    written = json.loads(out.read_text())
    assert written["source"] == "openrouter"
    assert written["sections"]["week"] == "w2"


def test_llm_failure_falls_back_to_templates(monkeypatch, tmp_path):
    prev = make_prev_highlights("fallback", "2026-08-01T00:00:00+00:00")
    prev_file = tmp_path / "prev.json"
    prev_file.write_text(json.dumps(prev))
    monkeypatch.setattr(gh, "generate_with_llm", lambda diff, key: None)
    out = tmp_path / "out.json"
    assert (
        gh.main(
            [
                "--catalog",
                str(_write_catalog(tmp_path)),
                "--history",
                str(_write_empty_history(tmp_path)),
                "--prev-highlights",
                str(prev_file),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    written = json.loads(out.read_text())
    assert written["source"] == "fallback"
    assert set(written["sections"]) == {"week", "intelligence", "prices"}


def test_generate_with_llm_model_fallback_chain(monkeypatch):
    # Discovery is stubbed to a deterministic chain; all but the last model
    # fail so the chain is walked end to end: the first model that answers
    # wins, so a mid-chain success would stop the loop before the final
    # entry and captured would be shorter than the stubbed chain (which the
    # assertion below requires to be fully walked).
    chain = ["free/a:free", "free/b:free", "free/c:free"]
    monkeypatch.setattr(gh, "resolve_llm_models", lambda: chain)
    responses = {m: RuntimeError("boom") for m in chain[:-1]}
    captured = []
    captured_bodies = []

    def fake_post(model, body, api_key):
        captured.append(model)
        captured_bodies.append(body.get("model"))
        if model in responses and isinstance(responses[model], Exception):
            raise responses[model]
        # _post_chat returns the parsed response body (json.load), so the
        # fake must return an OpenRouter-shaped dict, not a bare string.
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"week": "w", "intelligence": "i", "prices": "p"}'
                    }
                }
            ]
        }

    monkeypatch.setattr(gh, "_post_chat", fake_post)
    texts = gh.generate_with_llm({"baseline_present": False}, "key")
    assert texts == {"week": "w", "intelligence": "i", "prices": "p"}
    assert captured == chain
    # every request body must name the model it was sent to, or OpenRouter
    # rejects the call with a 400 before the chain can succeed
    assert captured_bodies == chain


def test_resolve_llm_models_ranks_by_published_intelligence(monkeypatch):
    frontend = {
        "data": {
            "models": [
                {
                    "slug": "acme/smart-20260801",
                    "endpoint": {"variant": "free"},
                },
                {"slug": "acme/dumb", "endpoint": {"variant": "free"}},
                {
                    "slug": "acme/paid",
                    "endpoint": {"variant": "standard"},
                },
                {"slug": "~acme/private", "endpoint": {"variant": "free"}},
            ],
            "benchmarks": {
                "acme/smart-20260801": {"aa": {"intelligence_index": 35.7}},
                "acme/dumb": {"aa": {"intelligence_index": 20.0}},
            },
        }
    }
    monkeypatch.setattr(
        gh, "_fetch_json", lambda url: frontend if "frontend" in url else {}
    )
    assert gh.resolve_llm_models() == ["acme/smart:free", "acme/dumb:free"]


def test_resolve_llm_models_falls_back_to_catalog(monkeypatch):
    def boom(url):
        raise RuntimeError("frontend down")

    monkeypatch.setattr(gh, "_fetch_json", boom)
    monkeypatch.setattr(
        gh,
        "CATALOG_MODELS_URL",
        "https://openrouter.ai/api/v1/models",
    )
    catalog = {
        "data": [
            {"id": "acme/b:free", "context_length": 4096},
            {"id": "acme/a:free", "context_length": 1_000_000},
            {"id": "acme/paid"},
        ]
    }

    def dispatch(url):
        if url == gh.CATALOG_MODELS_URL:
            return catalog
        raise RuntimeError("down")

    monkeypatch.setattr(gh, "_fetch_json", dispatch)
    assert gh.resolve_llm_models() == ["acme/a:free", "acme/b:free"]


def test_resolve_llm_models_empty_when_everything_fails(monkeypatch):
    def boom(url):
        raise RuntimeError("down")

    monkeypatch.setattr(gh, "_fetch_json", boom)
    assert gh.resolve_llm_models() == []


def test_generate_with_llm_rejects_unparseable(monkeypatch):
    monkeypatch.setattr(gh, "resolve_llm_models", lambda: ["free/a:free"])
    monkeypatch.setattr(
        gh,
        "_post_chat",
        lambda model, body, key: {
            "choices": [{"message": {"content": "not json at all"}}]
        },
    )
    assert gh.generate_with_llm({"baseline_present": False}, "key") is None


def test_generate_with_llm_accepts_fenced_json(monkeypatch):
    monkeypatch.setattr(gh, "resolve_llm_models", lambda: ["free/a:free"])
    monkeypatch.setattr(
        gh,
        "_post_chat",
        lambda model, body, key: {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"week": "w", "intelligence": "i",'
                        ' "prices": "p"}\n```'
                    }
                }
            ]
        },
    )
    assert gh.generate_with_llm({"baseline_present": False}, "key") == {
        "week": "w",
        "intelligence": "i",
        "prices": "p",
    }


def test_generate_with_llm_caps_chain(monkeypatch):
    models = [f"free/m{i}:free" for i in range(8)]
    monkeypatch.setattr(gh, "resolve_llm_models", lambda: models)
    captured = []

    def fake_post(model, body, api_key):
        captured.append(model)
        raise RuntimeError("boom")

    monkeypatch.setattr(gh, "_post_chat", fake_post)
    assert gh.generate_with_llm({"baseline_present": False}, "key") is None
    assert captured == models[: gh.MAX_LLM_MODELS]


def test_generate_with_llm_no_key_skips_discovery(monkeypatch):
    monkeypatch.setattr(
        gh,
        "resolve_llm_models",
        lambda: pytest.fail("discovery must not run without a key"),
    )
    assert gh.generate_with_llm({"baseline_present": False}, None) is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda prev: prev.update(schema_version=2),
        lambda prev: prev.update(sections={"week": "w"}),
        lambda prev: prev.update(
            sections={"week": "", "intelligence": "i", "prices": "p"}
        ),
        lambda prev: prev.update(sections="garbage"),
    ],
)
def test_reuse_ignores_invalid_recent_llm_output(monkeypatch, tmp_path, mutate):
    prev = make_prev_highlights(
        "openrouter",
        datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    )
    mutate(prev)
    prev_file = tmp_path / "prev.json"
    prev_file.write_text(json.dumps(prev))
    monkeypatch.setattr(
        gh,
        "generate_with_llm",
        lambda diff, key: {"week": "w2", "intelligence": "i2", "prices": "p2"},
    )
    out = tmp_path / "out.json"
    assert (
        gh.main(
            [
                "--catalog",
                str(_write_catalog(tmp_path)),
                "--history",
                str(_write_empty_history(tmp_path)),
                "--prev-highlights",
                str(prev_file),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    written = json.loads(out.read_text())
    assert written["source"] == "openrouter"
    assert written["sections"]["week"] == "w2"  # regenerated, not reused


def test_main_rejects_non_numeric_catalog_pricing(tmp_path, capsys):
    catalog = make_diff_catalog()
    catalog["models"][0]["pricing"]["blended_per_1m"] = "2.6"
    f = tmp_path / "catalog.json"
    f.write_text(json.dumps(catalog))
    out = tmp_path / "out.json"
    code = gh.main(
        [
            "--catalog",
            str(f),
            "--history",
            str(_write_empty_history(tmp_path)),
            "--prev-highlights",
            str(tmp_path / "absent.json"),
            "--output",
            str(out),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "error:" in err and "pricing" in err
    assert not out.exists()


def test_main_rejects_non_numeric_catalog_scores(tmp_path, capsys):
    catalog = make_diff_catalog()
    catalog["models"][0]["scores"]["overall"]["balanced"] = "68.4"
    f = tmp_path / "catalog.json"
    f.write_text(json.dumps(catalog))
    out = tmp_path / "out.json"
    assert (
        gh.main(
            [
                "--catalog",
                str(f),
                "--history",
                str(_write_empty_history(tmp_path)),
                "--prev-highlights",
                str(tmp_path / "absent.json"),
                "--output",
                str(out),
            ]
        )
        == 1
    )
    assert "error:" in capsys.readouterr().err


def test_main_rejects_non_iso_catalog_generated_at(tmp_path, capsys):
    catalog = make_diff_catalog()
    catalog["generated_at"] = "not-a-date"
    f = tmp_path / "catalog.json"
    f.write_text(json.dumps(catalog))
    out = tmp_path / "out.json"
    code = gh.main(
        [
            "--catalog",
            str(f),
            "--history",
            str(_write_empty_history(tmp_path)),
            "--prev-highlights",
            str(tmp_path / "absent.json"),
            "--output",
            str(out),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "error: invalid catalog:" in err and "generated_at" in err
    assert not out.exists()


def _write_catalog(tmp_path):
    f = tmp_path / "catalog.json"
    f.write_text(json.dumps(make_diff_catalog()))
    return f


def _tied_ranked_catalog():
    """model-a and model-b tie on the rounded scores.overall, and the
    catalog's rankings (the unrounded CLI order) put model-b first -- the
    opposite of the naive (-overall, id) re-sort."""
    catalog = make_diff_catalog()
    for entry in catalog["models"]:
        if entry["id"] in ("acme/model-a", "acme/model-b"):
            entry["scores"]["overall"] = {"balanced": 0.6, "price": 0.6, "quality": 0.6}
    catalog["rankings"] = {
        key: ["acme/model-b", "acme/model-a", "acme/fresh"]
        for key in gh.DIFF_PRIORITY_KEYS
    }
    return catalog


def test_build_diff_projects_catalog_rankings_not_a_rounded_sort():
    catalog = _tied_ranked_catalog()
    gh._validate_catalog_for_diff(catalog)  # well-formed rankings pass
    # last week's tabs were projected from the same rankings: no movement
    tab = [
        {"id": "acme/model-b", "rank": 1, "quality": 68.4, "blended": 2.5},
        {"id": "acme/model-a", "rank": 2, "quality": 55.0, "blended": 1.25},
    ]
    history = make_diff_history(tabs={"balanced": tab, "price": tab, "quality": tab})
    diff = gh.build_diff(catalog, history)
    for key in gh.DIFF_PRIORITY_KEYS:
        entries = diff["tabs"][key]["entries"]
        assert [e["id"] for e in entries] == catalog["rankings"][key], key
        assert [e["delta"] for e in entries] == [0, 0, None], key
        assert diff["tabs"][key]["new_ids"] == ["acme/fresh"]


def test_build_diff_slices_rankings_to_ten():
    catalog = make_diff_catalog()
    template = catalog["models"][0]
    catalog["models"] = [
        {**template, "id": f"acme/m{i:02d}", "aa": dict(template["aa"])}
        for i in range(12)
    ]
    ids = [e["id"] for e in catalog["models"]]
    catalog["rankings"] = {key: list(reversed(ids)) for key in gh.DIFF_PRIORITY_KEYS}
    diff = gh.build_diff(catalog, make_diff_history())
    for key in gh.DIFF_PRIORITY_KEYS:
        entries = diff["tabs"][key]["entries"]
        assert [e["id"] for e in entries] == list(reversed(ids))[:10]
        assert [e["rank"] for e in entries] == list(range(1, 11))


@pytest.mark.parametrize(
    "rankings",
    [
        pytest.param(["acme/model-a"], id="not-dict"),
        pytest.param(
            {"balanced": "acme/model-a", "price": [], "quality": []}, id="not-list"
        ),
        pytest.param({"balanced": [7], "price": [], "quality": []}, id="non-string"),
        pytest.param(
            {"balanced": ["acme/unknown"], "price": [], "quality": []}, id="unknown"
        ),
        pytest.param({"balanced": ["acme/model-a"], "price": []}, id="missing-key"),
        pytest.param(
            {"balanced": ["acme/model-a"] * 2, "price": [], "quality": []},
            id="duplicate",
        ),
    ],
)
def test_validate_catalog_for_diff_rejects_malformed_rankings(rankings):
    catalog = make_diff_catalog()
    catalog["rankings"] = rankings
    with pytest.raises(ValueError, match="rankings"):
        gh._validate_catalog_for_diff(catalog)


def test_validate_catalog_for_diff_tolerates_absent_rankings():
    catalog = make_diff_catalog()
    assert "rankings" not in catalog  # historical catalogs predate the field
    gh._validate_catalog_for_diff(catalog)  # must not raise


def test_main_rejects_malformed_catalog_rankings(tmp_path, capsys):
    catalog = make_diff_catalog()
    catalog["rankings"] = {key: ["acme/unknown"] for key in gh.DIFF_PRIORITY_KEYS}
    f = tmp_path / "catalog.json"
    f.write_text(json.dumps(catalog))
    out = tmp_path / "out.json"
    code = gh.main(
        [
            "--catalog",
            str(f),
            "--history",
            str(_write_empty_history(tmp_path)),
            "--prev-highlights",
            str(tmp_path / "absent.json"),
            "--output",
            str(out),
        ]
    )
    assert code == 1
    assert "error: invalid catalog:" in capsys.readouterr().err
    assert not out.exists()


def _write_empty_history(tmp_path):
    f = tmp_path / "history.json"
    f.write_text(json.dumps({"snapshots": {}}))
    return f


# ---------------------------------------------------------------------------
# History-version gate (catalog v2 transition)
# ---------------------------------------------------------------------------


def test_v1_history_treated_as_absent():
    history = make_diff_history()
    history["schema_version"] = 1
    assert gh.usable_history(history) == {}
    diff = gh.build_diff(make_diff_catalog(), gh.usable_history(history))
    assert diff["baseline_present"] is False


def test_v5_history_treated_as_absent():
    # HISTORY_SCHEMA_VERSION is 7: a v5 document predates the Flex
    # service-tier price correction and must not seed the weekly diff.
    history = make_diff_history()
    history["schema_version"] = 5
    assert gh.usable_history(history) == {}
    diff = gh.build_diff(make_diff_catalog(), gh.usable_history(history))
    assert diff["baseline_present"] is False


def test_v2_and_versionless_histories_are_usable():
    history = make_diff_history()
    history["schema_version"] = gh.HISTORY_SCHEMA_VERSION
    assert gh.usable_history(history) is history
    versionless = make_diff_history()
    assert gh.usable_history(versionless) is versionless
    assert gh.usable_history("garbage") == {}


def test_future_dated_prev_highlights_is_not_reused(monkeypatch, tmp_path):
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(make_diff_catalog()))
    future_prev = tmp_path / "prev.json"
    future_ts = (
        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=30)
    ).isoformat()
    future_prev.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": future_ts,
                "source": "openrouter",
                "sections": {
                    "week": "stale",
                    "intelligence": "stale",
                    "prices": "stale",
                },
            }
        )
    )
    out = tmp_path / "out.json"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert (
        gh.main(
            [
                "--catalog",
                str(catalog_path),
                "--history",
                str(_write_empty_history(tmp_path)),
                "--prev-highlights",
                str(future_prev),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    written = json.loads(out.read_text())
    assert written["source"] == "fallback"
    assert written["sections"]["week"] != "stale"


def test_post_chat_and_fetch_json_refuse_cross_origin_and_http_redirects(monkeypatch):
    import urllib.error
    import urllib.request
    import http_safety

    seen = []

    import io

    class FakeResp:
        headers = {}

        def __init__(self, url, body):
            self._url = url
            self._bio = io.BytesIO(body)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def geturl(self):
            return self._url

        def read(self, n=-1):
            return self._bio.read(n)

    def fake_build_opener(*handlers):
        seen.append(handlers)

        class Opener:
            def open(self, req, timeout=None):
                seen.append(("req", req, timeout))
                return FakeResp(req.full_url, b'{"ok": true}')

        return Opener()

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)

    # Exercise actual _post_chat production path
    res = gh._post_chat("m", {"messages": []}, "secret-key")
    assert res == {"ok": True}
    post_handler = next(
        h for h in seen[0] if isinstance(h, http_safety.HTTPSRedirectHandler)
    )
    assert post_handler.allow_cross_origin is False
    post_req = seen[1][1]
    assert post_req.get_header("Authorization") == "Bearer secret-key"
    assert post_req.get_method() == "POST"
    # Same-origin POST redirect, cross-origin redirect, and HTTP downgrade are all refused.
    for dest in (
        "https://openrouter.ai/api/v1/other",
        "https://evil.test/steal",
        "http://openrouter.ai/api",
    ):
        with pytest.raises(urllib.error.URLError):
            post_handler.redirect_request(post_req, None, 302, "Found", {}, dest)

    # Exercise actual _fetch_json production path
    seen.clear()
    res2 = gh._fetch_json(gh.CATALOG_MODELS_URL)
    assert res2 == {"ok": True}
    get_handler = next(
        h for h in seen[0] if isinstance(h, http_safety.HTTPSRedirectHandler)
    )
    assert get_handler.allow_cross_origin is True
    assert gh._num(10**400) is None
