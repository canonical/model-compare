"""Tests for web/build_litellm_artifacts.py (LiteLLM artifacts)."""

import hashlib
import json
from pathlib import Path

import pytest

import build_litellm_artifacts as bla
from test_build_site_data import make_catalog, make_catalog_entry, make_dropped


def _entry(
    model_id,
    *,
    quality_effort="none",
    default_effort=None,
    supported=None,
    mandatory=False,
    default_enabled=None,
    max_output=64000,
    modalities=("text", "image"),
    base=(0.022, 0.4, 0.005, 0.625),
    tiers=None,
    schedule=None,
    precision="fp8",
    order=("morph/fp8", "deepinfra/fp8"),
    ignore=("relace/fp4",),
    quantizations=("fp8",),
):
    entry = make_catalog_entry(id=model_id, quality_effort=quality_effort)
    # An effort other than "none" is an AA depth record, not the OR trio.
    if quality_effort != "none":
        entry["quality_match"] = "aa"
    entry["zdr_status"] = "strict"
    entry["max_output_tokens"] = max_output
    entry["input_modalities"] = list(modalities)
    entry["context"] = 1_048_576
    entry["tool_calling"] = True
    entry["baseline_precision"] = precision
    entry["default_precision"] = precision
    base_in, base_out, cache_read, cache_write = base
    entry["pricing"] = {
        "input_per_1m": base_in,
        "output_per_1m": base_out,
        "blended_per_1m": 0.1165,
        "input_cache_read_per_1m": cache_read,
        "input_cache_write_per_1m": cache_write,
        "base": {
            "input_per_1m": base_in,
            "output_per_1m": base_out,
            "blended_per_1m": 0.1165,
            "input_cache_read_per_1m": cache_read,
            "input_cache_write_per_1m": cache_write,
        },
        "tiers": tiers or [],
        "schedule": schedule,
    }
    entry["reasoning"] = {
        "default_effort": default_effort,
        "supported_efforts": list(supported or []),
        "default_enabled": default_enabled,
        "mandatory": mandatory,
        "supports_max_tokens": None,
        "depths": [],
    }
    provider = {
        "order": list(order),
        "ignore": list(ignore),
        "allow_fallbacks": True,
    }
    if quantizations is not None:
        provider["quantizations"] = list(quantizations)
    entry["steering"] = {"model": model_id, "provider": provider}
    entry["endpoints"] = [
        {
            "provider_name": "Morph",
            "tag": order[0],
            "quantization": precision,
            "pricing": {
                "prompt": 0.00000001,
                "completion": 0.0000005,
                "input_cache_read": None,
                "input_cache_write": None,
                "input_cache_write_1h": None,
                "overrides": None,
            },
            "context_length": 1_048_576,
            "max_completion_tokens": max_output,
            "status": 0,
            "service_tier": None,
        }
    ]
    return entry


def _catalog(entries):
    doc = make_catalog()
    doc["pool"] = {
        "listed": len(entries),
        "candidates": len(entries),
        "dropped": make_dropped(),
    }
    doc["models"] = entries
    doc["rankings"] = {
        p: [e["id"] for e in entries] for p in ("balanced", "price", "quality")
    }
    doc["filtered"] = []
    doc["schedules"] = []
    matched_aa = sum(1 for entry in entries if entry["quality_match"] == "aa")
    matched_openrouter = sum(
        1 for entry in entries if entry["quality_match"] == "openrouter"
    )
    doc["sources"]["aa"].update(
        matched_aa=matched_aa,
        matched_catalog=0,
        matched_openrouter=matched_openrouter,
        depth_rows=0,
        matched_depth=0,
        matched_default=len(entries),
    )
    return doc


def _basic_catalog():
    tier = {
        "min_prompt_tokens": 100_000,
        "input_per_1m": 0.5,
        "output_per_1m": 2.5,
        "blended_per_1m": 1.0,
        "input_cache_read_per_1m": 0.05,
        "input_cache_write_per_1m": 0.625,
    }
    schedule = [
        {
            "utc_days": None,
            "utc_start": 1600,
            "utc_end": 0,
            "coverage": 0.3333,
            "input_per_1m": 0.0825,
            "output_per_1m": 0.33,
            "blended_per_1m": 0.144375,
            "input_cache_read_per_1m": 0.05,
            "input_cache_write_per_1m": 0.625,
        },
        {
            "utc_days": None,
            "utc_start": 0,
            "utc_end": 1600,
            "coverage": 0.6667,
            "input_per_1m": 0.132,
            "output_per_1m": 0.528,
            "blended_per_1m": 0.231,
            "input_cache_read_per_1m": 0.1,
            "input_cache_write_per_1m": 1.0,
        },
    ]
    return _catalog(
        [
            _entry(
                "z-ai/glm-5.3",
                quality_effort="max",
                default_effort="high",
                supported=("max", "high", "low", "none"),
                default_enabled=True,
                tiers=[tier],
            ),
            _entry(
                "tencent/hy3",
                max_output=None,
                modalities=("text",),
                base=(0.132, 0.528, 0.1, 1.0),
                schedule=schedule,
                supported=("none",),
                default_effort="none",
                mandatory=None,
            ),
            _entry(
                "deepseek/deepseek-v4.1-flash",
                quality_effort="max",
                default_effort="high",
                supported=("max", "high", "low", "none"),
                default_enabled=True,
            ),
        ]
    )


def _upstream_bytes(count=1000):
    return json.dumps({f"up/{i}": {} for i in range(count)}).encode()


def _upstream_with_collision():
    data = {f"up/{i}": {} for i in range(1000)}
    data["openrouter/z-ai/glm-5.3"] = {}
    return json.dumps(data).encode()


# The rate-card entry for openrouter/z-ai/glm-5.3: base $0.022/$0.40 per 1M,
# tier above 100k tokens $0.50/$2.50 per 1M, cache $0.005/$0.625 per 1M.
# These are the same prices LiteLLM's upstream map would carry, encoded with
# its flat `*_above_100k_tokens` fields instead of our `tiered_pricing`.
_GLM_EQUIVALENT_UPSTREAM = {
    "input_cost_per_token": 2.2e-8,
    "output_cost_per_token": 4e-7,
    "cache_read_input_token_cost": 5e-9,
    "cache_creation_input_token_cost": 6.25e-7,
    "input_cost_per_token_above_100k_tokens": 5e-7,
    "output_cost_per_token_above_100k_tokens": 2.5e-6,
    "cache_read_input_token_cost_above_100k_tokens": 5e-8,
    "cache_creation_input_token_cost_above_100k_tokens": 6.25e-7,
    "supports_prompt_caching": True,
}


def _upstream_with_priced_collision(entry):
    data = {f"up/{i}": {} for i in range(1000)}
    data["openrouter/z-ai/glm-5.3"] = entry
    return json.dumps(data).encode()


def test_rate_card_keys_and_purity():
    card, _ = bla.build_rate_card(_basic_catalog())
    assert set(card) == {
        "openrouter/z-ai/glm-5.3",
        "openrouter/tencent/hy3",
        "openrouter/deepseek/deepseek-v4.1-flash",
    }
    assert all("_meta" not in e for e in card.values())
    assert all(
        not ({"rank", "score", "quality", "reasons"} & set(e)) for e in card.values()
    )


def test_rate_card_base_cost_and_capabilities():
    card, _ = bla.build_rate_card(_basic_catalog())
    e = card["openrouter/z-ai/glm-5.3"]
    assert e["litellm_provider"] == "openrouter"
    assert e["mode"] == "chat"
    assert e["input_cost_per_token"] == pytest.approx(0.022 / 1e6)
    assert e["output_cost_per_token"] == pytest.approx(0.4 / 1e6)
    assert e["max_input_tokens"] == 1_048_576
    assert e["max_output_tokens"] == 64_000
    assert e["supports_function_calling"] is True
    assert e["supports_vision"] is True
    assert e["cache_read_input_token_cost"] == pytest.approx(0.005 / 1e6)
    assert e["cache_creation_input_token_cost"] == pytest.approx(0.625 / 1e6)


def test_rate_card_tier_ranges_share_boundaries():
    card, _ = bla.build_rate_card(_basic_catalog())
    tiers = card["openrouter/z-ai/glm-5.3"]["tiered_pricing"]
    assert [t["range"] for t in tiers] == [[0, 100_000], [100_000, 1_048_576]]
    assert tiers[0]["input_cost_per_token"] == pytest.approx(0.022 / 1e6)
    assert tiers[1]["input_cost_per_token"] == pytest.approx(0.5 / 1e6)
    assert tiers[0]["cache_read_input_token_cost"] == pytest.approx(0.005 / 1e6)
    assert tiers[1]["cache_read_input_token_cost"] == pytest.approx(0.05 / 1e6)
    assert tiers[1]["cache_creation_input_token_cost"] == pytest.approx(0.625 / 1e6)


def test_rate_card_off_peak_single_level():
    card, _ = bla.build_rate_card(_basic_catalog())
    e = card["openrouter/tencent/hy3"]
    assert e["off_peak_pricing"]["input_cost_per_token"] == pytest.approx(0.0825 / 1e6)
    assert e["off_peak_pricing"]["hours_utc"] == ["16:00-00:00"]
    assert e["off_peak_pricing"]["cache_read_input_token_cost"] == pytest.approx(
        0.05 / 1e6
    )


def test_rate_card_off_peak_weekday_windows():
    catalog = _basic_catalog()
    schedule = catalog["models"][1]["pricing"]["schedule"]
    schedule[0]["utc_days"] = ["saturday", "sunday"]
    schedule[0]["utc_start"] = 0
    schedule[0]["utc_end"] = 0
    schedule[0]["coverage"] = 2 / 7
    schedule[1]["utc_days"] = [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ]
    schedule[1]["utc_start"] = 0
    schedule[1]["utc_end"] = 0
    schedule[1]["coverage"] = 5 / 7
    card, _ = bla.build_rate_card(catalog)
    off = card["openrouter/tencent/hy3"]["off_peak_pricing"]
    assert off["windows"] == [{"hours_utc": ["00:00-00:00"], "weekdays": [6, 7]}]


def test_rate_card_reasoning_flags():
    card, _ = bla.build_rate_card(_basic_catalog())
    e = card["openrouter/deepseek/deepseek-v4.1-flash"]
    assert e["supports_reasoning"] is True
    assert e["supports_none_reasoning_effort"] is True
    assert e["reasoning_effort_levels"] == ["max", "high", "low", "none"]
    assert e["default_reasoning_effort"] == "high"


def test_rate_card_non_reasoning_flags():
    # A plain non-reasoning model may carry no effort metadata at all; it
    # must not advertise a reasoning-off toggle just because the list is
    # empty (the real catalog shape, not the synthetic "none" fixture).
    flags = bla._reasoning_flags(
        {
            "reasoning": {
                "default_effort": "none",
                "supported_efforts": [],
                "default_enabled": None,
                "mandatory": None,
                "supports_max_tokens": None,
                "depths": [],
            }
        }
    )
    assert flags == {
        "supports_reasoning": False,
        "supports_none_reasoning_effort": False,
    }


def test_steering_non_reasoning_omits_efforts():
    r = bla._reasoning(
        {
            "reasoning": {
                "default_effort": "none",
                "supported_efforts": [],
                "default_enabled": None,
                "mandatory": None,
                "supports_max_tokens": None,
                "depths": [],
            }
        }
    )
    assert r["preferred"] is None
    assert r["model_default"] is None


def test_rate_card_non_reasoning_synthetic_none_still_toggles():
    card, _ = bla.build_rate_card(_basic_catalog())
    e = card["openrouter/tencent/hy3"]
    assert e["supports_reasoning"] is False
    assert e["supports_none_reasoning_effort"] is True


def test_rate_card_off_peak_multiple_levels_omitted():
    catalog = _basic_catalog()
    catalog["models"][1]["pricing"]["schedule"] = [
        {
            "utc_days": None,
            "utc_start": 0,
            "utc_end": 1000,
            "coverage": 0.5,
            "input_per_1m": 0.132,
            "output_per_1m": 0.528,
            "blended_per_1m": 0.231,
            "input_cache_read_per_1m": 0.1,
            "input_cache_write_per_1m": 1.0,
        },
        {
            "utc_days": None,
            "utc_start": 1000,
            "utc_end": 1100,
            "coverage": 0.25,
            "input_per_1m": 0.09,
            "output_per_1m": 0.33,
            "blended_per_1m": 0.15,
            "input_cache_read_per_1m": 0.05,
            "input_cache_write_per_1m": 0.5,
        },
        {
            "utc_days": None,
            "utc_start": 1100,
            "utc_end": 0,
            "coverage": 0.25,
            "input_per_1m": 0.08,
            "output_per_1m": 0.3,
            "blended_per_1m": 0.135,
            "input_cache_read_per_1m": 0.04,
            "input_cache_write_per_1m": 0.4,
        },
    ]
    card, warnings = bla.build_rate_card(catalog)
    assert "off_peak_pricing" not in card["openrouter/tencent/hy3"]
    assert any("multiple off-peak" in w for w in warnings)


def test_rate_card_tiers_and_schedule_keeps_tiers_omits_offpeak():
    catalog = _basic_catalog()
    catalog["models"][0]["pricing"]["schedule"] = [
        {
            "utc_days": None,
            "utc_start": 0,
            "utc_end": 0,
            "coverage": 1.0,
            "input_per_1m": 0.01,
            "output_per_1m": 0.2,
            "blended_per_1m": 0.05,
            "input_cache_read_per_1m": None,
            "input_cache_write_per_1m": None,
        }
    ]
    card, warnings = bla.build_rate_card(catalog)
    e = card["openrouter/z-ai/glm-5.3"]
    assert "tiered_pricing" in e
    assert "off_peak_pricing" not in e
    assert any("tiered and scheduled" in w for w in warnings)


@pytest.mark.parametrize(
    "tiers",
    [
        [{"min_prompt_tokens": 0, "input_per_1m": 1, "output_per_1m": 2}],
        [
            {"min_prompt_tokens": 200, "input_per_1m": 1, "output_per_1m": 2},
            {"min_prompt_tokens": 100, "input_per_1m": 1, "output_per_1m": 2},
        ],
        [{"min_prompt_tokens": 1_048_576, "input_per_1m": 1, "output_per_1m": 2}],
    ],
)
def test_rate_card_bad_tiers_fail(tiers):
    catalog = _basic_catalog()
    catalog["models"][0]["pricing"]["tiers"] = tiers
    with pytest.raises(ValueError):
        bla.build_rate_card(catalog)


def test_rate_card_missing_optional_fields():
    catalog = _basic_catalog()
    entry = catalog["models"][0]
    entry.pop("max_output_tokens")
    entry.pop("input_modalities")
    entry["pricing"].pop("input_cache_read_per_1m")
    entry["pricing"].pop("input_cache_write_per_1m")
    entry["pricing"]["base"].pop("input_cache_read_per_1m")
    entry["pricing"]["base"].pop("input_cache_write_per_1m")
    card, _ = bla.build_rate_card(catalog)
    e = card["openrouter/z-ai/glm-5.3"]
    assert "max_output_tokens" not in e
    assert e["supports_vision"] is False
    assert "cache_read_input_token_cost" not in e
    assert "cache_creation_input_token_cost" not in e


def test_rate_card_rejects_empty_catalog():
    catalog = _basic_catalog()
    catalog["models"] = []
    catalog["pool"] = {"listed": 0, "candidates": 0, "dropped": make_dropped()}
    catalog["rankings"] = {p: [] for p in ("balanced", "price", "quality")}
    catalog["sources"]["aa"].update(
        matched_aa=0,
        matched_catalog=0,
        matched_openrouter=0,
        matched_default=0,
    )
    with pytest.raises(ValueError, match="no models"):
        bla.build_rate_card(catalog)


def test_rate_card_duplicate_keys_fail():
    catalog = _basic_catalog()
    catalog["models"].append(dict(catalog["models"][0]))
    with pytest.raises(ValueError):
        bla.build_rate_card(catalog)


def test_serializers_deterministic():
    doc = {"b": 1, "a": 2}
    assert bla.serialize_readable(doc) == b'{\n  "a": 2,\n  "b": 1\n}\n'
    assert bla.serialize_compact(doc) == b'{"a":2,"b":1}\n'


def _rate_card_bytes():
    card, warnings = bla.build_rate_card(_basic_catalog())
    return bla.serialize_readable(card), warnings


def test_steering_copies_provider_without_model():
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(_basic_catalog(), raw, "deadbee", warnings)
    entry = steering["openrouter/z-ai/glm-5.3"]
    assert "model" not in entry["provider"]
    assert entry["provider"]["order"] == ["morph/fp8", "deepinfra/fp8"]
    assert entry["provider"]["allow_fallbacks"] is True


def test_steering_strict_profile():
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(_basic_catalog(), raw, "deadbee", warnings)
    strict = steering["openrouter/z-ai/glm-5.3"]["provider_strict"]
    assert strict["order"] == ["morph/fp8"]
    assert strict["allow_fallbacks"] is False
    assert strict["max_price"] == {"prompt": 0.022, "completion": 0.4}
    assert strict["quantizations"] == ["fp8"]


def test_steering_strict_profile_keeps_flex_baseline():
    # order[0] is the baseline, Flex or not: the strict profile must pin
    # that exact tag and keep max_price on the baseline pricing.base.
    catalog = _basic_catalog()
    entry = catalog["models"][0]
    entry["steering"]["provider"]["order"] = ["morph/fp8/flex", "deepinfra/fp8"]
    entry["endpoints"][0]["tag"] = "morph/fp8/flex"
    entry["endpoints"][0]["service_tier"] = "flex"
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(catalog, raw, "deadbee", warnings)
    strict = steering["openrouter/z-ai/glm-5.3"]["provider_strict"]
    assert strict["order"] == ["morph/fp8/flex"]
    assert strict["allow_fallbacks"] is False
    assert strict["max_price"] == {"prompt": 0.022, "completion": 0.4}


def test_steering_strict_quantization_comes_from_baseline_endpoint():
    catalog = _basic_catalog()
    entry = catalog["models"][0]
    entry["default_precision"] = "fp8"
    entry["baseline_precision"] = "bf16"
    entry["steering"]["provider"]["order"] = ["morph/bf16", "deepinfra/fp8"]
    entry["endpoints"][0]["tag"] = "morph/bf16"
    entry["endpoints"][0]["quantization"] = "bf16"
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(catalog, raw, "deadbee", warnings)
    strict = steering["openrouter/z-ai/glm-5.3"]["provider_strict"]
    assert strict["quantizations"] == ["bf16"]


@pytest.mark.parametrize("precision", ["fp8", None])
def test_steering_strict_uses_published_quote_precision_for_duplicate_tag(precision):
    catalog = _basic_catalog()
    entry = catalog["models"][0]
    entry["baseline_precision"] = precision
    entry["endpoints"] = [
        {
            **entry["endpoints"][0],
            "quantization": "fp16",
            "tag": "morph/fp8",
            "supports_tool_choice": {
                "none": False,
                "auto": True,
                "required": False,
                "function": False,
            },
        },
        {
            **entry["endpoints"][0],
            "quantization": precision,
            "tag": "morph/fp8",
            "supports_tool_choice": {
                "none": True,
                "auto": True,
                "required": False,
                "function": False,
            },
        },
    ]
    entry["steering"]["provider"]["order"] = ["morph/fp8"]
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(catalog, raw, "deadbee", warnings)
    strict = steering["openrouter/z-ai/glm-5.3"]["provider_strict"]
    assert strict.get("quantizations") == ([precision] if precision else None)


def test_steering_strict_omits_unknown_baseline_quantization():
    catalog = _basic_catalog()
    entry = catalog["models"][0]
    entry["default_precision"] = "fp8"
    entry["baseline_precision"] = None
    entry["steering"]["provider"]["order"] = ["morph", "deepinfra/fp8"]
    entry["endpoints"][0]["tag"] = "morph"
    entry["endpoints"][0]["quantization"] = None
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(catalog, raw, "deadbee", warnings)
    strict = steering["openrouter/z-ai/glm-5.3"]["provider_strict"]
    assert "quantizations" not in strict


def test_steering_reasoning_prefers_rank_effort():
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(_basic_catalog(), raw, "deadbee", warnings)
    r = steering["openrouter/z-ai/glm-5.3"]["reasoning"]
    assert r["preferred"] == {"effort": "max"}
    assert r["model_default"] == {"effort": "high"}
    assert r["supported_efforts"] == ["max", "high", "low", "none"]
    assert r["mandatory"] is False


def _single_state_catalog():
    catalog = _basic_catalog()
    model = catalog["models"][0]
    model["quality_effort"] = "reasoning"
    model["reasoning"].update(
        {
            "default_effort": "reasoning",
            "supported_efforts": [],
            "default_enabled": True,
            "mandatory": False,
        }
    )
    return catalog


def test_rate_card_single_state_reasoning_omits_internal_effort():
    card, _ = bla.build_rate_card(_single_state_catalog())
    entry = card["openrouter/z-ai/glm-5.3"]
    assert entry["supports_reasoning"] is True
    assert entry["supports_none_reasoning_effort"] is True
    assert "default_reasoning_effort" not in entry
    assert "reasoning_effort_levels" not in entry


def test_steering_single_state_reasoning_omits_internal_effort():
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(_single_state_catalog(), raw, "deadbee", warnings)
    r = steering["openrouter/z-ai/glm-5.3"]["reasoning"]
    assert r["preferred"] is None
    assert r["model_default"] is None
    assert r["supported_efforts"] == []


def test_steering_meta_hash_and_entries():
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(_basic_catalog(), raw, "deadbee", warnings)
    meta = steering["_meta"]
    assert meta["rate_card_sha256"] == hashlib.sha256(raw).hexdigest()
    assert meta["entries"] == 3
    assert meta["catalog_schema_version"] == 6
    assert meta["warnings"] == sorted(meta["warnings"])


def test_steering_missing_steering_fails():
    catalog = _basic_catalog()
    catalog["models"][0]["steering"] = None
    raw, warnings = _rate_card_bytes()
    with pytest.raises(ValueError):
        bla.build_steering(catalog, raw, "deadbee", warnings)


def test_reasoning_present_null_preferred_does_not_fallback_to_default():
    catalog = _basic_catalog()
    model = catalog["models"][0]
    model["quality"] = None
    model["quality_match"] = None
    model["quality_as_of"] = None
    model["quality_drift"] = None
    model["quality_effort"] = None
    model["reasoning"].update(
        {
            "preferred_effort": None,
            "effort_basis": None,
            "highest_supported": "max",
        }
    )
    catalog["sources"]["aa"]["matched_aa"] -= 1
    catalog["sources"]["aa"]["matched_default"] -= 1
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(catalog, raw, "deadbee", warnings)
    entry = steering["openrouter/z-ai/glm-5.3"]
    assert entry["reasoning"]["preferred"] is None
    assert entry["reasoning"]["effort_basis"] is None
    assert entry["reasoning"]["highest_supported"] == "max"
    assert entry["reasoning"]["model_default"] == {"effort": "high"}
    assert entry["provider_reasoning"] is None


def test_reasoning_unlabeled_uses_canonical_preferred_and_sibling_basis():
    catalog = _basic_catalog()
    model = catalog["models"][0]
    model["quality"] = 27.8
    model["quality_match"] = "aa"
    model["quality_effort"] = None
    model["reasoning"].update(
        {
            "preferred_effort": "max",
            "effort_basis": "unlabeled",
            "highest_supported": "max",
        }
    )
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(catalog, raw, "deadbee", warnings)
    r = steering["openrouter/z-ai/glm-5.3"]["reasoning"]
    assert r["preferred"] == {"effort": "max"}
    assert r["effort_basis"] == "unlabeled"
    assert r["highest_supported"] == "max"
    assert r["model_default"] == {"effort": "high"}


def test_provider_reasoning_reorders_capable_unknown_incapable():
    catalog = _basic_catalog()
    model = catalog["models"][0]
    model["steering"]["provider"]["order"] = [
        "incapable/fp8",
        "unknown/fp8",
        "capable/fp8",
    ]
    model["endpoints"] = [
        {
            **model["endpoints"][0],
            "tag": "incapable/fp8",
            "supported_parameters": ["tools"],
        },
        {
            **model["endpoints"][0],
            "tag": "unknown/fp8",
            "supported_parameters": None,
        },
        {
            **model["endpoints"][0],
            "tag": "capable/fp8",
            "supported_parameters": ["tools", "reasoning_effort"],
        },
    ]
    raw, warnings = _rate_card_bytes()
    steering = bla.build_steering(catalog, raw, "deadbee", warnings)
    entry = steering["openrouter/z-ai/glm-5.3"]
    # Price-first order stays intact on `provider`; `provider_reasoning` reorders.
    assert entry["provider"]["order"] == ["incapable/fp8", "unknown/fp8", "capable/fp8"]
    assert entry["provider_reasoning"]["order"] == [
        "capable/fp8",
        "unknown/fp8",
        "incapable/fp8",
    ]
    assert entry["provider_reasoning"]["ignore"] == entry["provider"]["ignore"]
    assert "provider_strict_reasoning" not in entry


def test_reasoning_canonical_fields_not_clobbered_by_supports_reasoning_heuristic():
    # 1. Model with supported_efforts: ["none"] and omitted mandatory/default_enabled.
    cat_none_only = _basic_catalog()
    m1 = cat_none_only["models"][0]
    m1["quality_effort"] = "none"
    m1["reasoning"] = {
        "default_effort": "none",
        "supported_efforts": ["none"],
        "default_enabled": None,
        "mandatory": None,
        "supports_max_tokens": None,
        "preferred_effort": "none",
        "effort_basis": "measured",
        "highest_supported": "none",
        "depths": [
            {
                "effort": "none",
                "index": 50.0,
                "cost_per_task_usd": 0.1,
                "source": "aa",
                "as_of": "t1",
            }
        ],
    }
    raw, warnings = _rate_card_bytes()
    steering1 = bla.build_steering(cat_none_only, raw, "deadbee", warnings)
    r1 = steering1["openrouter/z-ai/glm-5.3"]["reasoning"]
    assert r1["preferred"] == {"effort": "none"}
    assert r1["effort_basis"] == "measured"
    assert r1["highest_supported"] == "none"

    # 2. Single-state model with supported_efforts: [], mandatory/default_enabled: None,
    # measured at "none".
    cat_single = _basic_catalog()
    m2 = cat_single["models"][0]
    m2["quality_effort"] = "none"
    m2["reasoning"] = {
        "default_effort": "none",
        "supported_efforts": [],
        "default_enabled": None,
        "mandatory": None,
        "supports_max_tokens": None,
        "preferred_effort": "none",
        "effort_basis": "measured",
        "highest_supported": None,
        "depths": [
            {
                "effort": "none",
                "index": 50.0,
                "cost_per_task_usd": 0.1,
                "source": "aa",
                "as_of": "t1",
            }
        ],
    }
    steering2 = bla.build_steering(cat_single, raw, "deadbee", warnings)
    r2 = steering2["openrouter/z-ai/glm-5.3"]["reasoning"]
    assert r2["preferred"] == {"effort": "none"}
    assert r2["effort_basis"] == "measured"
    assert r2["highest_supported"] is None


def test_merge_clean():
    raw, warnings = _rate_card_bytes()
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "ok", _upstream_bytes(), None, None
    )
    data = json.loads(merged)
    assert len(data) == 1003
    assert data["openrouter/z-ai/glm-5.3"]["litellm_provider"] == "openrouter"
    assert status["merged"]["status"] == "ok"
    assert status["merged"]["entries"] == 1003
    assert status["merged"]["rate_card_sha256"] == hashlib.sha256(raw).hexdigest()
    assert status["report"]["needed"] is False


def test_price_differences_tiered_matches_above_fields():
    ours = {
        "input_cost_per_token": 2.2e-8,
        "output_cost_per_token": 4e-7,
        "cache_read_input_token_cost": 5e-9,
        "cache_creation_input_token_cost": 6.25e-7,
        "tiered_pricing": [
            {
                "range": [0, 100_000],
                "input_cost_per_token": 2.2e-8,
                "output_cost_per_token": 4e-7,
                "cache_read_input_token_cost": 5e-9,
                "cache_creation_input_token_cost": 6.25e-7,
            },
            {
                "range": [100_000, 1_048_576],
                "input_cost_per_token": 5e-7,
                "output_cost_per_token": 2.5e-6,
                "cache_read_input_token_cost": 5e-8,
                "cache_creation_input_token_cost": 6.25e-7,
            },
        ],
    }
    differences, comparable, note = bla._price_differences(
        ours, _GLM_EQUIVALENT_UPSTREAM
    )
    assert differences == []
    assert comparable > 0
    assert note is None


def test_price_differences_off_peak_schedule_conflict():
    ours = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "off_peak_pricing": {
            "input_cost_per_token": 5e-7,
            "output_cost_per_token": 1e-6,
        },
    }
    upstream = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "off_peak_pricing": {
            "input_cost_per_token": 4e-7,
            "output_cost_per_token": 1e-6,
        },
    }
    differences, comparable, note = bla._price_differences(ours, upstream)
    assert comparable > 0
    assert note == "off-peak pricing differs"
    assert differences[-1] == {
        "field": "off_peak_pricing",
        "from_tokens": "off-peak",
        "model_compare": "present",
        "upstream": "present",
    }


def test_merge_equivalent_collision_keeps_upstream_entry():
    raw, _ = _rate_card_bytes()
    upstream = _upstream_with_priced_collision(_GLM_EQUIVALENT_UPSTREAM)
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "ok", upstream, None, None
    )
    data = json.loads(merged)
    assert status["merged"]["status"] == "ok"
    assert status["merged"]["entries"] == 1003
    assert status["merged"]["rate_card_sha256"] == hashlib.sha256(raw).hexdigest()
    assert status["report"]["needed"] is False
    assert status["collisions"] == ["openrouter/z-ai/glm-5.3"]
    detail = status["collision_details"][0]
    assert detail["key"] == "openrouter/z-ai/glm-5.3"
    assert detail["resolution"] == "upstream"
    assert detail["price_equal"] is True
    assert detail["overridden"] is False
    assert detail["differences"] == []
    # Keeping upstream preserves its extra capability fields.
    assert data["openrouter/z-ai/glm-5.3"]["supports_prompt_caching"] is True
    assert "max_output_tokens" not in data["openrouter/z-ai/glm-5.3"]


def test_merge_price_conflict_freezes_and_reports_diff():
    raw, _ = _rate_card_bytes()
    conflict = dict(_GLM_EQUIVALENT_UPSTREAM)
    conflict["input_cost_per_token"] = 4.4e-8
    conflict["input_cost_per_token_above_100k_tokens"] = 1e-6
    upstream = _upstream_with_priced_collision(conflict)
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "ok", upstream, None, None
    )
    assert merged is None
    assert status["merged"]["status"] == "skipped"
    assert status["merged"]["reason"] == "collision"
    assert status["report"]["needed"] is True
    detail = status["collision_details"][0]
    assert detail["resolution"] == "blocked"
    assert detail["price_equal"] is False
    assert detail["overridden"] is False
    assert detail["differences"] == [
        {
            "field": "input_cost_per_token",
            "from_tokens": 0,
            "model_compare": 2.2e-8,
            "upstream": 4.4e-8,
        },
        {
            "field": "input_cost_per_token",
            "from_tokens": 100_000,
            "model_compare": 5e-7,
            "upstream": 1e-6,
        },
    ]


def test_merge_conflict_override_fragment_merges_our_entry():
    raw, _ = _rate_card_bytes()
    conflict = dict(_GLM_EQUIVALENT_UPSTREAM)
    conflict["input_cost_per_token"] = 4.4e-8
    upstream = _upstream_with_priced_collision(conflict)
    overrides = {
        "openrouter/z-ai/glm-5.3": {
            "resolution": "fragment",
            "reason": "baseline price is intentional",
        }
    }
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "ok", upstream, None, None, overrides
    )
    data = json.loads(merged)
    assert status["merged"]["status"] == "ok"
    assert status["merged"]["entries"] == 1003
    assert status["report"]["needed"] is False
    detail = status["collision_details"][0]
    assert detail["resolution"] == "fragment"
    assert detail["overridden"] is True
    assert detail["override_reason"] == "baseline price is intentional"
    assert detail["price_equal"] is False
    assert data["openrouter/z-ai/glm-5.3"]["max_output_tokens"] == 64_000
    assert "supports_prompt_caching" not in data["openrouter/z-ai/glm-5.3"]


def test_merge_conflict_override_upstream_merges_upstream_entry():
    raw, _ = _rate_card_bytes()
    conflict = dict(_GLM_EQUIVALENT_UPSTREAM)
    conflict["input_cost_per_token"] = 4.4e-8
    upstream = _upstream_with_priced_collision(conflict)
    overrides = {
        "openrouter/z-ai/glm-5.3": {"resolution": "upstream"},
    }
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "ok", upstream, None, None, overrides
    )
    data = json.loads(merged)
    assert status["merged"]["status"] == "ok"
    assert status["report"]["needed"] is False
    detail = status["collision_details"][0]
    assert detail["resolution"] == "upstream"
    assert detail["overridden"] is True
    assert detail["price_equal"] is False
    assert data["openrouter/z-ai/glm-5.3"]["supports_prompt_caching"] is True
    assert "max_output_tokens" not in data["openrouter/z-ai/glm-5.3"]


def test_load_collision_overrides(tmp_path):
    path = tmp_path / "overrides.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "overrides": {
                    "openrouter/z-ai/glm-5.3": {
                        "resolution": "fragment",
                        "reason": "reviewed",
                    }
                },
            }
        )
    )
    assert bla.load_collision_overrides(path) == {
        "openrouter/z-ai/glm-5.3": {
            "resolution": "fragment",
            "reason": "reviewed",
        }
    }


def test_repo_collision_overrides_file_is_valid():
    path = Path(bla.__file__).with_name(bla.OVERRIDES_NAME)
    overrides = bla.load_collision_overrides(path)
    assert overrides["openrouter/google/gemini-4-hydrogen"]["resolution"] == "fragment"


def test_reviewed_deepseek_v4_pro_override_unfreezes_merge_and_keeps_metadata():
    key = "openrouter/deepseek/deepseek-v4-pro"
    fragment = {
        "input_cost_per_token": 1.30e-6,
        "output_cost_per_token": 2.60e-6,
        "cache_read_input_token_cost": 0.10e-6,
    }
    upstream_entry = {
        "input_cost_per_token": 0.90e-6,
        "output_cost_per_token": 1.50e-6,
        "cache_read_input_token_cost": 0.20e-6,
        "supports_tool_choice": True,
        "supports_response_schema": True,
        "source": "https://openrouter.ai/api/v1/models?output_modalities=all",
    }
    upstream_map = json.loads(_upstream_bytes())
    upstream_map[key] = upstream_entry
    upstream = json.dumps(upstream_map).encode()
    previous = _upstream_bytes()
    raw = json.dumps({key: fragment}).encode()
    args = (_basic_catalog(), "deadbee", raw, "ok", upstream, previous, None)

    frozen, blocked = bla.build_merge_status(*args)
    assert frozen == previous
    assert blocked["merged"]["status"] == "frozen"
    assert blocked["report"]["needed"] is True

    path = Path(bla.__file__).with_name(bla.OVERRIDES_NAME)
    overrides = bla.load_collision_overrides(path)
    merged, status = bla.build_merge_status(*args, overrides)
    assert json.loads(merged)[key] == upstream_entry
    assert json.loads(raw)[key] == fragment
    assert status["merged"]["status"] == "ok"
    assert status["report"]["needed"] is False
    (detail,) = status["collision_details"]
    assert detail["key"] == key
    assert detail["resolution"] == "upstream"
    assert detail["overridden"] is True
    assert "DeepInfra FP8 Strict-ZDR" in detail["override_reason"]
    assert {diff["field"] for diff in detail["differences"]} == set(fragment)

    unknown = "openrouter/acme/unreviewed"
    upstream_map[unknown] = upstream_entry
    still_frozen, new_status = bla.build_merge_status(
        _basic_catalog(), "deadbee", json.dumps({key: fragment, unknown: fragment}).encode(),
        "ok", json.dumps(upstream_map).encode(), previous, None, overrides,
    )
    assert still_frozen == previous
    assert new_status["report"]["needed"] is True
    assert {d["key"]: d["resolution"] for d in new_status["collision_details"]} == {
        key: "upstream", unknown: "blocked",
    }


def test_load_collision_overrides_rejects_unknown_resolution(tmp_path):
    path = tmp_path / "overrides.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "overrides": {
                    "openrouter/z-ai/glm-5.3": {"resolution": "ours"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="resolution"):
        bla.load_collision_overrides(path)


@pytest.mark.parametrize("version", [True, 1.0, 2])
def test_load_collision_overrides_rejects_non_int_v1_schema(tmp_path, version):
    path = tmp_path / "overrides.json"
    path.write_text(json.dumps({"schema_version": version, "overrides": {}}))
    with pytest.raises(ValueError, match="schema_version"):
        bla.load_collision_overrides(path)


@pytest.mark.parametrize(
    "bad_overrides",
    [
        [],
        ["openrouter/z-ai/glm-5.3"],
        "invalid",
        {"openrouter/not-colliding": {"resolution": "bogus"}},
        {"bad/key": {"resolution": "fragment"}},
    ],
)
def test_build_merge_status_validates_overrides_even_without_collisions(bad_overrides):
    raw, _ = _rate_card_bytes()
    with pytest.raises(ValueError):
        bla.build_merge_status(
            _basic_catalog(),
            "deadbee",
            raw,
            "failed",
            None,
            None,
            None,
            bad_overrides,
        )


def test_price_differences_float_tiered_bounds_detects_conflict():
    ours = {
        "input_cost_per_token": 5e-8,
        "output_cost_per_token": 4e-7,
        "cache_read_input_token_cost": 5e-8,
        "cache_creation_input_token_cost": 5e-8,
    }
    upstream = {
        "input_cost_per_token": 5e-8,
        "output_cost_per_token": 4e-7,
        "tiered_pricing": [
            {
                "range": [0.0, 256000.0],
                "input_cost_per_token": 5e-8,
                "output_cost_per_token": 4e-7,
            },
            {
                "range": [256000.0, 1000000.0],
                "input_cost_per_token": 2.5e-7,
                "output_cost_per_token": 2e-6,
            },
        ],
    }
    differences, comparable, note = bla._price_differences(ours, upstream)
    assert comparable > 0
    assert note is None
    assert differences == [
        {
            "field": "input_cost_per_token",
            "from_tokens": 256_000,
            "model_compare": 5e-8,
            "upstream": 2.5e-7,
        },
        {
            "field": "output_cost_per_token",
            "from_tokens": 256_000,
            "model_compare": 4e-7,
            "upstream": 2e-6,
        },
        {
            "field": "cache_read_input_token_cost",
            "from_tokens": 256_000,
            "model_compare": 5e-8,
            "upstream": 2.5e-7,
        },
        {
            "field": "cache_creation_input_token_cost",
            "from_tokens": 256_000,
            "model_compare": 5e-8,
            "upstream": 2.5e-7,
        },
    ]


def test_price_differences_requires_both_base_input_and_output():
    ours = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
    }
    upstream = {
        "input_cost_per_token": 1e-6,
    }
    differences, comparable, note = bla._price_differences(ours, upstream)
    assert differences == []
    assert comparable == 0
    assert note == "no comparable base price"


def test_price_differences_blocks_when_upstream_misses_our_cache_rate():
    ours = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_read_input_token_cost": 1e-7,
    }
    upstream = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
    }
    differences, comparable, note = bla._price_differences(ours, upstream)
    assert comparable == 3
    assert note is None
    assert differences == [
        {
            "field": "cache_read_input_token_cost",
            "from_tokens": 0,
            "model_compare": 1e-7,
            "upstream": "absent",
        }
    ]
    # Upstream defining extra cache rates while ours omits them stays skipped.
    rev_diff, rev_comp, rev_note = bla._price_differences(upstream, ours)
    assert rev_diff == []
    assert rev_comp == 2
    assert rev_note is None


def test_price_differences_non_k_and_decimal_k_thresholds():
    ours = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_read_input_token_cost": 1e-7,
        "cache_creation_input_token_cost": 1e-6,
        "tiered_pricing": [
            {
                "range": [0, 32_500],
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_creation_input_token_cost": 1e-6,
            },
            {
                "range": [32_500, 200_000],
                "input_cost_per_token": 2e-6,
                "output_cost_per_token": 4e-6,
                "cache_read_input_token_cost": 2e-7,
                "cache_creation_input_token_cost": 2e-6,
            },
            {
                "range": [200_000, 1_000_000],
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 6e-6,
                "cache_read_input_token_cost": 3e-7,
                "cache_creation_input_token_cost": 3e-6,
            },
        ],
    }
    upstream = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_read_input_token_cost": 1e-7,
        "cache_creation_input_token_cost": 1e-6,
        "input_cost_per_token_above_32.5k_tokens": 2e-6,
        "output_cost_per_token_above_32.5k_tokens": 4e-6,
        "cache_read_input_token_cost_above_32.5k_tokens": 2e-7,
        "cache_creation_input_token_cost_above_32.5k_tokens": 2e-6,
        "input_cost_per_token_above_200000_tokens": 3e-6,
        "output_cost_per_token_above_200000_tokens": 6e-6,
        "cache_read_input_token_cost_above_200000_tokens": 3e-7,
        "cache_creation_input_token_cost_above_200000_tokens": 3e-6,
        # Non-integral threshold must be ignored rather than rounded into the schedule.
        "input_cost_per_token_above_1.5_tokens": 9e-6,
    }
    differences, comparable, note = bla._price_differences(ours, upstream)
    assert differences == []
    assert comparable == 12
    assert note is None


def test_price_schedule_tiered_omitted_fields_and_precedence():
    tiered_entry = {
        "input_cost_per_token": 9e-6,
        "output_cost_per_token": 4e-6,
        "input_cost_per_token_above_100k_tokens": 9e-5,
        "tiered_pricing": [
            {
                "range": [0, 100_000],
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "cache_read_input_token_cost": 1e-7,
            },
            {
                "range": [100_000, 1_000_000],
                "input_cost_per_token": 3e-6,
                # output omits -> top-level 4e-6; cache omits -> tier input 3e-6.
            },
        ],
    }
    schedule = bla._price_schedule(tiered_entry)
    assert schedule == [
        (
            0,
            {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_creation_input_token_cost": 1e-6,
            },
        ),
        (
            100_000,
            {
                "input_cost_per_token": 3e-6,
                "output_cost_per_token": 4e-6,
                "cache_read_input_token_cost": 3e-6,
                "cache_creation_input_token_cost": 3e-6,
            },
        ),
    ]

    # Empty/invalid tiered_pricing falls back to base + *_above_* path.
    fallback_entry = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "input_cost_per_token_above_100k_tokens": 2e-6,
        "tiered_pricing": [{"range": [-1, 100_000], "input_cost_per_token": 9e-6}],
    }
    assert bla._price_schedule(fallback_entry) == [
        (0, {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}),
        (100_000, {"input_cost_per_token": 2e-6, "output_cost_per_token": 2e-6}),
    ]


def test_price_differences_off_peak_semantic_equivalence():
    ours = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "off_peak_pricing": {
            "input_cost_per_token": 0.1 / 1_000_000.0,  # 1.0000000000000001e-07
            "output_cost_per_token": 0.2 / 1_000_000.0,
            "hours_utc": ["16:00-00:00"],
            "windows": [{"hours_utc": ["00:00-00:00"], "weekdays": [6, 7]}],
        },
    }
    upstream = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "off_peak_pricing": {
            "input_cost_per_token": 1e-7,
            "output_cost_per_token": 2e-7,
            "hours_utc": "16:00-00:00",
            "windows": [{"hours_utc": "00:00-00:00", "weekdays": ["sun", "sat"]}],
        },
    }
    differences, comparable, note = bla._price_differences(ours, upstream)
    assert differences == []
    assert comparable > 0
    assert note is None


def test_merge_collision_freezes_previous():
    raw, _ = _rate_card_bytes()
    prev_data = {f"old/{i}": {} for i in range(1000)}
    prev_data["openrouter/z-ai/glm-5.3"] = {"x": 1}
    prev_merged = json.dumps(prev_data).encode()
    upstream_data = {f"up/{i}": {} for i in range(1000)}
    upstream_data["openrouter/z-ai/glm-5.3"] = {"x": 2}
    upstream = json.dumps(upstream_data).encode()
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "ok", upstream, prev_merged, None
    )
    assert merged == prev_merged
    assert status["merged"]["status"] == "frozen"
    assert status["merged"]["reason"] == "collision"
    assert status["collisions"] == ["openrouter/z-ai/glm-5.3"]
    assert status["report"]["needed"] is True


def test_fetch_failure_counter_and_report_threshold():
    raw, _ = _rate_card_bytes()
    merged, status = bla.build_merge_status(
        _basic_catalog(),
        "deadbee",
        raw,
        "failed",
        None,
        None,
        {"upstream_fetch_failures": 2},
    )
    assert merged is None
    assert status["merged"]["status"] == "skipped"
    assert status["upstream_fetch_failures"] == 3
    assert status["report"]["needed"] is True


@pytest.mark.parametrize(
    "previous_failures, expected_count, expected_report",
    [
        (0, 1, False),
        (1, 2, False),
        (2, 3, True),
        (3, 4, True),
        (4, 5, True),
    ],
)
def test_fetch_failure_report_threshold_ladder(
    previous_failures, expected_count, expected_report
):
    raw, _ = _rate_card_bytes()
    merged, status = bla.build_merge_status(
        _basic_catalog(),
        "deadbee",
        raw,
        "failed",
        None,
        None,
        {"upstream_fetch_failures": previous_failures},
    )
    assert merged is None
    assert status["merged"]["status"] == "skipped"
    assert status["upstream_fetch_failures"] == expected_count
    assert status["report"]["needed"] is expected_report


def test_invalid_upstream_counts_as_failure():
    raw, _ = _rate_card_bytes()
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "ok", b"<html>", None, None
    )
    assert status["merged"]["status"] == "skipped"
    assert status["merged"]["reason"] == "upstream_invalid"
    assert status["upstream_fetch_failures"] == 1


def test_success_resets_failures():
    raw, _ = _rate_card_bytes()
    merged, status = bla.build_merge_status(
        _basic_catalog(),
        "deadbee",
        raw,
        "ok",
        _upstream_bytes(),
        None,
        {"upstream_fetch_failures": 5},
    )
    assert status["upstream_fetch_failures"] == 0


def test_frozen_status_keeps_explicit_null_rate_card_hash():
    raw, _ = _rate_card_bytes()
    prev_merged = json.dumps({f"up/{i}": {} for i in range(1000)}).encode()
    prev_status = {
        "merged": {"rate_card_sha256": None},
        "rate_card": {"sha256": "d" * 64},
    }
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "failed", None, prev_merged, prev_status
    )
    assert merged == prev_merged
    assert status["merged"]["status"] == "frozen"
    assert status["merged"]["rate_card_sha256"] is None


def test_collision_still_resets_failures():
    raw, _ = _rate_card_bytes()
    upstream = _upstream_with_collision()
    merged, status = bla.build_merge_status(
        _basic_catalog(),
        "deadbee",
        raw,
        "ok",
        upstream,
        None,
        {"upstream_fetch_failures": 5},
    )
    assert status["upstream_fetch_failures"] == 0


def test_first_run_collision_is_skipped():
    raw, _ = _rate_card_bytes()
    upstream = _upstream_with_collision()
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "ok", upstream, None, None
    )
    assert merged is None
    assert status["merged"]["status"] == "skipped"


def test_no_previous_and_fetch_failure_is_skipped():
    raw, _ = _rate_card_bytes()
    merged, status = bla.build_merge_status(
        _basic_catalog(), "deadbee", raw, "failed", None, None, None
    )
    assert merged is None
    assert status["merged"]["status"] == "skipped"
    assert status["report"]["needed"] is False


def test_skipped_upstream_preserves_failure_count():
    raw, _ = _rate_card_bytes()
    merged, status = bla.build_merge_status(
        _basic_catalog(),
        "deadbee",
        raw,
        "skipped",
        None,
        None,
        {"upstream_fetch_failures": 2},
    )
    assert status["upstream_fetch_failures"] == 2
    assert status["report"]["needed"] is False


def test_skipped_upstream_does_not_report_even_at_threshold():
    raw, _ = _rate_card_bytes()
    merged, status = bla.build_merge_status(
        _basic_catalog(),
        "deadbee",
        raw,
        "skipped",
        None,
        None,
        {"upstream_fetch_failures": 5},
    )
    assert status["upstream_fetch_failures"] == 5
    assert status["report"]["needed"] is False


def test_cli_writes_all_artifacts(tmp_path):
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(_basic_catalog()))
    upstream = tmp_path / "upstream.json"
    upstream.write_bytes(_upstream_bytes())
    out = tmp_path / "out"
    assert (
        bla.main(
            [
                "--catalog",
                str(catalog),
                "--output-dir",
                str(out),
                "--revision",
                "deadbee",
                "--upstream-status",
                "ok",
                "--upstream-map",
                str(upstream),
            ]
        )
        == 0
    )
    assert (out / bla.RATE_CARD_NAME).is_file()
    assert (out / bla.STEERING_NAME).is_file()
    assert (out / bla.MERGED_NAME).is_file()
    assert (out / bla.STATUS_NAME).is_file()
    status = json.loads((out / bla.STATUS_NAME).read_text())
    assert status["merged"]["status"] == "ok"


def test_cli_skips_merged_map_without_upstream(tmp_path):
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(_basic_catalog()))
    out = tmp_path / "out"
    assert (
        bla.main(
            [
                "--catalog",
                str(catalog),
                "--output-dir",
                str(out),
                "--revision",
                "deadbee",
                "--upstream-status",
                "failed",
            ]
        )
        == 0
    )
    assert (out / bla.RATE_CARD_NAME).is_file()
    assert (out / bla.STEERING_NAME).is_file()
    assert not (out / bla.MERGED_NAME).exists()
    status = json.loads((out / bla.STATUS_NAME).read_text())
    assert status["merged"]["status"] == "skipped"


def test_parse_upstream_rejects_nan_and_huge_ints_do_not_crash():
    base = {
        f"m/{i}": {"input_cost_per_token": 1e-6}
        for i in range(bla.MIN_UPSTREAM_ENTRIES)
    }
    raw_nan = (
        json.dumps(base).encode()[:-1]
        + b', "openrouter/a/b": {"input_cost_per_token": NaN}}'
    )
    assert bla.parse_upstream(raw_nan) is None
    assert bla._numeric(10**400) is False
    assert bla._same_price(1e-6, 10**400) is False
    assert bla._token_bound(10**400) is None
    with pytest.raises(ValueError):
        bla.serialize_compact({"a": float("nan")})


def test_build_steering_prefers_live_endpoint_on_duplicate_tag():
    catalog = _basic_catalog()
    model = catalog["models"][0]
    live_tag = model["steering"]["provider"]["order"][0]
    dead_dup = dict(model["endpoints"][0], tag=live_tag, status=-2, quantization="int4")
    live_ep = dict(model["endpoints"][0], tag=live_tag, status=0, quantization="fp8")
    model["endpoints"] = [dead_dup, live_ep]
    card, warnings = bla.build_rate_card(catalog)
    steering = bla.build_steering(
        catalog, bla.serialize_readable(card), "deadbee", warnings
    )
    entry = steering["openrouter/" + model["id"]]
    assert entry["provider_strict"]["quantizations"] == ["fp8"]


def test_build_steering_disambiguates_duplicate_live_endpoints_on_same_tag():
    catalog = _basic_catalog()
    model = catalog["models"][0]
    live_tag = model["steering"]["provider"]["order"][0]
    base = model["pricing"]["base"]
    # Two LIVE (status == 0) endpoints share order[0]: the first is sub-default
    # int4 with wrong price and lacks reasoning_effort; the second is the real
    # fp8 baseline supporting reasoning_effort.
    sub_dup = dict(
        model["endpoints"][0],
        tag=live_tag,
        status=0,
        quantization="int4",
        pricing={"prompt": 1e-9, "completion": 1e-9},
        supported_parameters=["tools"],
    )
    real_ep = dict(
        model["endpoints"][0],
        tag=live_tag,
        status=0,
        quantization="fp8",
        pricing={
            "prompt": base["input_per_1m"] / 1_000_000.0,
            "completion": base["output_per_1m"] / 1_000_000.0,
        },
        supported_parameters=["tools", "reasoning_effort"],
    )
    other_ep = dict(
        model["endpoints"][0],
        tag="other/fp8",
        status=0,
        quantization="fp8",
        supported_parameters=["tools"],
    )
    model["endpoints"] = [sub_dup, real_ep, other_ep]
    model["steering"]["provider"]["order"] = ["other/fp8", live_tag]
    # Also test provider_reasoning picks min tier (0) even if incapable live dup appears last.
    model["endpoints"] = [real_ep, sub_dup, other_ep]
    card, warnings = bla.build_rate_card(catalog)
    steering = bla.build_steering(
        catalog, bla.serialize_readable(card), "deadbee", warnings
    )
    entry = steering["openrouter/" + model["id"]]
    # Because live_tag has a live endpoint supporting reasoning_effort (tier 0),
    # provider_reasoning must put live_tag ahead of other/fp8 (tier 2).
    assert entry["provider_reasoning"]["order"][0] == live_tag
    # Now put live_tag as order[0] with sub_dup FIRST to verify strict quantization disambiguates.
    model["steering"]["provider"]["order"] = [live_tag, "other/fp8"]
    model["endpoints"] = [sub_dup, real_ep, other_ep]
    steering2 = bla.build_steering(
        catalog, bla.serialize_readable(card), "deadbee", warnings
    )
    assert steering2["openrouter/" + model["id"]]["provider_strict"][
        "quantizations"
    ] == ["fp8"]


def test_main_fails_loudly_on_corrupt_existing_prev_artifacts(tmp_path):
    catalog = _basic_catalog()
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(catalog))
    bad_prev = tmp_path / "prev-merged.json"
    bad_prev.write_text("<html>503</html>")
    with pytest.raises(RuntimeError, match="prev-merged is not valid JSON"):
        bla.main(
            [
                "--catalog",
                str(cat_path),
                "--output-dir",
                str(tmp_path / "out"),
                "--revision",
                "deadbee",
                "--upstream-status",
                "failed",
                "--prev-merged",
                str(bad_prev),
            ]
        )
    bad_status = tmp_path / "prev-status.json"
    bad_status.write_text("{corrupt")
    with pytest.raises(RuntimeError, match="prev-status is not valid JSON"):
        bla.main(
            [
                "--catalog",
                str(cat_path),
                "--output-dir",
                str(tmp_path / "out2"),
                "--revision",
                "deadbee",
                "--upstream-status",
                "failed",
                "--prev-status",
                str(bad_status),
            ]
        )
