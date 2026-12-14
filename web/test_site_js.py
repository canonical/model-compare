"""Node-backed tests for the site's app.js (web/site/app.js).

No npm toolchain: the test prepends the web/js_stubs.js shims to
app.js, appends a per-test driver, and evaluates it under node
(skipped when node is absent; GitHub's ubuntu runners ship node
preinstalled). The harness exists because app.js duplicates
model_compare.py's fmt_* helpers under a "keep them in sync" comment
and has regressed before -- parity is enforced here, and the pure
helpers (tooltip sentence construction, formatters, guards) get real
tests instead of code reading.

Limitation: the pure helpers, the built-element shape (endpointRow,
render on a stub tbody), the named render helpers that mutate captured
elements (renderFooter's revision/stamp flow), and the event wiring
(stubs record handlers per type; a driver fires clicks on the
view/consent buttons) are exercised; the fetch-driven flow is not: the
fetch stub rejects so init()'s render() never runs and querySelectorAll
returns []. The stubs cache one element per id, so a driver can read
back what a helper wrote through els or document.getElementById -- the
QUAL provenance tests read the tooltip the render loop assigned to
td.title the same way.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

WEB = Path(__file__).parent
SITE_DIR = WEB / "site"
SITE_HTML = WEB / "site" / "index.html"
SITE_CSS = WEB / "site" / "style.css"
SCRIPT_JS = WEB / "site" / "app.js"
PLUGIN_JS = WEB / "site" / "plugin.js"
STUBS_JS = WEB / "js_stubs.js"
PAGE_FILES = ("index.html", "plugin.html", "how-to-use.html", "faq.html")

sys.path.insert(0, str(WEB.parent))
import model_compare as mc  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node is not installed"
)

NODE_TIMEOUT = 30


def _run_node(scripts, expression: str):
    """Evaluate the stubs, the given scripts and an expression under node."""
    program = "\n".join(
        [STUBS_JS.read_text()]
        + [path.read_text() for path in scripts]
        + [
            f"var __out = ({expression});",
            "console.log(JSON.stringify(__out));",
        ]
    )
    return _run_program(program, expression)


def _run_program(program: str, expression: str):
    path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(program)
            path = fh.name
        proc = subprocess.run(
            ["node", path],
            capture_output=True,
            text=True,
            timeout=NODE_TIMEOUT,
        )
    finally:
        if path is not None:
            Path(path).unlink(missing_ok=True)
    if proc.returncode != 0:
        raise AssertionError(f"node driver failed:\n{proc.stderr}")
    lines = proc.stdout.strip().splitlines()
    try:
        return json.loads(lines[-1])
    except (json.JSONDecodeError, IndexError):
        raise AssertionError(
            f"node driver printed no JSON for expression {expression!r}: "
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
        ) from None


def run_js(expression: str):
    """Evaluate stubs + app.js + expression under node; return JSON."""
    return _run_node([SCRIPT_JS], expression)


def run_plugin_js(setup: str, expression: str):
    """Evaluate stubs + setup + plugin.js + expression under node."""
    program = "\n".join(
        [
            STUBS_JS.read_text(),
            setup,
            PLUGIN_JS.read_text(),
            f"var __out = ({expression});",
            "console.log(JSON.stringify(__out));",
        ]
    )
    return _run_program(program, expression)


# ---------------------------------------------------------------------------
# Harness sanity + Python parity (existing behaviour)


def test_harness_reaches_the_site_script():
    out = run_js(
        "{price: fmtPrice(0.1), context: fmtContext(1048576), age: fmtAge(null)}"
    )
    assert out == {"price": "0.100", "context": "1.05M", "age": "-"}


@pytest.mark.parametrize(
    "value",
    [0, 0.001, 0.014, 0.1, 0.27, 0.5, 1, 1.25, 9.99, 10.0, 27.5, 100, 1234.5678],
)
def test_fmtprice_matches_python(value):
    assert run_js(f"fmtPrice({value!r})") == mc.fmt_price(value)


@pytest.mark.parametrize("value", [0, 512, 1000, 163840, 1048576, 2000000])
def test_fmtcontext_matches_python(value):
    assert run_js(f"fmtContext({value!r})") == mc.fmt_context(value)


@pytest.mark.parametrize("value", [None, 0, 7, 59, 60, 90, 105, 320, 364, 365, 400])
def test_fmtage_matches_python(value):
    assert run_js(f"fmtAge({json.dumps(value)})") == mc.fmt_age(value)


# Exact binary ties: JS toFixed/Math.round round half-away-from-zero,
# Python f-strings round half-to-even. The CLI's fmt_* helpers are the
# reference, so the JS side must land on the even neighbour.
@pytest.mark.parametrize(
    "value,expected",
    [(10.25, "10.2"), (1.125, "1.12"), (100.5, "100")],
)
def test_fmtprice_tie_rounds_half_to_even(value, expected):
    assert run_js(f"fmtPrice({value!r})") == mc.fmt_price(value) == expected


@pytest.mark.parametrize("value,expected", [(2500, "2K"), (4500, "4K")])
def test_fmtcontext_tie_rounds_half_to_even(value, expected):
    assert run_js(f"fmtContext({value!r})") == mc.fmt_context(value) == expected


def test_fmtage_tie_rounds_half_to_even():
    assert run_js("fmtAge(58.5)") == mc.fmt_age(58.5) == "58d"


# Near-tie values must still round to the nearest neighbour, on both
# sides, and a decimal that merely looks like a tie ("0.15" at one
# digit) is not one: its exact double sits below the tie.
@pytest.mark.parametrize(
    "value,expected",
    [(10.2500001, "10.3"), (10.2499999, "10.2")],
)
def test_fmtprice_near_tie_rounds_to_nearest(value, expected):
    assert run_js(f"fmtPrice({value!r})") == mc.fmt_price(value) == expected


@pytest.mark.parametrize("value", [0.0005, 0.0025, 10.05])
def test_fmtprice_binary_near_ties_match_python(value):
    # These sit just above the nominal midpoint in binary64; Python rounds
    # them up, while the old 1e-9 tie window stepped them down.
    assert run_js(f"fmtPrice({value!r})") == mc.fmt_price(value)


def test_fmtprice_non_tie_decimal_matches_python():
    assert run_js("fmtPrice(0.15)") == mc.fmt_price(0.15) == "0.150"
    # The 1-digit path: pyFixed(0.15, 1) must be "0.1" like Python's
    # f"{0.15:.1f}" -- a naive scaling-based half-even implementation
    # would wrongly emit "0.2" here.
    assert run_js("pyFixed(0.15, 1)") == f"{0.15:.1f}" == "0.1"


# ---------------------------------------------------------------------------
# Site assembly: external assets, view toggle, cookie consent, verbadge


def test_wide_tables_have_a_scroll_wrapper():
    html = SITE_HTML.read_text()
    assert html.count('<div class="table-wrap">') == 2
    css = SITE_CSS.read_text()
    assert re.search(r"\.table-wrap\s*\{[^}]*overflow-x:\s*auto", css)


def test_expanded_table_rows_stay_thin_and_do_not_wrap():
    css = SITE_CSS.read_text()

    main_cells = re.search(
        r"#table th,\s*#table td,\s*#deals th,\s*#deals td\s*\{([^}]*)\}",
        css,
    ).group(1)
    assert re.search(r"white-space:\s*nowrap\s*;", main_cells)

    def rule_body(selector):
        return re.search(re.escape(selector) + r"\s*\{([^}]*)\}", css).group(1)

    outer_padding = re.search(
        r"padding:\s*([\d.]+)rem\s+([\d.]+)rem\s+([\d.]+)rem\s*;",
        rule_body("#table tr.endpoint-row > td"),
    )
    assert outer_padding is not None
    assert float(outer_padding.group(1)) < 0.4
    assert float(outer_padding.group(3)) < 0.4

    nested_cells = re.search(
        r"#table tr.endpoint-row table th,\s*"
        r"#table tr.endpoint-row table td\s*\{([^}]*)\}",
        css,
    ).group(1)
    assert re.search(r"padding:\s*0\.1rem\s+0\.4rem\s*;", nested_cells)
    assert "white-space" not in nested_cells

    for selector in ("#table .endpoint-note", "#table .detail-heading"):
        margin = re.search(r"margin:\s*([^;]+);", rule_body(selector))
        assert margin is not None
        values = re.findall(r"([\d.]+)rem", margin.group(1))
        assert values and all(float(value) <= 0.15 for value in values)


def test_site_references_the_external_assets():
    # The former inline CSS/JS blocks are external files now: the page
    # links them, and its CSP allows same-origin assets but no inline
    # code (the hand-marked JSON highlighting is markup, not script).
    html = SITE_HTML.read_text()
    assert '<link rel="stylesheet" href="style.css?v=0.8.0-12" />' in html
    assert '<script src="app.js?v=0.8.0-17" defer></script>' in html
    assert "style-src 'self'" in html
    assert "script-src 'self'" in html
    assert "unsafe-inline" not in html
    assert html.count("<style") == 0
    # every <script ...> carries a src: no inline script blocks remain
    assert re.search(r"<script(?![^>]*\bsrc=)", html) is None
    # CSP tripwires the tightened policy would silently block in
    # production while every behavioral test stays green:
    assert re.search(r"<[^>]*\son[a-z]+\s*=", html) is None  # inline handlers
    assert re.search(r"<[^>]*\sstyle\s*=", html) is None  # inline styles
    assert "javascript:" not in html
    css = SITE_CSS.read_text()
    assert "@import" not in css and "url(" not in css  # no external fetches
    assert SITE_CSS.is_file()
    script = SCRIPT_JS.read_text()
    assert "function init" in script
    assert "tierCellData" in script


def test_view_toggle_buttons_markup():
    html = SITE_HTML.read_text()
    tabs = re.search(r'<div class="tabs" id="tabs">.*?</div>', html, re.DOTALL).group(0)
    simple_btn = re.search(r'<button[^>]*id="view-simple"[^>]*>', tabs).group(0)
    expert_btn = re.search(r'<button[^>]*id="view-expert"[^>]*>', tabs).group(0)
    # Expert is the default view: only its button starts active.
    assert "active" not in simple_btn
    assert "active" in expert_btn
    # The view buttons carry no data-priority: the priority wiring keys
    # on that attribute and must not hijack the layout toggle.
    assert "data-priority" not in simple_btn
    assert "data-priority" not in expert_btn
    # Order on the line: priority group, centered stamp, view buttons.
    assert (
        tabs.index('data-priority="quality"')
        < tabs.index('id="generated-top"')
        < tabs.index('id="view-simple"')
    )


def test_priority_wiring_scoped_to_data_priority():
    # The view buttons live in #tabs too: the priority click wiring keys
    # on [data-priority] so clicking Simple/Expert cannot blank the
    # table by setting current to undefined.
    script = SCRIPT_JS.read_text()
    assert script.count('document.querySelectorAll("#tabs button[data-priority]")') == 2


def test_simple_view_headers():
    html = SITE_HTML.read_text()
    main_table = re.search(r'<table id="table">.*?</table>', html, re.DOTALL).group(0)
    # The four abbreviated expert headers gain unabbreviated simple
    # labels; the price columns keep their dollar units.
    for expert_label, simple_label in [
        ("QUAL", "QUALITY"),
        ("$IN/M", "IN $/M"),
        ("$OUT/M", "OUT $/M"),
        ("DISC", "DISCOUNT"),
    ]:
        assert f'<span class="lbl-expert">{expert_label}</span>' in main_table
        assert f'<span class="lbl-simple">{simple_label}</span>' in main_table


def test_simple_view_hidden_columns_and_header_tooltips():
    html = SITE_HTML.read_text()
    main_table = re.search(r'<table id="table">.*?</table>', html, re.DOTALL).group(0)
    ths = re.findall(r"<th.*?</th>", main_table, re.DOTALL)
    for col in ("DEPTH", "PREC", "TIER", "CTX", "SCORE", "TASK$"):
        th = next(
            (t for t in ths if re.search(r">\s*" + re.escape(col) + r"\s*<", t)),
            None,
        )
        assert th is not None, f"no <th> for {col}"
        assert "hide-simple" in th, f"{col} th missing hide-simple"
    # The column glossary moved into the header tooltips: every th carries
    # a title, and the former legend paragraphs are gone. The facts that
    # only the legends carried live in the tooltips now.
    for th in ths:
        assert "title=" in th, f"th without tooltip: {th[:60]}"
    flat_html = re.sub(r"\s+", " ", html)
    assert "Prices shown are what a long session pays" not in flat_html
    assert "Best-to-cheapest precision levels" not in flat_html
    qual_th = next(t for t in ths if re.search(r">\s*QUAL\s*<", t))
    qual_tip = re.sub(r"\s+", " ", qual_th)
    assert "best measured selectable depth" in qual_tip
    assert "drift notes" in qual_tip
    assert "- = not measured" in qual_tip
    depth_tip = re.sub(r"\s+", " ", next(t for t in ths if "DEPTH" in t))
    assert "#effort" in depth_tip
    assert "any selectable effort" in depth_tip
    tier_tip = re.sub(r"\s+", " ", next(t for t in ths if "TIER" in t))
    assert "long session pays more" in tier_tip
    assert "SCHED" in tier_tip
    prec_tip = re.sub(r"\s+", " ", next(t for t in ths if "PREC" in t))
    assert "FP32, BF16/FP16, FP8, FP6, INT8, FP4, INT4" in prec_tip
    task_tip = re.sub(r"\s+", " ", next(t for t in ths if "TASK$" in t))
    assert "not AA's benchmark $/task" in task_tip
    # One visible primer sentence keeps the tooltips discoverable; the
    # deals legend paragraph is gone with the main-table ones.
    assert "Hover any column header or dotted-underlined cell for details" in flat_html
    assert 'id="deals-legend"' not in html
    # ...and the script must not reference the removed node (a live-DOM
    # null deref the stubbed JS driver cannot catch).
    assert "deals-legend" not in SCRIPT_JS.read_text()


def test_opencode_headings_keep_version_text_drop_badge():
    # The OpenCode instructions moved to their own page; the headings keep
    # their exact text so the section is recognisable across the move.
    html = (SITE_DIR / "how-to-use.html").read_text()
    assert "verbadge" not in html
    assert '<h3 id="opencode-v1">OpenCode v1 — Launch flag, shell alias</h3>' in html
    assert '<h3 id="opencode-v2">OpenCode v2 — model-compare plugin</h3>' in html
    assert "use-opencode" not in SITE_HTML.read_text()


def test_cookie_dialog_markup():
    html = SITE_HTML.read_text()
    assert re.search(r'<div[^>]*id="cookie-dialog"[^>]*hidden', html)
    assert 'id="cookie-ok"' in html
    assert 'id="cookie-reject"' in html
    assert "deals are expanded" in html


def test_cookie_dialog_a11y_markup():
    # Focus is deliberately not trapped, so the dialog must not claim to be
    # modal; it can still take focus programmatically and is labelled.
    html = SITE_HTML.read_text()
    dialog = re.search(r'<div[^>]*id="cookie-dialog"[^>]*>', html, re.DOTALL).group(0)
    assert 'role="dialog"' in dialog
    assert 'aria-modal="true"' not in dialog
    assert "aria-label=" in dialog
    assert 'tabindex="-1"' in dialog
    simple = re.search(r'<button[^>]*id="view-simple"[^>]*>', html).group(0)
    expert = re.search(r'<button[^>]*id="view-expert"[^>]*>', html).group(0)
    assert 'aria-pressed="false"' in simple
    assert 'aria-pressed="true"' in expert


def test_top_stamp_reads_last_refresh():
    # "last refresh: date, time" -- the browser's locale formatting
    # prefixed with the label. The footer keeps its bare stamp.
    # Behavioral, not source-text: renderFooter drives both stamps.
    out = run_js(
        "(function () {"
        "  renderFooter({"
        "    generated_at: '2026-09-28T06:00:00Z',"
        "    source_revision: 'abc1234',"
        "  });"
        "  return {"
        "    top: document.getElementById('generated-top').textContent,"
        "    footer: document.getElementById('generated').textContent,"
        "  };"
        "})()"
    )
    assert out["top"].startswith("last refresh: ")
    assert out["footer"] in out["top"]


def test_view_toggles_reflect_aria_pressed():
    # applyView keeps aria-pressed in sync with the active view so the
    # toggle state is announced, not just styled.
    out = run_js(
        "(function () {"
        "  var simple = document.getElementById('view-simple');"
        "  var expert = document.getElementById('view-expert');"
        "  var before = {"
        "    simple: simple.getAttribute('aria-pressed'),"
        "    expert: expert.getAttribute('aria-pressed'),"
        "  };"
        "  document.getElementById('view-simple').dispatchEvent('click');"
        "  var afterSimple = {"
        "    simple: simple.getAttribute('aria-pressed'),"
        "    expert: expert.getAttribute('aria-pressed'),"
        "  };"
        "  document.getElementById('view-expert').dispatchEvent('click');"
        "  var afterExpert = {"
        "    simple: simple.getAttribute('aria-pressed'),"
        "    expert: expert.getAttribute('aria-pressed'),"
        "  };"
        "  return { before: before, afterSimple: afterSimple, afterExpert: afterExpert };"
        "})()"
    )
    assert out["before"] == {"simple": "false", "expert": "true"}
    assert out["afterSimple"] == {"simple": "true", "expert": "false"}
    assert out["afterExpert"] == {"simple": "false", "expert": "true"}


# ---------------------------------------------------------------------------
# TIER tooltip: below-threshold (base) prices


def test_tier_tooltip_appends_short_context_rate():
    out = run_js(
        "tierCellData({tier_note: '>272k', sched_note: null, sched_detail: null,"
        " base_input_usd_per_m: 0.1, base_output_usd_per_m: 0.5})"
    )
    assert out == {
        "text": ">272k",
        "hover": (
            "Charges a higher rate once the prompt exceeds 272k tokens;"
            " price shown: that long-context rate."
            " The short-context rate is $0.100 in / $0.500 out per 1M tokens."
        ),
    }


def test_tier_tooltip_without_base_prices_stays_short():
    out = run_js(
        "tierCellData({tier_note: '>272k', sched_note: null, sched_detail: null})"
    )
    assert out["hover"] == (
        "Charges a higher rate once the prompt exceeds 272k tokens;"
        " price shown: that long-context rate."
    )


def test_tier_tooltip_with_null_base_prices_stays_short():
    out = run_js(
        "tierCellData({tier_note: '>272k', sched_note: null, sched_detail: null,"
        " base_input_usd_per_m: null, base_output_usd_per_m: null})"
    )
    assert out["hover"] == (
        "Charges a higher rate once the prompt exceeds 272k tokens;"
        " price shown: that long-context rate."
    )


def test_sched_only_tooltip_gains_no_rate_sentence():
    out = run_js(
        "tierCellData({tier_note: null, sched_note: '-30%',"
        " sched_detail: '00:00-08:00 UTC daily',"
        " base_input_usd_per_m: 0.1, base_output_usd_per_m: 0.5})"
    )
    assert out == {
        "text": "-30%",
        "hover": (
            "Runs up to 30% cheaper during scheduled off-peak hours"
            " (00:00-08:00 UTC daily); price shown: the standard rate."
        ),
    }


def test_sched_marker_tooltip_gains_no_rate_sentence():
    out = run_js(
        "tierCellData({tier_note: null, sched_note: 'SCHED',"
        " sched_detail: null,"
        " base_input_usd_per_m: 0.1, base_output_usd_per_m: 0.5})"
    )
    assert out["hover"] == (
        "Price varies on a schedule by less than 1%; price shown: the standard rate."
    )


def test_mixed_row_joins_both_sentences_with_rate():
    out = run_js(
        "tierCellData({tier_note: '>100k', sched_note: '-30%',"
        " sched_detail: '01:00-05:00 UTC daily',"
        " base_input_usd_per_m: 0.2, base_output_usd_per_m: 2})"
    )
    assert out["hover"] == (
        "Charges a higher rate once the prompt exceeds 100k tokens;"
        " price shown: that long-context rate."
        " The short-context rate is $0.200 in / $2.00 out per 1M tokens."
        " Runs up to 30% cheaper during scheduled off-peak hours"
        " (01:00-05:00 UTC daily); price shown: the standard rate."
    )


def test_tier_tooltip_non_k_note_spells_tokens_plainly():
    out = run_js(
        "tierCellData({tier_note: '>500', sched_note: null, sched_detail: null})"
    )
    assert out == {
        "text": ">500",
        "hover": (
            "Charges a higher rate once the prompt exceeds 500 tokens;"
            " price shown: that long-context rate."
        ),
    }


# The rate sentence only rides along for finite, non-negative numbers:
# strings, NaN, Infinity, negatives and half-present pairs all drop it.
SHORT_TIER_HOVER = (
    "Charges a higher rate once the prompt exceeds 272k tokens;"
    " price shown: that long-context rate."
)


@pytest.mark.parametrize(
    "input_price,output_price",
    [
        ("'0.1'", "'0.5'"),  # numeric-looking strings
        ("NaN", "0.5"),  # NaN
        ("Infinity", "0.5"),  # positive infinity
        ("-0.5", "0.5"),  # negative
        ("0.1", "null"),  # half-present: output price missing
    ],
)
def test_tier_tooltip_rejects_invalid_base_prices(input_price, output_price):
    out = run_js(
        "tierCellData({tier_note: '>272k', sched_note: null, sched_detail: null,"
        f" base_input_usd_per_m: {input_price},"
        f" base_output_usd_per_m: {output_price}}})"
    )
    assert out["hover"] == SHORT_TIER_HOVER


def test_tier_tooltip_rejects_negative_output_price():
    out = run_js(
        "tierCellData({tier_note: '>272k', sched_note: null, sched_detail: null,"
        " base_input_usd_per_m: 0.1, base_output_usd_per_m: -0.5})"
    )
    assert out["hover"] == SHORT_TIER_HOVER


# ---------------------------------------------------------------------------
# Task 11: quantization badge (PREC), session cost (TASK$), endpoint disclosure
# ---------------------------------------------------------------------------

# Shared catalog entry used by the fmtCtxCaveat and endpointRows tests.
# provider-a's per-token prices (1.25e-6, 10e-6) scale to exactly the entry's
# per-1M pricing (1.25, 10.0), so it is the baseline endpoint.
CATALOG_ENTRY_JS = """
{
  id: 'test-model',
  pricing: { input_per_1m: 1.25, output_per_1m: 10.0 },
  annotations: { baseline_context_below_catalog: true },
  endpoints: [
    {
      provider_name: 'provider-a',
      quantization: 'fp8',
      pricing: { prompt: 1.25e-6, completion: 10e-6 },
      status: 'active',
      context_length: 163840,
      service_tier: 'standard'
    }
  ]
}
"""


def test_fmt_prec_formats_default_precision():
    assert run_js("fmtPrec({default_precision: 'fp8', risk_flag: false})") == "fp8"


def test_fmt_prec_formats_quoted_endpoint_precision():
    assert (
        run_js("fmtPrec({default_precision: 'fp4', baseline_precision: 'fp8'})")
        == "fp8"
    )
    assert (
        run_js("fmtPrec({default_precision: 'fp4', baseline_precision: null})") == "n/a"
    )


def test_fmt_prec_appends_risk_flag():
    assert run_js("fmtPrec({default_precision: 'fp8', risk_flag: true})") == "fp8!"


def test_fmt_prec_null_precision_is_na():
    assert run_js("fmtPrec({default_precision: null, risk_flag: false})") == "n/a"


def test_fmt_prec_null_precision_with_risk_flag():
    assert run_js("fmtPrec({default_precision: null, risk_flag: true})") == "n/a!"


def test_fmt_prec_treats_false_and_null_risk_flag_identically():
    # JS truthiness: both false and null are falsy, so neither adds the "!".
    # Documented here because data.json emits false for "no risk" and null
    # for "unknown" -- the badge does not distinguish them (see task 11 stub
    # reconciliation note).
    assert run_js("fmtPrec({default_precision: 'fp8', risk_flag: false})") == "fp8"
    assert run_js("fmtPrec({default_precision: 'fp8', risk_flag: null})") == "fp8"


def test_fmt_task_cost_formats_usd():
    assert run_js("fmtTaskCost(1.5)") == "$1.50"
    assert run_js("fmtTaskCost(0)") == "$0.00"


def test_fmt_task_cost_null_is_na():
    # data.json emits null when the session-cost dataset has no row for the
    # model this refresh -- the site must show the not-available marker, never
    # 0.00 and never blank-silent.
    assert run_js("fmtTaskCost(null)") == "—"


def test_fmt_task_cost_undefined_is_na():
    assert run_js("fmtTaskCost(undefined)") == "—"


def test_fmt_task_cost_non_finite_is_na():
    assert run_js("fmtTaskCost(NaN)") == "—"
    assert run_js("fmtTaskCost(Infinity)") == "—"


def test_fmt_task_cost_no_negative_guard():
    # Consistency with fmtPrice: no negative guard. A negative session cost
    # is a data bug that must surface, not hide.
    assert run_js("fmtTaskCost(-1.5)") == "$-1.50"


def test_fmt_quant_tooltip_verbatim():
    assert (
        run_js("fmtQuantTooltip({quant_note: 'Sub-default fp8'})") == "Sub-default fp8"
    )


def test_fmt_quant_tooltip_null():
    assert run_js("fmtQuantTooltip({quant_note: null})") is None


def test_fmt_quant_tooltip_missing():
    assert run_js("fmtQuantTooltip({})") is None


def test_fmt_ctx_caveat_active():
    out = run_js(f"fmtCtxCaveat({CATALOG_ENTRY_JS}, {{context_tokens: 1048576}})")
    assert out == "Ranked price from a 164K-token endpoint; model supports 1.05M."


def test_fmt_ctx_caveat_null_when_annotation_false():
    entry = CATALOG_ENTRY_JS.replace(
        "baseline_context_below_catalog: true", "baseline_context_below_catalog: false"
    )
    assert run_js(f"fmtCtxCaveat({entry}, {{context_tokens: 1048576}})") is None


def test_fmt_ctx_caveat_null_when_no_baseline():
    # Annotation flag is set but no endpoint matches the entry pricing, so
    # no baseline endpoint can be pinned and there is no context to cite --
    # the caveat is withheld rather than guessing.
    entry = CATALOG_ENTRY_JS.replace(
        "pricing: { prompt: 1.25e-6, completion: 10e-6 }",
        "pricing: { prompt: 9e-6, completion: 90e-6 }",
    )
    assert run_js(f"fmtCtxCaveat({entry}, {{context_tokens: 1048576}})") is None


def test_fmt_ctx_caveat_null_when_row_context_null():
    assert run_js(f"fmtCtxCaveat({CATALOG_ENTRY_JS}, {{context_tokens: null}})") is None


def test_endpoint_rows_null_pricing():
    entry = """
    {
      pricing: { input_per_1m: 1.0, output_per_1m: 10.0 },
      endpoints: [
        {
          provider_name: 'p',
          quantization: 'fp8',
          pricing: null,
          status: 'active',
          context_length: 1000,
          service_tier: 'standard'
        }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert out == [
        {
            "provider": "p",
            "badge": "fp8",
            "priceIn": "-",
            "priceOut": "-",
            "status": "active",
            "context": 1000,
            "tier": "standard",
            "isBaseline": False,
        }
    ]


def test_endpoint_rows_null_status_is_non_live():
    entry = """
    {
      pricing: { input_per_1m: 1.0, output_per_1m: 10.0 },
      endpoints: [
        {
          provider_name: 'p',
          quantization: 'fp8',
          pricing: { prompt: 1e-6, completion: 10e-6 },
          status: null,
          context_length: 1000,
          service_tier: 'standard'
        }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert out[0]["status"] == "non-live"


def test_endpoint_rows_live_status_zero_is_live():
    # The real catalog carries status as an INTEGER: 0 is live (the falsy
    # value a `|| "non-live"` guard would swallow). Regression pin: the
    # string fixtures above never exercised the live case.
    entry = """
    {
      pricing: { input_per_1m: 1.0, output_per_1m: 10.0 },
      endpoints: [
        {
          provider_name: 'p',
          quantization: 'fp8',
          pricing: { prompt: 1e-6, completion: 10e-6 },
          status: 0,
          context_length: 1000,
          service_tier: 'standard'
        },
        {
          provider_name: 'q',
          quantization: 'fp8',
          pricing: { prompt: 2e-6, completion: 20e-6 },
          status: -2,
          context_length: 1000,
          service_tier: 'standard'
        }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert out[0]["status"] == "live"
    assert out[1]["status"] == -2


def test_endpoint_rows_null_service_tier():
    entry = """
    {
      pricing: { input_per_1m: 1.0, output_per_1m: 10.0 },
      endpoints: [
        {
          provider_name: 'p',
          quantization: 'fp8',
          pricing: { prompt: 1e-6, completion: 10e-6 },
          status: 'active',
          context_length: 1000,
          service_tier: null
        }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert out[0]["tier"] == "-"


def test_endpoint_rows_null_quantization():
    entry = """
    {
      pricing: { input_per_1m: 1.0, output_per_1m: 10.0 },
      endpoints: [
        {
          provider_name: 'p',
          quantization: null,
          pricing: { prompt: 1e-6, completion: 10e-6 },
          status: 'active',
          context_length: 1000,
          service_tier: 'standard'
        }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert out[0]["badge"] == "unknown"


def test_endpoint_rows_identifies_baseline():
    entry = """
    {
      pricing: { input_per_1m: 1.25, output_per_1m: 10.0 },
      endpoints: [
        {
          provider_name: 'p1',
          quantization: 'fp8',
          pricing: { prompt: 1.25e-6, completion: 10e-6 },
          status: 'active',
          context_length: 1000,
          service_tier: 'standard'
        },
        {
          provider_name: 'p2',
          quantization: 'int8',
          pricing: { prompt: 2e-6, completion: 20e-6 },
          status: 'active',
          context_length: 1000,
          service_tier: 'standard'
        }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert out[0]["isBaseline"] is True
    assert out[1]["isBaseline"] is False


def test_endpoint_rows_ambiguous_baseline_marks_none():
    entry = """
    {
      pricing: { input_per_1m: 1.25, output_per_1m: 10.0 },
      endpoints: [
        {
          provider_name: 'p1',
          quantization: 'fp8',
          pricing: { prompt: 1.25e-6, completion: 10e-6 },
          status: 'active',
          context_length: 1000,
          service_tier: 'standard'
        },
        {
          provider_name: 'p2',
          quantization: 'int8',
          pricing: { prompt: 1.25e-6, completion: 10e-6 },
          status: 'active',
          context_length: 1000,
          service_tier: 'standard'
        }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert out[0]["isBaseline"] is False
    assert out[1]["isBaseline"] is False


def test_endpoint_rows_no_match_marks_none():
    entry = """
    {
      pricing: { input_per_1m: 1.25, output_per_1m: 10.0 },
      endpoints: [
        {
          provider_name: 'p1',
          quantization: 'fp8',
          pricing: { prompt: 9e-6, completion: 90e-6 },
          status: 'active',
          context_length: 1000,
          service_tier: 'standard'
        }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert out[0]["isBaseline"] is False


# ---------------------------------------------------------------------------
# Disclosure note (baseline ambiguity), artifact-level vs model-level text,
# and the MAIN_TABLE_COLS colSpan pin.


def test_baseline_note_null_for_single_baseline():
    # One endpoint matching the entry pricing: one baseline, no note.
    assert run_js(f"baselineNote({CATALOG_ENTRY_JS})") is None


def test_baseline_note_ambiguous():
    # Two endpoints at the same price: both match the pricing scalars, so
    # the "✓" would be a guess -- the note says so instead of silence.
    entry = CATALOG_ENTRY_JS.replace(
        "endpoints: [",
        """endpoints: [
    {
      provider_name: 'provider-a2',
      quantization: 'int8',
      pricing: { prompt: 1.25e-6, completion: 10e-6 },
      status: 'active',
      context_length: 163840,
      service_tier: 'standard'
    },""",
    )
    assert run_js(f"baselineNote({entry})") == "baseline endpoint ambiguous — no marker"


def test_baseline_note_no_match():
    # No endpoint matches: also ambiguous (the pricing scalars fail to pin
    # exactly one endpoint) -- the note covers the empty case too.
    entry = CATALOG_ENTRY_JS.replace(
        "pricing: { prompt: 1.25e-6, completion: 10e-6 }",
        "pricing: { prompt: 9e-6, completion: 90e-6 }",
    )
    assert run_js(f"baselineNote({entry})") == "baseline endpoint ambiguous — no marker"


def test_baseline_note_null_without_endpoints():
    # No endpoint list at all: nothing to mark, silence is honest.
    assert run_js("baselineNote(null)") is None
    assert run_js("baselineNote({})") is None
    assert run_js("baselineNote({endpoints: []})") is None


def test_endpoint_rows_baseline_from_steering_order():
    # Two standard endpoints at one price: the price rule is ambiguous,
    # steering.order[0] is not.
    entry = """
    {
      pricing: { input_per_1m: 2.0, output_per_1m: 10.0 },
      steering: { model: 'm', provider: { order: ['p/b'], ignore: ['p/a'] } },
      endpoints: [
        { provider_name: 'a', tag: 'p/a', quantization: 'fp8',
          pricing: { prompt: 2e-6, completion: 10e-6 }, status: 0,
          context_length: 1000, service_tier: 'standard' },
        { provider_name: 'b', tag: 'p/b', quantization: 'fp8',
          pricing: { prompt: 2e-6, completion: 10e-6 }, status: 0,
          context_length: 1000, service_tier: 'standard' }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert [r["isBaseline"] for r in out] == [False, True]
    assert run_js(f"baselineNote({entry})") is None


def test_endpoint_rows_without_steering_keeps_price_fallback():
    entry = CATALOG_ENTRY_JS.replace("annotations:", "steering: null,\n  annotations:")
    out = run_js(f"endpointRows({entry})")
    assert [r["isBaseline"] for r in out] == [True]


def test_main_table_colspans_pin_header_counts():
    # The disclosure row must span the visible main-table width in both
    # views. The counts are named constants pinned to the actual <th>
    # markup: MAIN_TABLE_COLS to the full count, SIMPLE_TABLE_COLS to the
    # count minus the hide-simple columns, so a column addition that
    # forgets the constants fails here instead of misaligning the table.
    html = SITE_HTML.read_text()
    main_table = re.search(r'<table id="table">.*?</table>', html, re.DOTALL).group(0)
    header_cols = len(re.findall(r"<th[\s>]", main_table))
    hidden_cols = len(re.findall(r"<th[^>]*class=\"[^\"]*hide-simple", main_table))
    script = SCRIPT_JS.read_text()
    assert f"var MAIN_TABLE_COLS = {header_cols};" in script
    assert f"var SIMPLE_TABLE_COLS = {header_cols - hidden_cols};" in script
    assert (
        'td.colSpan = view === "simple" ? SIMPLE_TABLE_COLS : MAIN_TABLE_COLS;'
        in script
    )


def test_endpoint_row_colspan_follows_view():
    # Behavior pin: the disclosure row spans 14 columns in expert view
    # and 8 in simple view (built-element shape, like the other DOM tests).
    expert = run_js(
        "(function () {"
        '  view = "expert";'
        "  var tr = endpointRow(null, false);"
        "  return tr.children[0].colSpan;"
        "})()"
    )
    assert expert == 14
    simple = run_js(
        "(function () {"
        '  view = "simple";'
        "  var tr = endpointRow(null, false);"
        "  return tr.children[0].colSpan;"
        "})()"
    )
    assert simple == 8


# One ranked row shaped exactly as data.json v3 provides it: every field
# render() touches is present, with tier/sched/quant annotations unset. The
# nested reasoning block is catalog-only (build_data drops it), so the row
# carries the two top-level effort fields and render() joins the block from
# catalogData.
SIMPLE_VIEW_ROW = {
    "model": "m/x",
    "opencode_model": "openrouter/m/x",
    "quality_index": 40.0,
    "quality_effort": None,
    "default_effort": None,
    "supported_efforts": [],
    "input_usd_per_m": 1.0,
    "output_usd_per_m": 2.0,
    "discount_pct": "10",
    "default_precision": "fp8",
    "risk_flag": False,
    "tier_note": None,
    "sched_note": None,
    "context_tokens": 1000,
    "age_days": 30,
    "score": 0.5,
    "session_cost_usd": 1.0,
    "quant_note": None,
}


def test_render_row_shapes_follow_view():
    # render() must drop exactly the six expert-only columns in simple
    # view: the row keeps 8 cells (rank, 7-day, model, quality, in, out,
    # discount, age) and the 8th visible cell is AGE, where the expert
    # row's 8th is PREC. render() clears the tbody, so the simple row is
    # again at index 0; the expert element is kept by reference.
    data_fix = {
        "priorities": {"balanced": [SIMPLE_VIEW_ROW]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        ' view = "expert"; render();'
        " var expertTr = els.tbody.children[0];"
        ' view = "simple"; render();'
        " var simpleTr = els.tbody.children[0];"
        " return {"
        "   expertCells: expertTr.children.length,"
        "   expertDepth: expertTr.children[3].textContent,"
        "   expertQuality: expertTr.children[4].textContent,"
        "   expertCell8: expertTr.children[8].textContent,"
        "   simpleCells: simpleTr.children.length,"
        "   simpleQuality: simpleTr.children[3].textContent,"
        "   simpleCell7: simpleTr.children[7].textContent"
        " };"
        "})()"
    )
    assert out == {
        "expertCells": 14,
        "expertDepth": "unknown",
        "expertQuality": "40.0",
        "expertCell8": "fp8",
        "simpleCells": 8,
        "simpleQuality": "40.0 · unknown",
        "simpleCell7": "30d",
    }


DEALS_ROW = {
    "model": "d/y",
    "sched_note": "-30%",
    "sched_detail": "00:00-08:00 UTC daily",
    "quality": 50.0,
    "quality_effort": "none",
    "input_per_1m": 0.5,
    "output_per_1m": 1.5,
    "context": 128000,
    "score": 0.7,
}


def test_render_deals_rows_are_view_independent():
    # The layout toggle switches the main table only: renderDeals must
    # emit the same 8 cells per row in both views, with the score last
    # (a view-conditional skip here would drop values under the wrong
    # headers, since the deals headers never hide). The stub hands out
    # a fresh element per getElementById call, so the test patches the
    # lookup to capture each tbody the function builds into.
    data_fix = {"priorities": {"balanced": []}, "schedules": [DEALS_ROW]}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " var captured = null;"
        " var realGet = document.getElementById;"
        " document.getElementById = function (id) {"
        "   var e = realGet(id);"
        '   if (id === "deals-tbody") captured = e;'
        "   return e;"
        " };"
        ' view = "expert"; renderDeals();'
        " var expertTr = captured.children[0];"
        " captured = null;"
        ' view = "simple"; renderDeals();'
        " var simpleTr = captured.children[0];"
        " document.getElementById = realGet;"
        " return {"
        "   expertCells: expertTr.children.length,"
        "   expertLast: expertTr.children[7].textContent,"
        "   simpleCells: simpleTr.children.length,"
        "   simpleLast: simpleTr.children[7].textContent"
        " };"
        "})()"
    )
    assert out == {
        "expertCells": 8,
        "expertLast": "0.700",
        "simpleCells": 8,
        "simpleLast": "0.700",
    }


def test_render_deals_promoted_quality_marks_unknown():
    row = dict(DEALS_ROW, quality=50.0, quality_effort=None)
    data_fix = {"priorities": {"balanced": []}, "schedules": [row]}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " var captured = null;"
        " var realGet = document.getElementById;"
        " document.getElementById = function (id) {"
        "   var e = realGet(id);"
        '   if (id === "deals-tbody") captured = e;'
        "   return e;"
        " };"
        " renderDeals();"
        " document.getElementById = realGet;"
        " return captured.children[0].children[3].textContent;"
        "})()"
    )
    assert out == "50.0 · unknown"


# ---------------------------------------------------------------------------
# QUAL provenance tooltip: per-source as_of, drift note, silent degradation

# The provenance fields data.json rows carry since the quality source
# reconciliation: the winner's source label, its as_of, the drift verdict
# against OpenRouter's check value and the check pair itself.
AA_PROVENANCE = {
    "quality_source": "aa",
    "quality_as_of": "2026-10-23T13:15:07Z",
    "quality_effort": "high",
    "quality_drift": False,
    "quality_or_index": 57.5,
    "quality_or_as_of": "20260915",
}


def test_quality_tooltip_names_source_and_as_of_per_source():
    # The tooltip names the metric, the source label and the as_of in the
    # CLI footer's per-source forms: live AA shows the time of day only
    # ("checked HH:MMZ" -- one fetch timestamp for the whole fetch, so the
    # date is today), catalog rows the full stamp, OpenRouter's YYYYMMDD
    # benchmark date the plain date. A date-only stamp renders as a plain
    # date for any source (catalog rows hydrated from OR rows carry the
    # same YYYYMMDD stamp) and never fabricates a time of day.
    assert (
        run_js(
            "qualityTooltip({quality_source: 'aa',"
            " quality_as_of: '2026-10-23T13:15:07Z', quality_effort: 'high',"
            " quality_drift: null,"
            " quality_or_index: null, quality_or_as_of: null})"
        )
        == "AA intelligence index - source: aa, checked 13:15Z, measured at high"
    )
    assert (
        run_js(
            "qualityTooltip({quality_source: 'catalog',"
            " quality_as_of: '2026-10-23T13:15:07Z', quality_effort: 'high',"
            " quality_drift: false,"
            " quality_or_index: 57.5, quality_or_as_of: '20260915'})"
        )
        == "AA intelligence index - source: catalog, as of 2026-10-23 13:15Z, measured at high"
    )
    assert (
        run_js(
            "qualityTooltip({quality_source: 'openrouter',"
            " quality_as_of: '20261017', quality_effort: 'none',"
            " quality_drift: null,"
            " quality_or_index: null, quality_or_as_of: null})"
        )
        == "AA intelligence index - source: openrouter, as of 2026-10-17, measured at none"
    )
    assert (
        run_js(
            "qualityTooltip({quality_source: 'catalog',"
            " quality_as_of: '20261017', quality_effort: 'high',"
            " quality_drift: null,"
            " quality_or_index: null, quality_or_as_of: null})"
        )
        == "AA intelligence index - source: catalog, as of 2026-10-17, measured at high"
    )
    # Delivery: the rendered QUAL cell carries the tooltip in both views
    # (the column stays visible in simple view as QUALITY). render() clears
    # the tbody, so the simple row is again at index 0; the movement td sits
    # at children[1], so
    # the expert QUAL cell is children[4] (DEPTH precedes it) and the
    # simple QUAL cell is children[3] (DEPTH is hidden).
    row = dict(SIMPLE_VIEW_ROW)
    row.update(AA_PROVENANCE)
    data_fix = {"priorities": {"balanced": [row]}, "schedules": []}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        ' view = "expert"; render();'
        " var expertTitle = els.tbody.children[0].children[4].title;"
        ' view = "simple"; render();'
        " var simpleTitle = els.tbody.children[0].children[3].title;"
        " return { expertTitle: expertTitle, simpleTitle: simpleTitle };"
        "})()"
    )
    assert out == {
        "expertTitle": "AA intelligence index - source: aa, checked 13:15Z, measured at high",
        "simpleTitle": "AA intelligence index - source: aa, checked 13:15Z, measured at high",
    }
    # Both QUAL column headers advertise the provenance hover (the cells'
    # own title is where the details live).
    html = SITE_HTML.read_text()
    assert (
        html.count(
            "AA intelligence index at the model's best measured selectable"
            " depth — hover a cell for its source, as-of date, recommended target, and drift notes"
        )
        == 1
    )
    assert (
        html.count(
            "AA intelligence index — hover a cell for its source and as-of"
            " date. Shown at the reasoning effort noted after the value; unknown"
            " = AA measured without an effort label (used in a default run)."
        )
        == 1
    )


def test_quality_tooltip_drift_appends_the_row_or_pair():
    # A drift row (quality_drift true) appends the disagreement note built
    # from the row's own OR pair: the check value at the table's
    # one-decimal quality form and the OR benchmark date as a plain date.
    assert run_js(
        "qualityTooltip({quality_source: 'catalog',"
        " quality_as_of: '2026-10-23T13:15:07Z', quality_effort: 'high',"
        " quality_drift: true,"
        " quality_or_index: 39.5, quality_or_as_of: '20261017'})"
    ) == (
        "AA intelligence index - source: catalog, as of 2026-10-23 13:15Z, "
        "measured at high; differs from OpenRouter snapshot (39.5, 2026-10-17)"
    )
    # false (agrees with OR) and null (the row IS the OR snapshot, or no
    # OR value exists) stay note-free.
    for verdict in ("false", "null"):
        out = run_js(
            "qualityTooltip({quality_source: 'aa',"
            f" quality_as_of: '2026-10-23T13:15:07Z', quality_effort: 'high',"
            f" quality_drift: {verdict},"
            " quality_or_index: 39.5, quality_or_as_of: '20261017'})"
        )
        assert "differs from OpenRouter snapshot" not in out
    # Delivery: the note rides on the rendered QUAL cell too.
    row = dict(SIMPLE_VIEW_ROW)
    row.update(AA_PROVENANCE)
    row["quality_drift"] = True
    row["quality_or_index"] = 39.5
    row["quality_or_as_of"] = "20261017"
    data_fix = {"priorities": {"balanced": [row]}, "schedules": []}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " render();"
        " return els.tbody.children[0].children[4].title;"
        "})()"
    )
    assert out == (
        "AA intelligence index - source: aa, checked 13:15Z, measured at high; "
        "differs from OpenRouter snapshot (39.5, 2026-10-17)"
    )


def test_quality_tooltip_missing_fields_degrade_silently():
    # The currently published data.json predates the provenance fields: a
    # row without them renders exactly as before -- no tooltip, no drift
    # note, no JS error -- in both tables. A known source without a usable
    # as_of keeps the source part and drops only the "as of" clause (the
    # CLI footer's own handling of an unusable stamp).
    assert "No AA quality measurement" in run_js("qualityTooltip({})")
    assert (
        run_js(
            "qualityTooltip({quality_source: 'openrouter', quality_as_of: null,"
            " quality_drift: null, quality_or_index: null,"
            " quality_or_as_of: null})"
        )
        == "AA intelligence index - source: openrouter"
    )
    # Main table: the pre-provenance row shape leaves the QUAL cell's
    # title empty (the column header's title is the only hint left). A
    # throw here would fail the driver before the assert.
    data_fix = {
        "priorities": {"balanced": [dict(SIMPLE_VIEW_ROW)]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " render();"
        " return els.tbody.children[0].children[4].title;"
        "})()"
    )
    assert "No AA quality measurement" in out
    # Deals table: same degradation. A schedules row without provenance
    # (an older data.json, or a row whose quality came without any) must
    # leave the cell bare.
    deals_fix = {"priorities": {"balanced": []}, "schedules": [dict(DEALS_ROW)]}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(deals_fix)};"
        " var captured = null;"
        " var realGet = document.getElementById;"
        " document.getElementById = function (id) {"
        "   var e = realGet(id);"
        '   if (id === "deals-tbody") captured = e;'
        "   return e;"
        " };"
        " renderDeals();"
        " document.getElementById = realGet;"
        " return captured.children[0].children[3].title;"
        "})()"
    )
    assert "No AA quality measurement" in out


def test_quality_tooltip_deals_row_with_provenance():
    # A deals row that carries provenance (the schedules pipeline threads
    # quality_source/quality_as_of through the catalog into data.json)
    # renders the same QUAL tooltip as the main table: source label and
    # the stamp in the CLI footer's per-source form.
    deal = dict(DEALS_ROW)
    deal.update(
        {
            "quality_source": "catalog",
            "quality_as_of": "20261017",
            "quality_effort": "high",
        }
    )
    deals_fix = {"priorities": {"balanced": []}, "schedules": [deal]}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(deals_fix)};"
        " var captured = null;"
        " var realGet = document.getElementById;"
        " document.getElementById = function (id) {"
        "   var e = realGet(id);"
        '   if (id === "deals-tbody") captured = e;'
        "   return e;"
        " };"
        " renderDeals();"
        " document.getElementById = realGet;"
        " return captured.children[0].children[3].title;"
        "})()"
    )
    assert out == (
        "AA intelligence index - source: catalog, as of 2026-10-17, measured at high"
    )


# ---------------------------------------------------------------------------
# Task 8: thinking depth — DEPTH column, depth rows/table, effort tooltips


def test_depth_rows_union_and_selectability():
    out = run_js(
        "depthRows({default_effort:'high', supported_efforts:['max','high','none'],"
        " reasoning:{depths:[{effort:'max',quality_index:56,cost_per_task_usd:5.46,as_of:'t1'}]}})"
    )
    assert [r["effort"] for r in out] == ["max", "high", "none"]
    assert out[0]["selectable"] is True
    assert out[1]["default"] is True
    assert out[2]["cost"] is None


def test_depth_rows_single_state_default_on_has_none_button():
    out = run_js(
        "depthRows({default_effort:'reasoning',quality_effort:'reasoning',"
        "supported_efforts:[],reasoning:{default_effort:'reasoning',"
        "supported_efforts:[],default_enabled:true,mandatory:false,"
        "depths:[{effort:'reasoning',index:60},{effort:'none',index:40}]}})"
    )
    by_effort = {row["effort"]: row for row in out}
    assert by_effort["none"]["selectable"] is True
    assert by_effort["reasoning"]["selectable"] is False


def test_depth_rows_ratio_and_selected_flag():
    out = run_js(
        "depthRows({quality_effort:'max', default_effort:'high',"
        " supported_efforts:['max','high'],"
        " reasoning:{depths:["
        "  {effort:'max',index:56.0,cost_per_task_usd:5.46},"
        "  {effort:'high',index:46.8,cost_per_task_usd:0.88}]}})"
    )
    assert [r["effort"] for r in out] == ["max", "high"]
    assert out[0]["selected"] is True
    assert out[1]["selected"] is False
    assert out[1]["default"] is True
    # 5.46 / 0.88: the ratio is against the default-depth record.
    assert round(out[0]["ratio"], 2) == 6.20
    assert round(out[1]["ratio"], 2) == 1.0


def test_fmt_effort_marks_default_and_missing():
    assert (
        run_js("fmtEffort({quality_effort:'high', default_effort:'high'})") == "high*"
    )
    assert run_js("fmtEffort({quality_effort:'max', default_effort:'high'})") == "max"
    assert run_js("fmtEffort({quality_effort:'high'})") == "high"
    assert run_js("fmtEffort({})") == "-"


def test_fmt_effort_promoted_row_is_unknown():
    assert run_js("fmtEffort({quality_index:27.8,quality_effort:null})") == "unknown"
    assert (
        run_js(
            "fmtEffort({quality_index:27.8,quality_effort:null,"
            "reasoning:{aa_unlabeled:{index:27.8}}})"
        )
        == "unknown"
    )


def test_quality_tooltip_deals_row_includes_effort():
    out = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'t1',quality_index:44.0,"
        "quality_effort:'high'})"
    )
    assert "high" in out


def test_quality_tooltip_non_comparable_or_snapshot_says_not_like_for_like():
    # A reasoning row's OR snapshot has no effort label: the reference is
    # shown, but never as a drift claim.
    out = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'t1',quality_index:46.8,"
        "quality_effort:'high',default_effort:'high',quality_drift:null,"
        "quality_or_index:56.0,quality_or_as_of:'20261017'})"
    )
    assert "not like-for-like" in out
    assert "reasoning effort is not reported" in out
    assert "differs from OpenRouter snapshot" not in out
    # A reasoning model at effort "none" is still not like-for-like: its OR
    # snapshot is measured at the reasoning state.
    out = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'t1',quality_index:45.1,"
        "quality_effort:'none',default_effort:'none',quality_drift:null,"
        "quality_or_index:39.5,quality_or_as_of:'20261017'})"
    )
    assert "not like-for-like" in out
    # A non-reasoning (none) snapshot is comparable: no note.
    out = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'t1',quality_index:46.8,"
        "quality_effort:'none',default_effort:'none',quality_drift:false,"
        "quality_or_index:46.8,quality_or_as_of:'20261017'})"
    )
    assert "not like-for-like" not in out
    # A Deals row carries only the provenance triple (no OR reference): the
    # effort tag renders and no drift claim is made.
    out = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'20261017',"
        "quality_index:44.0,quality_effort:'high'})"
    )
    assert "high" in out
    assert "not like-for-like" not in out


def test_depth_table_lists_union_marks_default_and_copies_variant():
    entry = """
    {
      id: 'a/m',
      quality_effort: 'high',
      reasoning: {
        default_effort: 'high',
        supported_efforts: ['max', 'high'],
        depths: [
          {effort: 'max', index: 56.0, cost_per_task_usd: 5.46, source: 'aa', as_of: 't1'},
          {effort: 'high', index: 46.8, cost_per_task_usd: 0.88, source: 'aa', as_of: 't1'}
        ]
      }
    }
    """
    out = run_js(
        "(function () {"
        f" var table = depthTable({entry});"
        " var rows = table.children[1].children;"
        " var copied = null;"
        " copyText = function (text) { copied = text; return Promise.resolve(true); };"
        " var select = rows[0].children[4];"
        " var button = select.children[0];"
        " button.dispatchEvent('click');"
        " return {"
        "   max: [rows[0].children[0].textContent, rows[0].children[1].textContent,"
        "         rows[0].children[2].textContent, rows[0].children[3].textContent],"
        "   high: [rows[1].children[0].textContent, rows[1].children[1].textContent,"
        "          rows[1].children[2].textContent, rows[1].children[3].textContent],"
        "   button: button.textContent,"
        "   copied: copied"
        " };"
        "})()"
    )
    assert out["max"] == ["max", "56.0", "5.46", "6.2x"]
    assert out["high"] == ["high*", "46.8", "0.88", "1.0x"]
    assert out["button"] == "#max"
    assert out["copied"] == "openrouter/a/m#max"


def test_depth_table_marks_measured_but_unsupported_effort():
    entry = """
    {
      id: 'a/m',
      quality_effort: 'high',
      reasoning: {
        default_effort: 'high',
        supported_efforts: ['high'],
        depths: [
          {effort: 'max', index: 56.0, cost_per_task_usd: 5.46, source: 'aa', as_of: 't1'}
        ]
      }
    }
    """
    out = run_js(
        "(function () {"
        f" var table = depthTable({entry});"
        " var rows = table.children[1].children;"
        " return {"
        "   maxText: rows[0].children[4].textContent,"
        "   maxButtons: rows[0].children[4].children.length,"
        "   highText: rows[1].children[4].children[0].textContent,"
        "   highButtons: rows[1].children[4].children.length"
        " };"
        "})()"
    )
    assert out == {
        "maxText": "not selectable",
        "maxButtons": 0,
        "highText": "#high",
        "highButtons": 1,
    }


def test_depth_table_sentinel_rows_have_no_copy_button():
    # Single-state "reasoning" and a non-reasoning model's "none" are bare
    # ids: no variant suffix exists to copy.
    reasoning_entry = """
    {
      id: 'a/r',
      quality_effort: 'reasoning',
      reasoning: {
        default_effort: 'reasoning',
        supported_efforts: [],
        depths: [
          {effort: 'reasoning', index: 40.0, cost_per_task_usd: 0.5, source: 'aa', as_of: 't1'}
        ]
      }
    }
    """
    plain_entry = """
    {
      id: 'a/p',
      quality_effort: 'none',
      reasoning: {
        default_effort: 'none',
        supported_efforts: [],
        default_enabled: null,
        mandatory: null,
        supports_max_tokens: null,
        depths: [
          {effort: 'none', index: 30.0, cost_per_task_usd: null, source: 'aa', as_of: 't1'}
        ]
      }
    }
    """
    out = run_js(
        "(function () {"
        f" var reasoningRows = depthTable({reasoning_entry}).children[1].children;"
        f" var plainRows = depthTable({plain_entry}).children[1].children;"
        " return {"
        "   reasoningText: reasoningRows[0].children[4].textContent,"
        "   reasoningButtons: reasoningRows[0].children[4].children.length,"
        "   plainText: plainRows[0].children[4].textContent,"
        "   plainButtons: plainRows[0].children[4].children.length"
        " };"
        "})()"
    )
    assert out == {
        "reasoningText": "-",
        "reasoningButtons": 0,
        "plainText": "-",
        "plainButtons": 0,
    }


def test_depth_detail_row_messages():
    assert (
        run_js("depthDetailRow(null, false).children[0].textContent")
        == "depth details unavailable - catalog fetch failed"
    )
    assert (
        run_js("depthDetailRow(null, true).children[0].textContent")
        == "no depth data for this model."
    )


def test_unlabeled_reference_note():
    assert (
        run_js("unlabeledCaveat({index: 27.8, cost_per_task_usd: 0.58})")
        == "AA measured this model without a reasoning-effort label; the "
        "score fills QUAL in a default run, so a selectable effort may "
        "score differently."
    )
    assert (
        run_js(
            "unlabeledCaveat({index: 27.8, cost_per_task_usd: null}, "
            "{preferred_effort: 'max'})"
        )
        == "AA measured this model without a reasoning-effort label; the "
        "score fills QUAL in a default run, and the recommended target is "
        "max (assumed; a selectable effort may score differently)."
    )
    assert run_js("unlabeledCaveat(null)") is None
    assert run_js("unlabeledRecord({reasoning: {aa_unlabeled: {index: 27.8}}})") == {
        "index": 27.8,
        "cost": None,
        "as_of": None,
    }


def test_quality_tooltip_explains_unlabeled_reference():
    assert (
        run_js(
            "qualityTooltip({reasoning: {aa_unlabeled: {index: 27.8, "
            "as_of: '2026-11-04T12:27:03+00:00'}}})"
        )
        == "AA measures this model at 27.8, checked 12:27Z, without a "
        "reasoning-effort label; this run pins an effort, so QUAL stays blank. "
        "Expand the row for the reference."
    )
    assert (
        run_js("qualityTooltip({reasoning: {aa_unlabeled: {index: 27.8}}})")
        == "AA measures this model at 27.8, without a reasoning-effort label; "
        "this run pins an effort, so QUAL stays blank. Expand the row for the "
        "reference."
    )


def test_depth_rows_recommended_and_selected_for_promoted_row():
    out = run_js(
        "depthRows({quality:27.8,quality_effort:null,default_effort:'high',"
        "preferred_effort:'max',effort_basis:'unlabeled',"
        "supported_efforts:['max','high'],"
        "reasoning:{preferred_effort:'max',effort_basis:'unlabeled',"
        "aa_unlabeled:{index:27.8}}})"
    )
    by_effort = {r["effort"]: r for r in out}
    assert by_effort["max"]["recommended"] is True
    assert by_effort["max"]["selected"] is False
    assert by_effort["high"]["recommended"] is False
    assert by_effort["unknown"]["selected"] is True
    assert by_effort["unknown"]["recommended"] is False


def test_depth_table_renders_recommended_class_and_arrow():
    entry = {
        "id": "z-ai/glm-5.3-flash",
        "quality": 27.8,
        "quality_effort": None,
        "reasoning": {
            "default_effort": "high",
            "supported_efforts": ["max", "high"],
            "preferred_effort": "max",
            "effort_basis": "unlabeled",
            "highest_supported": "max",
            "depths": [],
            "aa_unlabeled": {
                "index": 27.8,
                "cost_per_task_usd": 0.58,
                "source": "aa",
                "as_of": "t1",
            },
        },
    }
    out = run_js(
        "(function () {"
        f" var tbl = depthTable({json.dumps(entry)});"
        " var rows = tbl.children[1].children;"
        " return rows.map(function (tr) {"
        "   return {cls: tr.className, effort: tr.children[0].textContent};"
        " });"
        "})()"
    )
    assert out[0] == {"cls": "depth-recommended", "effort": "max →"}
    assert out[1] == {"cls": "", "effort": "high*"}
    assert out[2] == {"cls": "depth-selected", "effort": "unknown"}
    effort_tip = run_js(
        f"depthTable({json.dumps(entry)}).children[0].children[0].children[0].title"
    )
    assert "→ = recommended target" in effort_tip


def test_quality_tooltip_all_four_preferred_effort_states():
    # 1. Measured
    measured = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'t1',quality_index:50.0,"
        "quality_effort:'high',preferred_effort:'high',effort_basis:'measured'})"
    )
    assert measured.endswith(", measured at high")
    # 2. Promoted with target
    promoted_target = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'t1',quality_index:27.8,"
        "quality_effort:null,preferred_effort:'max',effort_basis:'unlabeled'})"
    )
    assert (
        "measured without an effort label; recommended target: max (assumed)"
        in promoted_target
    )
    # 3. Promoted with null target
    promoted_none = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'t1',quality_index:27.8,"
        "quality_effort:null,preferred_effort:null,effort_basis:null})"
    )
    assert (
        "measured without an effort label; no selectable effort to pin" in promoted_none
    )
    # 4. Old data without preferred_effort still degrades cleanly
    legacy_promoted = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'t1',quality_index:27.8,"
        "quality_effort:null})"
    )
    assert "measured without an effort label" in legacy_promoted
    assert "null" not in legacy_promoted


def test_depth_tooltip_promoted_record():
    assert (
        run_js(
            "depthTooltip({quality_index:27.8,quality_effort:null,"
            "preferred_effort:'max',effort_basis:'unlabeled'})"
        )
        == "This model's quality was measured without a reasoning-effort "
        "label, so QUAL uses that score in a default run; recommended target: "
        "max (assumed)."
    )
    assert (
        run_js("depthTooltip({quality_index:27.8,quality_effort:null})")
        == "This model's quality was measured without a reasoning-effort "
        "label, so QUAL uses that score in a default run; no selectable "
        "effort to pin."
    )


def test_depth_rows_marks_unlabeled_selected_when_promoted():
    out = run_js(
        "depthRows({quality:27.8,quality_effort:null,default_effort:'high',"
        "supported_efforts:['high'],reasoning:{aa_unlabeled:{index:27.8}}})"
    )
    assert out[-1]["selected"] is True
    assert out[-1]["selectable"] is False


def test_depth_rows_omitted_quality_stays_unselected():
    out = run_js("depthRows({reasoning:{aa_unlabeled:{index:27.8}}})")
    assert out[-1]["selected"] is False


def test_quality_tooltip_unknown_effort():
    text = run_js(
        "qualityTooltip({quality_source:'aa',quality_as_of:'t1',"
        "quality_index:27.8,quality_effort:null})"
    )
    assert "measured without an effort label" in text
    assert "a selectable effort may score differently" in text
    text = run_js(
        "qualityTooltip({quality_source:'openrouter',quality_as_of:'t1',"
        "quality_index:27.8,quality_effort:'none'})"
    )
    assert "measured without an effort label" not in text
    # A null effort on an OpenRouter row is fixture/legacy data, not an AA
    # unlabeled measurement: the source guard must still suppress the clause.
    text = run_js(
        "qualityTooltip({quality_source:'openrouter',quality_as_of:'t1',"
        "quality_index:27.8,quality_effort:null})"
    )
    assert "measured without an effort label" not in text


def test_depth_detail_row_shows_unlabeled_reference():
    entry = {
        "id": "z-ai/glm-5.3-flash",
        "reasoning": {
            "default_effort": "max",
            "supported_efforts": ["max", "high", "low"],
            "depths": [],
            "aa_unlabeled": {
                "index": 27.8,
                "cost_per_task_usd": 0.58,
                "source": "aa",
                "as_of": "t1",
            },
        },
    }
    out = run_js(
        "(function () {"
        f" var td = depthDetailRow({json.dumps(entry)}, true).children[0];"
        " var rows = td.children[1].children[1].children;"
        " var last = rows[rows.length - 1];"
        " return {"
        "   heading: td.children[0].textContent,"
        "   tableRows: rows.length,"
        "   lastClass: last.className,"
        "   lastCells: last.children.map(function (c) { return c.textContent; }),"
        "   caveatClass: td.children[2].className,"
        "   caveat: td.children[2].textContent"
        " };"
        "})()"
    )
    assert out == {
        "heading": "Depth",
        "tableRows": 4,
        "lastClass": "depth-unlabeled",
        "lastCells": ["unknown", "27.8", "0.58", "-", "not selectable"],
        "caveatClass": "endpoint-note",
        "caveat": "AA measured this model without a reasoning-effort label; "
        "the score fills QUAL in a default run, so a selectable effort may "
        "score differently.",
    }


def test_depth_detail_row_unlabeled_reference_replaces_no_data_line():
    entry = {
        "id": "acme/plain",
        "reasoning": {
            "default_effort": "none",
            "supported_efforts": [],
            "depths": [],
            "aa_unlabeled": {
                "index": 26.7,
                "cost_per_task_usd": None,
                "source": "aa",
                "as_of": "t1",
            },
        },
    }
    out = run_js(
        "(function () {"
        f" var td = depthDetailRow({json.dumps(entry)}, true).children[0];"
        " var rows = td.children[1].children[1].children;"
        " return {"
        "   children: td.children.length,"
        "   tableRows: rows.length,"
        "   rowCells: rows[0].children.map(function (c) { return c.textContent; }),"
        "   caveat: td.children[2].textContent"
        " };"
        "})()"
    )
    assert out == {
        "children": 3,
        "tableRows": 1,
        "rowCells": ["unknown", "26.7", "-", "-", "not selectable"],
        "caveat": "AA measured this model without a reasoning-effort label; "
        "the score fills QUAL in a default run, so a selectable effort may "
        "score differently.",
    }


def test_fmt_effort_and_depth_tooltip_for_unlabeled_aa():
    out = run_js(
        "(function () {"
        " var row = {reasoning: {aa_unlabeled: {index: 27.8}}};"
        " return {"
        "   effort: fmtEffort(row),"
        "   tip: depthTooltip(row),"
        "   rows: depthRows(row)"
        " };"
        "})()"
    )
    assert out["effort"] == "unknown"
    assert (
        out["tip"] == "AA measured this model without a reasoning-effort label; this "
        "run pins an effort, so QUAL stays blank. Expand the row for the "
        "reference."
    )
    assert out["rows"] == [
        {
            "effort": "unknown",
            "index": 27.8,
            "cost": None,
            "ratio": None,
            "selectable": False,
            "selected": False,
            "recommended": False,
            "default": False,
            "unlabeled": True,
        }
    ]


def test_render_unlabeled_row_expert_simple_and_degraded():
    row = dict(SIMPLE_VIEW_ROW)
    row.update({"quality_index": None, "quality_effort": None, "default_effort": "max"})
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_all": {"balanced": [row]},
        "schedules": [],
    }
    catalog_fix = {
        "models": [
            {
                "id": "m/x",
                "reasoning": {
                    "default_effort": "max",
                    "supported_efforts": ["max"],
                    "depths": [],
                    "aa_unlabeled": {
                        "index": 27.8,
                        "cost_per_task_usd": 0.58,
                        "source": "aa",
                        "as_of": "2026-11-20T09:24:16+00:00",
                    },
                },
            }
        ],
        "filtered": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        ' qualityView = "all";'
        " allCatalogData = null;"
        ' view = "expert"; render();'
        " var degExp = els.tbody.children[0];"
        " els.tbody.children = [];"
        ' view = "simple"; render();'
        " var degSim = els.tbody.children[0];"
        " els.tbody.children = [];"
        f" allCatalogData = {json.dumps(catalog_fix)};"
        ' view = "expert"; render();'
        " var exp = els.tbody.children[0];"
        " els.tbody.children = [];"
        ' view = "simple"; render();'
        " var sim = els.tbody.children[0];"
        " return {"
        "   degExpDepth: degExp.children[3].textContent,"
        "   degSimQual: degSim.children[3].textContent,"
        "   expDepth: exp.children[3].textContent,"
        "   expDepthClass: exp.children[3].className,"
        "   expDepthTip: exp.children[3].title,"
        "   expQual: exp.children[4].textContent,"
        "   expQualTip: exp.children[4].title,"
        "   simQual: sim.children[3].textContent,"
        "   simQualClass: sim.children[3].className"
        " };"
        "})()"
    )
    assert out["degExpDepth"] == "-"
    assert out["degSimQual"] == "-"
    assert out["expDepth"] == "unknown"
    assert out["expDepthClass"] == "na"
    assert "without a reasoning-effort label" in out["expDepthTip"]
    assert out["expQual"] == "-"
    assert "27.8" in out["expQualTip"]
    assert out["simQual"] == "- · unknown"
    assert out["simQualClass"] == "na"


def test_render_deals_joins_catalog_models_and_filtered_for_unlabeled():
    deal_model = dict(DEALS_ROW, model="m/cand-deal", quality=None)
    deal_filtered = dict(DEALS_ROW, model="m/filtered-deal", quality=None)
    deals_fix = {
        "priorities": {"balanced": []},
        "schedules": [deal_model, deal_filtered],
    }
    catalog_fix = {
        "models": [
            {
                "id": "m/cand-deal",
                "reasoning": {
                    "default_effort": "max",
                    "supported_efforts": [],
                    "depths": [],
                    "aa_unlabeled": {
                        "index": 29.1,
                        "cost_per_task_usd": 0.4,
                        "source": "aa",
                        "as_of": "2026-11-20T09:24:16+00:00",
                    },
                },
            }
        ],
        "filtered": [
            {
                "id": "m/filtered-deal",
                "name": "Filtered Deal",
                "reasons": ["not ZDR"],
                "reasoning": {
                    "default_effort": "high",
                    "supported_efforts": [],
                    "depths": [],
                    "aa_unlabeled": {
                        "index": 34.6,
                        "cost_per_task_usd": 0.7,
                        "source": "aa",
                        "as_of": "2026-11-20T09:24:16+00:00",
                    },
                },
            }
        ],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(deals_fix)};"
        " var dealsBody = document.getElementById('deals-tbody');"
        " catalogData = null;"
        " renderDeals();"
        " var degText = dealsBody.children[0].children[3].textContent;"
        " var degTip = dealsBody.children[0].children[3].title;"
        " dealsBody.children = [];"
        f" catalogData = {json.dumps(catalog_fix)};"
        " renderDeals();"
        " var r0 = dealsBody.children[0].children[3];"
        " var r1 = dealsBody.children[1].children[3];"
        " return {"
        "   degText: degText,"
        "   degTip: degTip,"
        "   r0Text: r0.textContent,"
        "   r0Class: r0.className,"
        "   r0Tip: r0.title,"
        "   r1Text: r1.textContent,"
        "   r1Class: r1.className,"
        "   r1Tip: r1.title"
        " };"
        "})()"
    )
    assert out["degText"] == "-"
    assert "No AA quality measurement" in out["degTip"]
    assert out["r0Text"] == "- · unknown"
    assert out["r0Class"] == "na"
    assert "29.1" in out["r0Tip"]
    assert out["r1Text"] == "- · unknown"
    assert out["r1Class"] == "na"
    assert "34.6" in out["r1Tip"]


def test_index_html_tooltips_and_style_css_muted_rules():
    html = re.sub(r"\s+", " ", SITE_HTML.read_text())
    main_tbl = re.search(r'<table id="table".*?</table>', html).group(0)
    ths = re.findall(r"<th.*?</th>", main_tbl)
    depth_th = next(t for t in ths if "DEPTH" in t)
    qual_th = next(t for t in ths if re.search(r">\s*QUAL\s*<", t))
    assert "#effort" in depth_th
    assert "any selectable effort" in depth_th
    assert "unknown =" in depth_th
    assert "used for QUAL in a default run" in depth_th
    assert "best measured selectable depth" in qual_th
    assert "drift notes" in qual_th
    assert "- = not measured" in qual_th
    assert "a value marked unknown" in qual_th
    assert "(not scored)" not in qual_th

    deals_tbl = re.search(r'<table id="deals".*?</table>', html).group(0)
    deals_qual_th = next(
        t
        for t in re.findall(r"<th.*?</th>", deals_tbl)
        if re.search(r">\s*QUAL\s*<", t)
    )
    assert "unknown = AA measured without an effort label" in deals_qual_th

    css = SITE_CSS.read_text()
    assert "#table .na" in css
    assert "#deals .na" in css
    assert ".depth-unlabeled" in css
    assert "var(--muted)" in css


def test_faq_explains_unlabeled_quality_is_scored_in_default_run():
    faq = re.sub(r"\s+", " ", (SITE_DIR / "faq.html").read_text())
    assert "still uses that score in a default run" in faq
    assert "does not affect the ranking" not in faq
    assert "no quality record" in faq
    assert "excluded by default" in faq


def test_render_expanded_row_shows_depth_before_endpoints():
    row = dict(SIMPLE_VIEW_ROW)
    row.update(
        {
            "quality_index": 46.8,
            "quality_source": "aa",
            "quality_as_of": "t1",
            "quality_effort": "high",
            "default_effort": "high",
            "supported_efforts": ["max", "high"],
        }
    )
    data_fix = {"priorities": {"balanced": [row]}, "schedules": []}
    catalog_fix = {
        "models": [
            {
                "id": "m/x",
                "reasoning": {
                    "default_effort": "high",
                    "supported_efforts": ["max", "high"],
                    "depths": [
                        {
                            "effort": "max",
                            "index": 56.0,
                            "cost_per_task_usd": 5.46,
                            "source": "aa",
                            "as_of": "t1",
                        }
                    ],
                },
            }
        ]
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        f" catalogData = {json.dumps(catalog_fix)};"
        " endpointExpanded['m/x'] = true;"
        " render();"
        " var kids = els.tbody.children;"
        " return {"
        "   depthClass: kids[1].className,"
        "   endpointClass: kids[2].className,"
        "   depthHeading: kids[1].children[0].children[0].textContent,"
        # The explanatory notes moved into header tooltips, so the table
        # directly follows the heading (children[1]) and nothing follows
        # the table.
        "   depthTableClass: kids[1].children[0].children[1].className,"
        "   depthChildren: kids[1].children[0].children.length,"
        "   aria: kids[0].getAttribute('aria-expanded')"
        " };"
        "})()"
    )
    assert out["depthClass"] == "endpoint-row depth-row"
    assert out["endpointClass"] == "endpoint-row"
    assert out["depthHeading"] == "Depth"
    assert out["depthTableClass"] == "depth-table"
    assert out["depthChildren"] == 2
    assert out["aria"] == "true"


def test_render_quality_cell_shows_one_quality_value_and_effort():
    row = dict(SIMPLE_VIEW_ROW)
    row.update(
        {
            "quality_index": 46.8,
            "quality_source": "aa",
            "quality_as_of": "t1",
            "quality_effort": "high",
            "default_effort": "high",
            "supported_efforts": ["max", "high"],
        }
    )
    data_fix = {"priorities": {"balanced": [row]}, "schedules": []}
    catalog_fix = {
        "models": [
            {
                "id": "m/x",
                "reasoning": {
                    "default_effort": "high",
                    "supported_efforts": ["max", "high"],
                    "depths": [
                        {
                            "effort": "max",
                            "index": 56.0,
                            "cost_per_task_usd": 5.46,
                            "source": "aa",
                            "as_of": "t1",
                        }
                    ],
                },
            }
        ]
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        f" catalogData = {json.dumps(catalog_fix)};"
        ' view = "expert"; render();'
        " var expert = els.tbody.children[0];"
        " var quality = expert.children[4];"
        ' view = "simple"; render();'
        " var simple = els.tbody.children[0];"
        " return {"
        "   depth: expert.children[3].textContent,"
        "   quality: quality.textContent,"
        "   qualityChildren: quality.children.length,"
        "   title: quality.title,"
        "   simpleQuality: simple.children[3].textContent"
        " };"
        "})()"
    )
    assert out["depth"] == "high*"
    assert out["quality"] == "46.8"
    assert out["qualityChildren"] == 0
    assert "measured at high" in out["title"]
    assert out["simpleQuality"] == "46.8 · high"


def test_render_deals_quality_cell_carries_effort_tag():
    deal = dict(DEALS_ROW)
    deal["quality_effort"] = "high"
    deal["quality_source"] = "aa"
    deal["quality_as_of"] = "t1"
    deals_fix = {"priorities": {"balanced": []}, "schedules": [deal]}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(deals_fix)};"
        " var captured = null;"
        " var realGet = document.getElementById;"
        " document.getElementById = function (id) {"
        "   var e = realGet(id);"
        '   if (id === "deals-tbody") captured = e;'
        "   return e;"
        " };"
        " renderDeals();"
        " document.getElementById = realGet;"
        " var quality = captured.children[0].children[3];"
        " return { text: quality.textContent, title: quality.title };"
        "})()"
    )
    assert out["text"] == "50.0 · high"
    assert "measured at high" in out["title"]


# ---------------------------------------------------------------------------
# Consent-first view cookie


def test_should_ask_for_consent_fresh_load():
    # No cookie, nothing rejected: the dialog must ask.
    assert run_js("shouldAskForConsent()") is True


def test_should_ask_for_consent_stored_consent():
    # A stored model-compare-view=simple cookie means consent was given:
    # no dialog.
    assert (
        run_js(
            '(function () { document.cookie = "model-compare-view=simple";'
            " return shouldAskForConsent(); })()"
        )
        is False
    )


def test_should_ask_for_consent_rejected_this_load():
    # Reject stores nothing but suppresses re-asking for this page load.
    assert (
        run_js(
            "(function () { consentRejected = true; return shouldAskForConsent(); })()"
        )
        is False
    )


def test_deals_table_immune_to_view_toggle():
    # The layout toggle switches the MAIN table only. The deals table
    # shares header markup with it (same QUAL/CTX th text), so a stray
    # copy of the view markers here rendered "QUAL QUALITY" in both
    # views and misaligned the deals columns in simple view.
    html = SITE_HTML.read_text()
    deals = re.search(r'<table id="deals"[^>]*>.*?</table>', html, re.DOTALL).group(0)
    assert "lbl-expert" not in deals
    assert "lbl-simple" not in deals
    assert "hide-simple" not in deals
    # The QUAL header carries the provenance hint like the main table's
    # (Task 6); CTX stays bare.
    ths = re.findall(r"<th.*?</th>", deals, re.DOTALL)
    qual_th = next(
        (t for t in ths if re.search(r">\s*QUAL\s*<", t)),
        None,
    )
    assert qual_th is not None, "no <th> for QUAL"
    assert "AA intelligence index" in qual_th
    assert "hover a cell for its source and as-of date" in qual_th
    assert "reasoning effort noted after the value" in qual_th
    assert '<th title="Context window in tokens">CTX</th>' in deals


@pytest.mark.parametrize(
    ("cookies", "expected"),
    [
        ({"model-compare-view": "expert", "model-compare-expanded": "10"},
         ["Show fewer", "Show more", 12, 5]),
        ({"model-compare-view": "simple", "model-compare-expanded": "01"},
         ["Show more", "Show fewer", 10, 6]),
        ({"model-compare-expanded": "11"}, ["Show more", "Show more", 10, 5]),
        ({"model-compare-view": "invalid", "model-compare-expanded": "11"},
         ["Show more", "Show more", 10, 5]),
        ({"model-compare-view": "expert", "model-compare-expanded": "bad"},
         ["Show more", "Show more", 10, 5]),
    ],
)
def test_table_expansion_restores_independent_states(cookies, expected):
    data_setup = f"""var row = {json.dumps(SIMPLE_VIEW_ROW)};
    data = {{priorities: {{balanced: Array(12).fill(row)}},
            schedules: Array(6).fill({{model: "m/x", input_per_1m: 1,
                                     output_per_1m: 2}})}};
    render();
    console.log(JSON.stringify([
      document.getElementById("expand-main").textContent,
      document.getElementById("expand-deals").textContent,
      els.tbody.children.length,
      document.getElementById("deals-tbody").children.length
    ]));"""
    setup = "\n".join(f"document.cookie = '{k}={v}';" for k, v in cookies.items())
    program = "\n".join([STUBS_JS.read_text(), setup, SCRIPT_JS.read_text(), data_setup])
    assert _run_program(program, data_setup) == expected


@pytest.mark.parametrize("decision", ["accept", "reject", "escape"])
def test_table_expansion_cookie_is_consent_first(decision):
    out = run_js(
        """(function (decision) {
          window.location.href = "https://canonical.github.io/model-compare/index.html";
          window.isSecureContext = true;
          var dialog = document.getElementById("cookie-dialog");
          dialog.hidden = true;
          var main = document.getElementById("expand-main");
          var deals = document.getElementById("expand-deals");
          main.dispatchEvent("click");
          var before = [dialog.hidden, document.cookie];
          if (decision === "escape") {
            dialog.dispatchEvent("keydown", {key: "Escape"});
          } else {
            document.getElementById(decision === "accept" ? "cookie-ok" : "cookie-reject")
              .dispatchEvent("click");
          }
          var after = readCookie("model-compare-expanded");
          deals.dispatchEvent("click");
          main.dispatchEvent("click");
          return {before: before, after: after, hidden: dialog.hidden,
                  flags: [mainExpanded, dealsExpanded],
                  writes: document.__cookieWrites};
        })(DECISION)""".replace("DECISION", json.dumps(decision))
    )
    assert out["before"] == [False, ""]
    assert out["hidden"] is True
    assert out["flags"] == [False, True]
    if decision == "accept":
        assert out["after"] == "10"
        assert out["writes"][-1] == (
            "model-compare-expanded=01; max-age=31536000; "
            "SameSite=Lax; path=/model-compare/; Secure"
        )
    else:
        assert out["after"] is None
        assert not out["writes"]


@pytest.mark.parametrize("control", ["layout", "retention"])
@pytest.mark.parametrize("decision", ["accept", "reject", "escape"])
def test_fresh_consent_does_not_restore_stale_table_expansion(control, decision):
    # The expansion cookie outlived the layout cookie. Seed the jar before
    # startup so the first render (and the reload below) follow the real path.
    scripts = [STUBS_JS.read_text(), SCRIPT_JS.read_text()]
    seed = 'document.cookie = "model-compare-expanded=11";'
    driver = r"""(function (control, decision) {
      var dialog = document.getElementById("cookie-dialog");
      dialog.hidden = true;
      if (control === "layout") {
        document.getElementById("view-simple").dispatchEvent("click");
      } else {
        data = {priorities_nonzdr: {balanced: [null]}};
        var toggle = document.getElementById("mode-all-input");
        toggle.checked = true;
        // The data only enables the real retention toggle; no row is rendered.
        render = function () {};
        toggle.dispatchEvent("change");
      }
      var before = [dialog.hidden, mainExpanded, dealsExpanded];
      if (decision === "escape") {
        dialog.dispatchEvent("keydown", {key: "Escape"});
      } else {
        document.getElementById(decision === "accept" ? "cookie-ok" : "cookie-reject")
          .dispatchEvent("click");
      }
      return {before: before, hidden: dialog.hidden,
              header: document.cookie, writes: document.__cookieWrites.slice(1)};
    })"""
    invocation = f"{driver}({json.dumps(control)}, {json.dumps(decision)})"
    out = _run_program(
        "\n".join([scripts[0], seed, scripts[1],
                   f"console.log(JSON.stringify({invocation}));"]),
        invocation,
    )
    assert out["before"] == [False, False, False]
    assert out["hidden"] is True
    if decision == "accept":
        assert "model-compare-expanded=00" in out["header"]
        assert any(write.startswith("model-compare-view=") for write in out["writes"])
    else:
        assert out["header"] == "model-compare-expanded=11"
        assert out["writes"] == []

    reload_setup = "\n".join(
        f"document.cookie = {json.dumps(cookie)};"
        for cookie in out["header"].split("; ")
    )
    assert _run_program(
        "\n".join([scripts[0], reload_setup, scripts[1],
                   "console.log(JSON.stringify([mainExpanded, dealsExpanded]));"]),
        "expansion after reload",
    ) == [False, False]


def test_view_cookie_round_trip():
    # writeViewCookie/clearViewCookie must agree on the cookie's
    # attributes (a write/delete disagreement silently breaks deletion
    # in a real browser), and clearing must restore the ask-again
    # contract: the full OK -> Expert -> Simple sequence re-asks.
    out = run_js(
        "(function () {"
        '  view = "simple";'
        "  writeViewCookie();"
        "  var afterWrite = { value: readCookie('model-compare-view'), header: document.cookie,"
        "    written: document.__cookieWrites[document.__cookieWrites.length - 1] };"
        '  document.cookie = "";'
        "  var afterClear = { value: readCookie('model-compare-view'), asks: shouldAskForConsent(),"
        "    header: document.cookie };"
        "  return { afterWrite: afterWrite, afterClear: afterClear };"
        "})()"
    )
    assert out["afterWrite"]["value"] == "simple"
    assert "model-compare-view=simple" in out["afterWrite"]["header"]
    assert "max-age=31536000" in out["afterWrite"]["written"]
    assert "SameSite=Lax" in out["afterWrite"]["written"]
    assert "path=/" in out["afterWrite"]["written"]
    assert out["afterClear"]["value"] is None
    assert out["afterClear"]["asks"] is True


def test_consent_wiring_ok_writes_cookie_only():
    # Click-level consent contract (the helpers alone do not prove the
    # wiring): firing the real buttons proves which handler is bound to
    # which element. Simple opens the dialog and stores nothing; only
    # the dialog's OK writes the cookie; Expert removes it; Reject
    # stores nothing and silences the dialog for this page load; a
    # stored-then-removed consent re-asks.
    out = run_js(
        "(function () {"
        "  var dlg = document.getElementById('cookie-dialog');"
        "  var simple = document.getElementById('view-simple');"
        "  var expert = document.getElementById('view-expert');"
        "  var ok = document.getElementById('cookie-ok');"
        "  var reject = document.getElementById('cookie-reject');"
        "  var state = function () {"
        "    return { dialogHidden: dlg.hidden,"
        "             cookie: readCookie('model-compare-view') };"
        "  };"
        "  expert.dispatchEvent('click');"
        "  var afterExpertFirst = state();"
        "  simple.dispatchEvent('click');"
        "  var afterSimple = state();"
        "  ok.dispatchEvent('click');"
        "  var afterOk = state();"
        "  var okHeader = document.cookie;"
        "  expert.dispatchEvent('click');"
        "  var afterExpert = state();"
        "  simple.dispatchEvent('click');"
        "  var reAsk = state();"
        "  reject.dispatchEvent('click');"
        "  var afterReject = state();"
        "  simple.dispatchEvent('click');"
        "  var afterRejectSimple = state();"
        "  return { afterExpertFirst: afterExpertFirst, afterSimple: afterSimple,"
        "    afterOk: afterOk, okHeader: okHeader, afterExpert: afterExpert,"
        "    reAsk: reAsk, afterReject: afterReject,"
        "    afterRejectSimple: afterRejectSimple };"
        "})()"
    )
    # Expert-first never opens the dialog (nothing to consent to).
    assert out["afterExpertFirst"] == {"dialogHidden": True, "cookie": None}
    # Simple asks; it must NOT write the cookie itself.
    assert out["afterSimple"] == {"dialogHidden": False, "cookie": None}
    # Only the dialog's OK stores consent and closes the dialog.
    assert out["afterOk"]["dialogHidden"] is True
    assert out["afterOk"]["cookie"] == "simple"
    assert "model-compare-view=simple" in out["okHeader"]
    # Expert persists the expert layout (and never re-opens the dialog).
    assert out["afterExpert"] == {"dialogHidden": True, "cookie": "expert"}
    # Consent exists, so Simple persists instead of re-asking.
    assert out["reAsk"] == {"dialogHidden": True, "cookie": "simple"}
    # Reject stores nothing new; the prior consent remains, and it only
    # silences the dialog for this page load.
    assert out["afterReject"] == {"dialogHidden": True, "cookie": "simple"}
    assert out["afterRejectSimple"] == {"dialogHidden": True, "cookie": "simple"}


def test_view_cookie_scoped_to_page_directory():
    # canonical.github.io hosts every project page on one origin, so the
    # preference cookie must be scoped to this page's directory and
    # carry a project-specific name: a sibling project's "view" cookie
    # (or a leaked path=/ cookie) must not reach readCookie.
    out = run_js(
        "(function () {"
        "  var real = window.location.href;"
        "  window.location.href ="
        "    'https://canonical.github.io/model-compare/index.html';"
        '  view = "simple";'
        "  writeViewCookie();"
        "  var header = document.__cookieWrites[document.__cookieWrites.length - 1];"
        "  var value = readCookie('model-compare-view');"
        '  document.cookie = "";'
        "  window.location.href = real;"
        "  return { header: header, value: value };"
        "})()"
    )
    assert out["value"] == "simple"
    assert "model-compare-view=simple" in out["header"]
    assert "path=/model-compare/" in out["header"]


def test_view_cookie_secure_only_in_secure_context():
    # Secure keeps the preference off plaintext transport on the https
    # deploy; it is added only where the browser reports a secure
    # context (localhost previews count; a plain-http LAN preview does
    # not, and the cookie must keep working there).
    out = run_js(
        "(function () {"
        '  view = "simple";'
        "  writeViewCookie();"
        "  var plain = document.__cookieWrites[document.__cookieWrites.length - 1];"
        '  document.cookie = "";'
        "  window.isSecureContext = true;"
        "  writeViewCookie();"
        "  var secure = document.__cookieWrites[document.__cookieWrites.length - 1];"
        '  document.cookie = "";'
        "  var secureClear = document.cookie;"
        "  delete window.isSecureContext;"
        "  return { plain: plain, secure: secure, secureClear: secureClear };"
        "})()"
    )
    assert "model-compare-view=simple" in out["plain"]
    assert "Secure" not in out["plain"]
    assert "model-compare-view=simple" in out["secure"]
    assert "; Secure" in out["secure"]
    assert "SameSite=Lax" in out["secure"]
    assert out["secureClear"] == ""


def test_cookie_dialog_focus_moves_on_show_and_back():
    # Keyboard/AT contract: showing the dialog moves focus into it
    # (it carries tabindex="-1"); OK, Reject and Escape all return
    # focus to the toggle that opened it.
    out = run_js(
        "(function () {"
        "  var dlg = document.getElementById('cookie-dialog');"
        "  var simple = document.getElementById('view-simple');"
        "  dlg.hidden = true;"
        "  simple.focus();"
        "  simple.dispatchEvent('click');"
        "  var onShow = document.activeElement === dlg;"
        "  document.getElementById('cookie-ok').dispatchEvent('click');"
        "  var onOk = document.activeElement === simple;"
        "  simple.focus();"
        "  simple.dispatchEvent('click');"
        "  document.getElementById('cookie-reject').dispatchEvent('click');"
        "  var onReject = document.activeElement === simple;"
        "  simple.focus();"
        "  simple.dispatchEvent('click');"
        "  dlg.dispatchEvent('keydown', { key: 'Escape' });"
        "  var onEscape = document.activeElement === simple;"
        "  return { onShow: onShow, onOk: onOk, onReject: onReject,"
        "    onEscape: onEscape };"
        "})()"
    )
    assert out == {"onShow": True, "onOk": True, "onReject": True, "onEscape": True}


def test_clicking_active_zdr_does_not_open_consent_dialog():
    out = run_js(
        "(function () {"
        "  var dlg = document.getElementById('cookie-dialog');"
        "  dlg.hidden = true;"
        "  mode = 'zdr';"
        "  setMode('zdr');"
        "  return { hidden: dlg.hidden, pending: pendingMode };"
        "})()"
    )
    assert out == {"hidden": True, "pending": None}


def test_cookie_dialog_close_clears_pending_mode():
    out = run_js(
        "(function () {"
        "  var dlg = document.getElementById('cookie-dialog');"
        "  dlg.hidden = false;"
        "  pendingMode = 'all';"
        "  closeConsentDialog();"
        "  return pendingMode;"
        "})()"
    )
    assert out is None


def test_cookie_dialog_is_not_declared_modal():
    # Focus is deliberately not trapped; aria-modal would claim otherwise.
    html = SITE_HTML.read_text()
    assert 'aria-modal="true"' not in html


def test_restored_all_mode_loads_nonzdr_catalog():
    out = run_js(
        "(function () {"
        "  data = { priorities_nonzdr: { balanced: [{ model: 'acme/a' }] } };"
        "  mode = 'all';"
        "  nonZdrState = 'idle';"
        "  var calls = 0;"
        "  var real = loadNonZdrCatalog;"
        "  loadNonZdrCatalog = function () { calls += 1; };"
        "  loadRestoredNonZdrMode();"
        "  loadNonZdrCatalog = real;"
        "  return calls;"
        "})()"
    )
    assert out == 1


def test_row_keyboard_toggle_restores_focus():
    out = run_js(
        "(function () {"
        "  data = { priorities: { balanced: [{"
        "    model: 'acme/a', quality_index: 50, input_usd_per_m: 1,"
        "    output_usd_per_m: 2, discount_pct: '--', prec: 'fp8',"
        "    context_tokens: 1000000, age_days: 1, score: 0.5,"
        "    zdr_status: 'strict' }] }, schedules: [] };"
        "  mode = 'zdr'; current = 'balanced';"
        "  render();"
        "  var tr = els.tbody.children[0];"
        "  tr.focus();"
        "  tr.dispatchEvent('keydown', { key: 'Enter', preventDefault: function () {} });"
        "  return document.activeElement && document.activeElement.dataset.model;"
        "})()"
    )
    assert out == "acme/a"


def test_footer_stamp_is_utc():
    out = run_js(
        "(function () {"
        "  renderFooter({ generated_at: '2026-09-28T06:00:00Z' });"
        "  return document.getElementById('generated-top').textContent;"
        "})()"
    )
    assert out.endswith(" UTC")
    assert "6:00" in out


def test_missing_entry_discloses_catalog_failure():
    out = run_js(
        "(function () {"
        "  data = { priorities: { balanced: [{"
        "    model: 'acme/a', quality_index: 50, input_usd_per_m: 1,"
        "    output_usd_per_m: 2, discount_pct: '--', prec: 'fp8',"
        "    context_tokens: 1000000, age_days: 1, score: 0.5,"
        "    zdr_status: 'strict' }] }, schedules: [] };"
        "  catalogData = null; catalogError = true; mode = 'zdr';"
        "  endpointExpanded = { 'acme/a': true };"
        "  render();"
        "  return els.tbody.children[1].children[0].textContent;"
        "})()"
    )
    assert out == "depth details unavailable - catalog fetch failed"


def test_missing_entry_while_catalog_loads_says_loading():
    out = run_js(
        "(function () {"
        "  data = { priorities: { balanced: [{"
        "    model: 'acme/a', quality_index: 50, input_usd_per_m: 1,"
        "    output_usd_per_m: 2, discount_pct: '--', prec: 'fp8',"
        "    context_tokens: 1000000, age_days: 1, score: 0.5,"
        "    zdr_status: 'strict' }] }, schedules: [] };"
        "  catalogData = null; catalogError = false; mode = 'zdr';"
        "  endpointExpanded = { 'acme/a': true };"
        "  render();"
        "  return els.tbody.children[1].children[0].textContent;"
        "})()"
    )
    assert out == "Loading provider detail…"


def test_stub_text_content_clears_children_and_cookie_jar_holds_two():
    out = run_js(
        "(function () {"
        "  var parent = document.createElement('div');"
        "  parent.appendChild(document.createElement('span'));"
        "  parent.textContent = 'x';"
        "  document.cookie = 'model-compare-view=simple; Max-Age=31536000; Path=/';"
        "  document.cookie = 'model-compare-mode=all; Max-Age=31536000; Path=/';"
        "  return { children: parent.children.length, cookie: document.cookie };"
        "})()"
    )
    assert out["children"] == 0
    assert "model-compare-view=simple" in out["cookie"]
    assert "model-compare-mode=all" in out["cookie"]


def test_consent_reentry_keeps_the_original_focus_trigger():
    out = run_js(
        "(function () {"
        "  var dlg = document.getElementById('cookie-dialog');"
        "  var simple = document.getElementById('view-simple');"
        "  dlg.hidden = true;"
        "  simple.focus();"
        "  simple.dispatchEvent('click');"
        "  var modeInput = document.getElementById('mode-all-input');"
        "  modeInput.checked = true;"
        "  modeInput.dispatchEvent('change');"
        "  document.getElementById('cookie-ok').dispatchEvent('click');"
        "  return document.activeElement === simple;"
        "})()"
    )
    assert out is True


def test_cookie_dialog_escape_dismisses_without_storing():
    # Escape is a dismissal, not a consent: nothing is stored and the
    # dialog is not re-opened by the suppression this page load.
    out = run_js(
        "(function () {"
        "  var dlg = document.getElementById('cookie-dialog');"
        "  var simple = document.getElementById('view-simple');"
        "  simple.dispatchEvent('click');"
        "  dlg.dispatchEvent('keydown', { key: 'Escape' });"
        "  var afterEscape = {"
        "    hidden: dlg.hidden,"
        "    cookie: readCookie('model-compare-view'),"
        "  };"
        "  simple.dispatchEvent('click');"
        "  var afterResimple = { hidden: dlg.hidden };"
        "  return { afterEscape: afterEscape, afterResimple: afterResimple };"
        "})()"
    )
    assert out["afterEscape"] == {"hidden": True, "cookie": None}
    assert out["afterResimple"] == {"hidden": True}


def test_should_ask_for_consent_reask_after_revoke():
    # The full OK -> Expert -> Simple sequence via the real cookie
    # helpers: consent written, then removed, then Simple clicked again
    # -- no consent is stored any more, so the dialog must ask again
    # (the once-per-page-load bug the mockup review caught). Reject, by
    # contrast, keeps suppressing until the next page load.
    assert (
        run_js(
            "(function () {"
            "  writeViewCookie();"
            '  document.cookie = "";'
            "  return shouldAskForConsent();"
            "})()"
        )
        is True
    )
    assert (
        run_js(
            "(function () {"
            "  writeViewCookie();"
            '  document.cookie = "";'
            "  consentRejected = true;"
            "  return shouldAskForConsent();"
            "})()"
        )
        is False
    )


def test_read_cookie_parses_header_shaped_string():
    out = run_js(
        '(function () { document.cookie = "a=1";'
        ' document.cookie = "model-compare-view=simple";'
        ' document.cookie = "b=2";'
        ' return { view: readCookie("model-compare-view"), missing: readCookie("nope") };'
        "})()"
    )
    assert out == {"view": "simple", "missing": None}
    # An empty cookie value carries no consent (and matches what a real
    # browser reports after the max-age=0 deletion): read as absent.
    out = run_js(
        '(function () { document.cookie = "model-compare-view=; max-age=0";'
        ' return readCookie("model-compare-view"); })()'
    )
    assert out is None


def test_endpoint_row_artifact_vs_model_level_text():
    # Artifact-level failure (catalog.json missing/failed) vs model-level
    # join miss: two distinct sentences, keyed on the catalogLoaded flag.
    artifact = run_js(
        "(function () {"
        "  var tr = endpointRow(null, false);"
        "  return { text: tr.children[0].textContent };"
        "})()"
    )
    assert artifact["text"] == ("endpoint details unavailable — catalog fetch failed")
    model = run_js(
        "(function () {"
        "  var tr = endpointRow(null, true);"
        "  return { text: tr.children[0].textContent };"
        "})()"
    )
    assert model["text"] == "No endpoint data for this model."


# ---------------------------------------------------------------------------
# Footer: the data.json stamps and source-revision link (renderFooter)


def test_render_footer_links_source_revision():
    out = run_js(
        "(function () {"
        # Start from the markup's initial hidden state: the assertion
        # must prove renderFooter UNHID the block, not that the stub
        # default already matched.
        "  document.getElementById('rev-block').hidden = true;"
        "  renderFooter({generated_at: '2026-09-28T06:00:00Z',"
        "                source_revision: 'abc1234'});"
        "  return {"
        "    text: document.getElementById('rev-link').textContent,"
        "    href: document.getElementById('rev-link').href,"
        "    hidden: document.getElementById('rev-block').hidden,"
        "  };"
        "})()"
    )
    assert out == {
        "text": "abc1234",
        "href": "https://github.com/canonical/model-compare/commit/abc1234",
        "hidden": False,
    }


def test_render_footer_hides_revision_block_without_source_revision():
    out = run_js(
        "(function () {"
        # The markup ships with rev-block hidden (the hidden attribute);
        # a document without source_revision must leave it hidden and
        # the link untouched: no dead href, no placeholder text swap.
        "  var block = document.getElementById('rev-block');"
        "  var link = document.getElementById('rev-link');"
        "  block.hidden = true;"
        "  renderFooter({generated_at: '2026-09-28T06:00:00Z'});"
        "  return {hidden: block.hidden, text: link.textContent,"
        "          hasHref: 'href' in link};"
        "})()"
    )
    assert out == {"hidden": True, "text": "", "hasHref": False}


def test_render_footer_stamps_generated_time():
    out = run_js(
        "(function () {"
        "  renderFooter({generated_at: '2026-09-28T06:00:00Z'});"
        "  return {"
        "    generated: document.getElementById('generated').textContent,"
        "    generatedTop: document.getElementById('generated-top').textContent,"
        "  };"
        "})()"
    )
    assert isinstance(out["generated"], str) and out["generated"]
    assert isinstance(out["generatedTop"], str) and out["generatedTop"]


# ---------------------------------------------------------------------------
# Site pages: background layers, tab bar, shared content rules


def test_background_layers_are_explicit():
    css = SITE_CSS.read_text()
    dark = re.search(r":root\s*\{([^}]*)\}", css).group(1)
    assert "--canvas: #181a1b;" in dark
    assert "--bg: #131516;" in dark
    assert "--heading: #f4f2ef;" in dark
    assert "--prose: #c4bfb6;" in dark
    assert "--code-bg: #23282b;" in dark
    assert "--code-fg: #f2f0ec;" in dark
    light = re.search(
        r"@media \(prefers-color-scheme: light\)\s*\{\s*:root\s*\{([^}]*)\}", css
    ).group(1)
    assert "--canvas: #f6f3ec;" in light
    assert "--bg: #f6f3ec;" in light
    assert "--heading: #22201c;" in light
    assert "--prose: #4a453e;" in light
    assert "--muted: #686056;" in light
    assert "--code-bg: #e9e4d8;" in light
    assert "--code-fg: #22201c;" in light
    assert re.search(r"html\s*\{[^}]*background:\s*var\(--canvas\)", css)


def test_sitenav_css():
    css = SITE_CSS.read_text()
    # Pure border geometry: .sitenav itself carries NO border-bottom and there
    # is no a.active::after eraser overlay (which mis-snaps at fractional DPI).
    nav = re.search(r"\.sitenav\s*\{([^}]*)\}", css).group(1)
    assert "align-items: stretch" in nav
    assert "gap: 0" in nav
    assert "border-bottom" not in nav
    nav_after = re.search(r"\.sitenav::after\s*\{([^}]*)\}", css).group(1)
    assert "flex: 1" in nav_after
    assert "border-bottom: 1px solid var(--tab-border)" in nav_after
    link = re.search(r"\.sitenav a\s*\{([^}]*)\}", css).group(1)
    assert "border: 1px solid var(--tab-border)" in link
    assert "border-radius: 8px 8px 0 0" in link
    assert "border-bottom: none" not in link
    assert re.search(r"\.sitenav a \+ a\s*\{[^}]*margin-left:\s*-1px", css)
    active = re.search(r"\.sitenav a\.active\s*\{([^}]*)\}", css).group(1)
    assert "background: var(--bg)" in active
    assert "border-bottom: none" in active
    assert ".sitenav a.active::after" not in css
    assert "@media (max-width: 48rem)" in css
    mobile = css[css.index("@media (max-width: 48rem)") :][:450]
    assert "flex-wrap: wrap" in mobile
    assert "content: none" in mobile


def test_shared_content_rules_for_the_new_pages():
    css = SITE_CSS.read_text()
    assert "#use-opencode" not in css
    assert ".copybuttons" not in css
    assert "#alias-hint" not in css
    # Inline code gets a neutral rounded chip; pre code resets it.
    code_rule = re.search(r"(^|\n)\s*code\s*\{([^}]*)\}", css).group(2)
    assert "background: var(--code-bg)" in code_rule
    assert "color: var(--code-fg)" in code_rule
    assert "border-radius: 4px" in code_rule
    pre_code = re.search(r"pre code\s*\{([^}]*)\}", css).group(1)
    assert "background: none" in pre_code
    assert re.search(r"(^|\n)\s*h3\s*\{[^}]*font-size:\s*1\.08rem", css)
    assert re.search(r"\.intro\s*\{[^}]*color:\s*var\(--muted\)", css)
    assert re.search(r"\.prose\s*\{[^}]*max-width:\s*56rem", css)
    assert re.search(r"\.prose p:not\(\.hint\)\s*\{[^}]*color:\s*var\(--prose\)", css)
    assert re.search(r"\.prose ul\s*\{[^}]*color:\s*var\(--prose\)", css)
    body_rule = re.search(r"(^|\n)\s*body\s*\{([^}]*)\}", css).group(2)
    assert "padding: 0.5rem clamp(1rem, 2vw, 2rem) 2rem;" in body_rule
    assert re.search(r"\.faq-item \+ \.faq-item\s*\{[^}]*border-top:", css)
    assert re.search(r"\.info\s*\{[^}]*border-collapse:\s*collapse", css)
    assert re.search(r"\.thumbs\s*\{[^}]*display:\s*grid", css)
    assert re.search(r"dialog\.lightbox\s*\{[^}]*padding:\s*0;", css)
    assert re.search(
        r"dialog\.lightbox \.lightbox-body\s*\{[^}]*padding:\s*0\.9rem", css
    )
    assert re.search(r"dialog\.lightbox img\s*\{[^}]*max-height:", css)
    assert re.search(r"\.sitenav a:focus-visible\s*\{[^}]*z-index:\s*1", css)
    assert re.search(
        r"footer\s*\{[^}]*border-top:\s*1px solid var\(--row-border\)", css
    )


# ---------------------------------------------------------------------------
# Scripts: self-contained app.js on Picks, lightbox plugin.js on Plugin


def test_app_js_is_self_contained_without_removed_scripts():
    assert not (SITE_DIR / "copy.js").exists()
    assert not (SITE_DIR / "how-to-use.js").exists()
    landing = SCRIPT_JS.read_text()
    for name in ("copyText", "legacyCopy", "flash", "wireCopy"):
        assert f"function {name}(" in landing
    for name in ("topModel", "BEST_URL", "OPENCODE_PREFIX", "CURL_COMMAND"):
        assert name not in landing


_PLUGIN_SETUP = """
var thumbImg = stubElement();
thumbImg.alt = "The picks dialog";
var thumbLink = stubElement();
thumbLink.href = "picks-dialog.png";
thumbLink.dataset = {caption: "alt+m — current picks"};
thumbLink.querySelector = function (sel) { return sel === "img" ? thumbImg : null; };
document.querySelectorAll = function (sel) {
  return sel === ".shot-link" ? [thumbLink] : [];
};
"""


def test_plugin_lightbox_opens_on_plain_click_and_closes():
    out = run_plugin_js(
        _PLUGIN_SETUP,
        "(function () {"
        "  var prevented = false;"
        "  thumbLink.dispatchEvent('click', {"
        "    button: 0,"
        "    preventDefault: function () { prevented = true; }"
        "  });"
        "  var dlg = document.getElementById('lightbox');"
        "  var opened = dlg.open;"
        "  var src = document.getElementById('lightbox-img').src;"
        "  var alt = document.getElementById('lightbox-img').alt;"
        "  var cap = document.getElementById('lightbox-cap').textContent;"
        "  document.getElementById('lightbox-close').dispatchEvent('click');"
        "  return {prevented: prevented, opened: opened, closed: !dlg.open,"
        "          src: src, alt: alt, cap: cap};"
        "})()",
    )
    assert out == {
        "prevented": True,
        "opened": True,
        "closed": True,
        "src": "picks-dialog.png",
        "alt": "The picks dialog",
        "cap": "alt+m — current picks",
    }


def test_plugin_lightbox_ignores_modified_clicks_and_closes_on_backdrop():
    out = run_plugin_js(
        _PLUGIN_SETUP,
        "(function () {"
        "  var prevented = false;"
        "  thumbLink.dispatchEvent('click', {"
        "    button: 0, ctrlKey: true,"
        "    preventDefault: function () { prevented = true; }"
        "  });"
        "  var dlg = document.getElementById('lightbox');"
        "  var afterCtrl = dlg.open;"
        "  thumbLink.dispatchEvent('click', {button: 0});"
        "  thumbLink.dispatchEvent('click', {button: 0});"
        "  dlg.dispatchEvent('click', {target: document.getElementById('lightbox-img')});"
        "  var afterInnerClick = dlg.open;"
        "  dlg.dispatchEvent('click', {target: dlg});"
        "  return {prevented: prevented, afterCtrl: afterCtrl,"
        "          afterInnerClick: afterInnerClick, afterBackdrop: dlg.open};"
        "})()",
    )
    assert out == {
        "prevented": False,
        "afterCtrl": False,
        "afterInnerClick": True,
        "afterBackdrop": False,
    }


# ---------------------------------------------------------------------------
# Every page: tight CSP, relative paths, only the scripts it needs


def test_every_page_has_the_tight_csp():
    for name in PAGE_FILES:
        html = (SITE_DIR / name).read_text()
        assert '<link rel="stylesheet" href="style.css?v=0.8.0-12" />' in html, name
        assert "Content-Security-Policy" in html, name
        assert "default-src 'none'" in html, name
        assert "unsafe-inline" not in html, name
        assert html.count("<style") == 0, name
        # every <script> carries a src: no inline script blocks
        assert re.search(r"<script(?![^>]*\bsrc=)", html) is None, name
        # CSP tripwires: inline handlers and inline styles
        assert re.search(r"<[^>]*\son[a-z]+\s*=", html) is None, name
        assert re.search(r"<[^>]*\sstyle\s*=", html) is None, name
        assert "javascript:" not in html, name
        # relative paths only: the pages must work from any directory
        assert re.search(r'(?:href|src)="/', html) is None, name
        # empty src="" / href="" causes browsers to re-fetch the document URL
        assert re.search(r'(?:href|src)=""', html) is None, name


def test_pages_load_only_the_scripts_they_need():
    index = (SITE_DIR / "index.html").read_text()
    assert '<script src="app.js?v=0.8.0-17" defer></script>' in index
    assert "copy.js" not in index
    assert "Weekly highlights" in index
    assert "<h3>News from OpenRouter</h3>" in index
    plugin = (SITE_DIR / "plugin.html").read_text()
    assert '<script src="plugin.js?v=0.8.0-11" defer></script>' in plugin
    for name in ("how-to-use.html", "faq.html"):
        assert "<script" not in (SITE_DIR / name).read_text(), name


# ---------------------------------------------------------------------------
# Retention view: rows, badges, movement, loader (Task 7)
# ---------------------------------------------------------------------------

MODE_ROW = dict(
    SIMPLE_VIEW_ROW,
    zdr_status="strict",
)


def test_rows_for_filters_ranked_and_all():
    expr = """
    (function () {
      data = {
        priorities: {
          balanced: [
            {id: "ranked", quality_index: 50},
            {id: "unscored", quality_index: null},
            {id: "missing"}
          ]
        },
        priorities_all: {
          balanced: [
            {id: "ranked", quality_index: 50},
            {id: "unscored", quality_index: null},
            {id: "missing"}
          ]
        }
      };
      mode = "zdr";
      qualityView = "ranked";
      var ranked = rowsFor("balanced").map(function (row) { return row.id; });
      qualityView = "all";
      var all = rowsFor("balanced").map(function (row) { return row.id; });
      return {
        ranked: ranked,
        all: all,
        available: qualityAllAvailable()
      };
    })()
    """
    assert _run_node([SCRIPT_JS], expr) == {
        "ranked": ["ranked", "missing"],
        "all": ["ranked", "unscored", "missing"],
        "available": True,
    }


def test_rows_for_uses_the_additive_all_block():
    expr = """
    (function () {
      data = {
        priorities: {balanced: [{id: "ranked", quality_index: 50}]},
        priorities_all: {
          balanced: [
            {id: "ranked", quality_index: 50},
            {id: "unscored", quality_index: null}
          ]
        }
      };
      mode = "zdr";
      qualityView = "all";
      return rowsFor("balanced").map(function (row) { return row.id; });
    })()
    """
    assert _run_node([SCRIPT_JS], expr) == ["ranked", "unscored"]


def test_quality_all_uses_the_nonzdr_all_block():
    expr = """
    (function () {
      data = {
        priorities_all: {balanced: [{id: "zdr", quality_index: 50}]},
        priorities_nonzdr_all: {balanced: [{id: "nonzdr", quality_index: null}]}
      };
      mode = "all";
      qualityView = "all";
      return rowsFor("balanced").map(function (row) { return row.id; });
    })()
    """
    assert _run_node([SCRIPT_JS], expr) == ["nonzdr"]


def test_all_view_blanks_the_seven_day_movement():
    row = dict(SIMPLE_VIEW_ROW)
    row.update({"quality_index": None, "quality_effort": None})
    data_fix = {
        "generated_at": "2026-12-06T00:00:00Z",
        "priorities": {"balanced": []},
        "priorities_all": {"balanced": [row]},
        "schedules": [],
    }
    history_fix = {
        "snapshots": {
            "2026-11-29": {"tabs": {"balanced": [{"id": row["model"], "rank": 1}]}}
        }
    }
    expr = (
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        f" historyData = {json.dumps(history_fix)};"
        ' mode = "zdr";'
        ' qualityView = "all";'
        ' current = "balanced";'
        " render();"
        " return els.tbody.children[0].children[1].textContent;"
        "})()"
    )
    assert _run_node([SCRIPT_JS], expr) == ""


def test_all_detail_does_not_use_a_ranked_filtered_stub():
    expr = """
    (function () {
      data = {priorities_all: {balanced: [{model: "m/x"}]}};
      catalogData = {
        models: [],
        filtered: [{id: "m/x", name: "stub", reasons: ["no quality"]}]
      };
      allCatalogData = null;
      mode = "zdr";
      qualityView = "all";
      var before = findCatalogEntry("m/x");
      allCatalogData = {models: [{id: "m/x", name: "real"}], filtered: []};
      var after = findCatalogEntry("m/x");
      return {before: before === null, after: after && after.name};
    })()
    """
    assert _run_node([SCRIPT_JS], expr) == {"before": True, "after": "real"}


def test_all_failure_notice_clears_when_leaving_the_view():
    expr = """
    (function () {
      data = {priorities_all: {balanced: [{model: "m/x"}]}};
      mode = "zdr";
      qualityView = "all";
      allState.zdr = "failed";
      renderStatus();
      var failed = els.status.textContent;
      setQualityView("ranked");
      var cleared = els.status.hidden;
      return {failed: failed, cleared: cleared};
    })()
    """
    out = _run_node([SCRIPT_JS], expr)
    assert "catalog-unscored fetch failed" in out["failed"]
    assert out["cleared"] is True


def test_empty_all_priority_shows_a_message():
    row = dict(SIMPLE_VIEW_ROW)
    row.update({"quality_index": None, "quality_effort": None})
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_all": {"balanced": [row], "quality": []},
        "schedules": [],
    }
    expr = (
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        ' mode = "zdr";'
        ' qualityView = "all";'
        ' current = "quality";'
        " render();"
        " return els.tbody.children[0].children[0].textContent;"
        "})()"
    )
    assert "No models for this view." in _run_node([SCRIPT_JS], expr)


def test_quality_all_is_visible_when_the_all_block_has_an_unscored_row():
    expr = """
    (function () {
      data = {
        priorities_all: {
          balanced: [
            {id: "ranked", quality_index: 50},
            {id: "unscored", quality_index: null}
          ]
        }
      };
      mode = "zdr";
      qualityView = "ranked";
      applyQuality();
      return {
        available: qualityAllAvailable(),
        hidden: document.getElementById("quality-switch").hidden
      };
    })()
    """
    assert _run_node([SCRIPT_JS], expr) == {"available": True, "hidden": False}


def test_quality_all_hides_when_the_all_block_is_absent():
    expr = """
    (function () {
      data = {priorities: {balanced: [{id: "ranked", quality_index: 50}]}};
      mode = "zdr";
      qualityView = "ranked";
      applyQuality();
      return {
        available: qualityAllAvailable(),
        hidden: document.getElementById("quality-switch").hidden
      };
    })()
    """
    assert _run_node([SCRIPT_JS], expr) == {"available": False, "hidden": True}


def test_quality_all_hides_when_the_all_block_has_only_scored_rows():
    expr = """
    (function () {
      data = {
        priorities_all: {balanced: [{id: "ranked", quality_index: 50}]}
      };
      mode = "zdr";
      qualityView = "ranked";
      applyQuality();
      return {
        available: qualityAllAvailable(),
        hidden: document.getElementById("quality-switch").hidden
      };
    })()
    """
    assert _run_node([SCRIPT_JS], expr) == {"available": False, "hidden": True}


def test_index_has_the_quality_switch():
    html = SITE_HTML.read_text(encoding="utf-8")
    assert 'id="quality-all-input"' in html
    assert 'id="quality-label-qual"' in html
    assert 'id="quality-label-all"' in html


def test_app_js_has_no_old_quality_ids():
    script = SCRIPT_JS.read_text(encoding="utf-8")
    for old in (
        "quality-unscored-input",
        "quality-label-ranked",
        "quality-label-unscored",
    ):
        assert old not in script


def test_mode_switches_are_label_wrapped_pills():
    html = SITE_HTML.read_text(encoding="utf-8")
    assert '<label\n        id="mode-switch"' in html
    assert '<label\n        id="quality-switch"' in html
    assert html.count('<span class="switch">') == 2
    assert '<label class="switch">' not in html
    assert "Show unscored models" not in html
    assert "blank in All-providers and Unscored" not in html


def test_switch_pill_css_and_spacing():
    css = SITE_CSS.read_text(encoding="utf-8")
    assert "--switch-quiet-bg" in css
    assert "background: var(--switch-quiet-bg)" in css
    assert "#mode-switch {\n  margin-left: 1.25rem;\n}" in css
    assert "#quality-switch {\n  margin-left: 0.4rem;\n}" in css
    assert "background-color: var(--bg);" in css


def test_render_all_mode_uses_nonzdr_rows():
    data_fix = {
        "generated_at": "2026-11-24T00:00:00+00:00",
        "priorities": {"balanced": [dict(MODE_ROW, model="m/zdr")]},
        "priorities_nonzdr": {"balanced": [dict(MODE_ROW, model="m/all")]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        ' mode = "all"; render();'
        " return els.tbody.children[0].children[2].textContent;"
        "})()"
    )
    assert out == "m/all"


def test_render_all_mode_badges_quote_status():
    rows = [
        dict(MODE_ROW, model="m/strict"),
        dict(MODE_ROW, model="m/sr", zdr_status="safety-retention"),
        dict(MODE_ROW, model="m/none", zdr_status="not-listed"),
    ]
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": rows},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        ' mode = "all"; render();'
        " function badge(tr) {"
        "   var td = tr.children[2];"
        "   for (var i = 0; i < td.children.length; i++) {"
        '     if (td.children[i].className === "zdr-badge") {'
        "       return td.children[i].textContent;"
        "     }"
        "   }"
        "   return null;"
        " }"
        " return els.tbody.children.map(badge);"
        "})()"
    )
    assert out == ["ZDR", "SR", None]


def test_render_all_mode_blanks_movement():
    data_fix = {
        "generated_at": "2026-11-24T00:00:00+00:00",
        "priorities": {"balanced": [dict(MODE_ROW, model="m/zdr")]},
        "priorities_nonzdr": {"balanced": [dict(MODE_ROW, model="m/zdr")]},
        "schedules": [],
    }
    history_fix = {
        "snapshots": {
            "2026-11-17": {"tabs": {"balanced": [{"id": "m/zdr", "rank": 3}]}}
        }
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        f" historyData = {json.dumps(history_fix)};"
        ' mode = "all"; render();'
        " var allText = els.tbody.children[0].children[1].textContent;"
        ' mode = "zdr"; render();'
        " var zdrText = els.tbody.children[0].children[1].textContent;"
        " return {all: allText, zdr: zdrText};"
        "})()"
    )
    assert out == {"all": "", "zdr": "▴2"}


def test_mode_switch_hidden_when_nonzdr_empty():
    data_fix = {"priorities": {"balanced": []}, "schedules": []}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " render();"
        " return document.getElementById('mode-switch').hidden;"
        "})()"
    )
    assert out is True


def test_nonzdr_catalog_fetched_once_on_repeated_flips():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " var calls = 0;"
        " var realFetch = fetch;"
        " fetch = function () { calls += 1; return Promise.reject(new Error('x')); };"
        ' setMode("all"); setMode("all"); setMode("zdr"); setMode("all");'
        " fetch = realFetch;"
        " return calls;"
        "})()"
    )
    assert out == 1


def test_early_render_keeps_the_stored_all_mode():
    out = run_js(
        "(function () {"
        " data = null; mode = 'all'; render();"
        " return { mode: mode, hidden: document.getElementById('mode-switch').hidden };"
        "})()"
    )
    assert out == {"mode": "all", "hidden": True}


def test_reject_then_mode_toggle_does_not_reopen_dialog():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " document.cookie = ''; consentRejected = false; pendingMode = null;"
        " mode = 'zdr'; setMode('all');"
        " var first = document.getElementById('cookie-dialog').hidden;"
        " document.getElementById('cookie-reject').dispatchEvent('click');"
        " setMode('zdr');"
        " return {first: first, second: document.getElementById('cookie-dialog').hidden,"
        "   rejected: consentRejected};"
        "})()"
    )
    assert out == {"first": False, "second": True, "rejected": True}


def test_mode_cookie_written_only_after_consent():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        ' document.cookie = "";'
        ' mode = "zdr"; setMode("all");'
        " var before = document.cookie;"
        ' document.cookie = "model-compare-view=simple";'
        ' setMode("zdr");'
        " var after = document.cookie;"
        " return {before: before, after: after};"
        "})()"
    )
    assert "model-compare-mode" not in out["before"]
    assert "model-compare-mode=zdr" in out["after"]


def test_find_mode_entry_uses_the_mode_catalog():
    out = run_js(
        "(function () {"
        ' catalogData = {models: [{id: "m/x", tag: "zdr"}]};'
        ' nonZdrCatalogData = {models: [{id: "m/x", tag: "all"}]};'
        ' mode = "zdr"; var a = findModeEntry("m/x").tag;'
        ' mode = "all"; var b = findModeEntry("m/x").tag;'
        " return {zdr: a, all: b};"
        "})()"
    )
    assert out == {"zdr": "zdr", "all": "all"}


def test_index_has_the_mode_switch_and_zdr_notes():
    html = SITE_HTML.read_text()
    for needle in (
        'id="mode-switch"',
        'id="mode-all-input"',
        'id="mode-label-zdr"',
        'id="mode-label-all"',
        "mode-zdr-note",
        "Precision of the endpoint that sets the quote",
    ):
        assert needle in html, needle
    # The retention slider sits immediately after the priority buttons.
    assert html.index('data-priority="quality"') < html.index('id="mode-switch"')
    assert html.index('id="mode-switch"') < html.index('id="generated-top"')


def test_write_view_cookie_persists_the_current_view():
    out = run_js(
        '(function () { document.cookie = ""; view = "expert";'
        " writeViewCookie(); return document.cookie; })()"
    )
    assert "model-compare-view=expert" in out


def test_consent_accepts_any_stored_view():
    out = run_js(
        '(function () { document.cookie = "model-compare-view=expert";'
        " return consentGranted(); })()"
    )
    assert out is True


def test_loader_retries_after_failure_on_a_flip():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " var calls = 0;"
        " var realFetch = fetch;"
        " fetch = function () { calls += 1; return Promise.reject(new Error('x')); };"
        ' nonZdrState = "failed"; nonZdrPromise = null;'
        ' setMode("all");'
        " fetch = realFetch;"
        " return calls;"
        "})()"
    )
    assert out == 1


def test_rows_for_tolerates_v3_data_json():
    data_fix = {
        "priorities": {"balanced": [dict(MODE_ROW, model="m/zdr")]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        ' mode = "all"; render();'
        " return {mode: mode, rows: els.tbody.children.length,"
        '   hidden: document.getElementById("mode-switch").hidden};'
        "})()"
    )
    assert out == {"mode": "zdr", "rows": 1, "hidden": True}


def test_render_zdr_view_badges_sr_only():
    rows = [
        dict(MODE_ROW, model="m/strict"),
        dict(MODE_ROW, model="m/sr", zdr_status="safety-retention"),
    ]
    data_fix = {"priorities": {"balanced": rows}, "schedules": []}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        ' mode = "zdr"; render();'
        " function badge(tr) {"
        "   var td = tr.children[2];"
        "   for (var i = 0; i < td.children.length; i++) {"
        '     if (td.children[i].className === "zdr-badge") {'
        "       return td.children[i].textContent;"
        "     }"
        "   }"
        "   return null;"
        " }"
        " return els.tbody.children.map(badge);"
        "})()"
    )
    assert out == [None, "SR"]


def test_prec_tooltip_passes_the_off_list_sentence():
    out = run_js('fmtQuantTooltip({quant_note: "Off-list cheapest: 2.0x cheaper"})')
    assert out == "Off-list cheapest: 2.0x cheaper"


def test_reject_without_consent_writes_nothing():
    out = run_js(
        "(function () {"
        ' document.cookie = ""; consentRejected = false; pendingMode = null;'
        " var simple = document.getElementById('view-simple');"
        " var reject = document.getElementById('cookie-reject');"
        " simple.dispatchEvent('click');"
        " var asked = document.getElementById('cookie-dialog').hidden;"
        " reject.dispatchEvent('click');"
        " return { asked: asked, cookie: readCookie('model-compare-view') };"
        "})()"
    )
    assert out == {"asked": False, "cookie": None}


def test_first_all_row_click_starts_load_and_expands():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " mode = 'all'; nonZdrState = 'idle'; nonZdrPromise = null; render();"
        " els.tbody.children[0].dispatchEvent('click');"
        " return {expanded: endpointExpanded['m/all'], state: nonZdrState};"
        "})()"
    )
    assert out["expanded"] is True
    assert out["state"] == "loading"


def test_failed_all_row_click_retries_the_load():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " mode = 'all'; nonZdrState = 'failed'; nonZdrPromise = null;"
        " var calls = 0; var realFetch = fetch;"
        " fetch = function () { calls += 1; return Promise.reject(new Error('x')); };"
        " render(); els.tbody.children[0].dispatchEvent('click');"
        " fetch = realFetch;"
        " return {calls: calls, state: nonZdrState, expanded: endpointExpanded['m/all']};"
        "})()"
    )
    assert out == {"calls": 1, "state": "loading", "expanded": True}


def test_loading_all_row_click_expands_without_refetch():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " mode = 'all'; nonZdrState = 'loading'; nonZdrPromise = {};"
        " var calls = 0; var realFetch = fetch;"
        " fetch = function () { calls += 1; return Promise.reject(new Error('x')); };"
        " render(); els.tbody.children[0].dispatchEvent('click');"
        " fetch = realFetch;"
        " return {expanded: endpointExpanded['m/all'], calls: calls};"
        "})()"
    )
    assert out == {"expanded": True, "calls": 0}


def test_space_on_loading_all_row_expands_and_prevents_scroll():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " mode = 'all'; nonZdrState = 'loading'; nonZdrPromise = {};"
        " var prevented = false; render();"
        " els.tbody.children[0].dispatchEvent('keydown', {key: ' ',"
        "   preventDefault: function () { prevented = true; }});"
        " return {expanded: endpointExpanded['m/all'], prevented: prevented};"
        "})()"
    )
    assert out == {"expanded": True, "prevented": True}


def test_nonzdr_failure_surfaces_in_status_and_success_clears_it():
    out = run_js(
        "(function () {"
        " nonZdrState = 'failed'; renderStatus();"
        " var failed = {hidden: els.status.hidden, text: els.status.textContent};"
        " nonZdrState = 'ready'; renderStatus();"
        " return {failed: failed, hidden: els.status.hidden, text: els.status.textContent};"
        "})()"
    )
    assert out["failed"]["hidden"] is False
    assert "catalog-nonzdr" in out["failed"]["text"]
    assert out["hidden"] is True
    assert out["text"] == ""


def test_render_never_starts_the_nonzdr_fetch():
    row = dict(MODE_ROW, model="m/zdr")
    data_fix = {"priorities": {"balanced": [row]}, "schedules": []}
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " var calls = 0;"
        " var realFetch = fetch;"
        " fetch = function () { calls += 1; return Promise.reject(new Error('x')); };"
        ' mode = "zdr"; render();'
        " fetch = realFetch;"
        " return calls;"
        "})()"
    )
    assert out == 0


def test_mode_switch_checkbox_toggles_mode():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": []},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " var input = document.getElementById('mode-all-input');"
        " input.checked = true; input.dispatchEvent('change');"
        " var on = mode;"
        " input.checked = false; input.dispatchEvent('change');"
        " return { on: on, off: mode, checked: input.checked };"
        "})()"
    )
    assert out == {"on": "all", "off": "zdr", "checked": False}


def test_site_css_badge_hover_and_expanded_sizes():
    css = SITE_CSS.read_text()
    badge = re.search(r"\.zdr-badge\s*\{([^}]*)\}", css).group(1)
    assert "font-size: 0.62em" in badge
    assert "border-radius: 0.4em" in badge
    assert "vertical-align" not in badge
    assert ".tabs button:hover" in css
    expanded = re.search(r"#table tr\.endpoint-row > td\s*\{([^}]*)\}", css).group(1)
    assert "font-size: 0.8rem" in expanded
    nested = re.search(
        r"#table tr\.endpoint-row table th,\s*"
        r"#table tr\.endpoint-row table td\s*\{([^}]*)\}",
        css,
    ).group(1)
    assert "font-size: 0.72rem" in nested


def test_faq_and_how_to_use_have_a_responsive_sticky_toc():
    css = SITE_CSS.read_text()
    page = re.search(r"\.page-with-toc\s*\{([^}]*)\}", css).group(1)
    assert "display: grid" in page
    assert "minmax(450px, 56rem) minmax(15rem, 500px)" in page
    assert "justify-content: start" in page
    toc = re.search(r"\.page-with-toc \.toc\s*\{([^}]*)\}", css).group(1)
    assert "position: sticky" in toc
    assert "top: 1rem" in toc
    assert "max-height: calc(100vh - 2rem)" in toc
    stacked = css[css.index("@media (max-width: 52rem)") :]
    assert "grid-template-columns: minmax(0, 1fr);" in stacked
    assert "position: static" in stacked
    assert "order: -1" in stacked

    for name in ("faq.html", "how-to-use.html"):
        html = (SITE_DIR / name).read_text()
        assert html.count('class="page-with-toc"') == 1, name
        assert '<nav class="toc" aria-label="On this page">' in html, name
        assert html.index('class="page-with-toc"') < html.index('<nav class="toc"')
        assert html.index('<nav class="toc"') < html.index("<footer>"), name
        toc_html = html[html.index('<nav class="toc"') :]
        toc_html = toc_html[: toc_html.index("</nav>")]
        ids = re.findall(r'<h3 id="([^"]+)"', html)
        refs = re.findall(r'<a href="#([^"]+)"', toc_html)
        assert ids, name
        assert refs == ids, name


def test_deals_zdr_note_is_inline_in_the_table_description():
    html = SITE_HTML.read_text()
    intro = re.search(
        r'<p class="hint" id="deals-intro"[^>]*>(.*?)</p>', html, re.S
    ).group(1)
    assert "Models with scheduled discount windows" in intro
    assert (
        'discount<span class="mode-zdr-note" hidden> (SCORE from ZDR view)</span>.'
        in intro
    )
    deals = html[html.index('id="deals-section"') : html.index('id="highlights"')]
    assert '<p class="hint mode-zdr-note" hidden>ZDR view only.</p>' not in deals


def test_highlights_zdr_note_sits_in_the_heading():
    html = SITE_HTML.read_text()
    assert (
        "<h2>\n"
        '        Weekly highlights<span class="mode-zdr-note heading-note" hidden>\n'
        "          (ZDR view only)</span\n"
        "        >\n"
        "      </h2>" in html
    )
    highlights = html[html.index('id="highlights"') : html.index("<footer>")]
    assert '<p class="hint mode-zdr-note" hidden>ZDR view only.</p>' not in highlights
    css = SITE_CSS.read_text()
    note = re.search(r"\.heading-note\s*\{([^}]*)\}", css).group(1)
    assert "font-size: 0.85rem" in note
    assert "font-weight: 400" in note
    assert "color: var(--muted)" in note


def test_endpoint_rows_duplicate_dead_tag_preserves_live_baseline_marker():
    entry = """
    {
      pricing: { input_per_1m: 2.0, output_per_1m: 10.0 },
      steering: { model: 'm', provider: { order: ['p/b'], ignore: [] } },
      endpoints: [
        { provider_name: 'b', tag: 'p/b', quantization: 'int4',
          pricing: { prompt: 2e-6, completion: 10e-6 }, status: -2,
          context_length: 1000, service_tier: 'standard' },
        { provider_name: 'b', tag: 'p/b', quantization: 'fp8',
          pricing: { prompt: 2e-6, completion: 10e-6 }, status: 0,
          context_length: 1000, service_tier: 'standard' }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert [r["isBaseline"] for r in out] == [False, True]
    assert run_js(f"baselineNote({entry})") is None


def test_consent_preserves_all_mode_across_expert_click_and_escape_outside_dialog():
    row = dict(MODE_ROW, model="m/all")
    data_fix = {
        "priorities": {"balanced": [dict(MODE_ROW, model="m/zdr")]},
        "priorities_nonzdr": {"balanced": [row]},
        "schedules": [],
    }
    out = run_js(
        "(function () {"
        f" data = {json.dumps(data_fix)};"
        " document.cookie = ''; consentRejected = false; pendingMode = null;"
        " view = 'expert'; mode = 'zdr';"
        " setMode('all');"
        " document.getElementById('view-expert').dispatchEvent('click');"
        " document.getElementById('view-simple').dispatchEvent('click');"
        " document.getElementById('cookie-ok').dispatchEvent('click');"
        " return {"
        "   viewCookie: readCookie('model-compare-view'),"
        "   modeCookie: readCookie('model-compare-mode')"
        " };"
        "})()"
    )
    assert out == {"viewCookie": "simple", "modeCookie": "all"}

    # Pressing Escape on document (focus outside dialog) also dismisses it.
    esc = run_js(
        "(function () {"
        " document.cookie = ''; consentRejected = false; pendingMode = null;"
        " var dlg = document.getElementById('cookie-dialog');"
        " document.getElementById('view-simple').dispatchEvent('click');"
        " var openBefore = !dlg.hidden;"
        " document.dispatchEvent('keydown', { key: 'Escape' });"
        " return { openBefore: openBefore, hiddenAfter: dlg.hidden, rejected: consentRejected };"
        "})()"
    )
    assert esc == {"openBefore": True, "hiddenAfter": True, "rejected": True}


def test_plugin_html_cache_busts_plugin_js():
    plugin_html = (SITE_DIR / "plugin.html").read_text(encoding="utf-8")
    assert re.search(
        r'<script\s+src="plugin\.js\?v=[^"]+"\s+defer></script>', plugin_html
    )


def test_endpoint_rows_disambiguates_duplicate_live_tag_and_renders_nonpositive_ctx_dash():
    entry = """
    {
      default_precision: 'fp8',
      pricing: {
        input_per_1m: 2.0,
        output_per_1m: 10.0,
        base: { input_per_1m: 2.0, output_per_1m: 10.0 }
      },
      steering: { model: 'm', provider: { order: ['p/b'], ignore: [] } },
      endpoints: [
        { provider_name: 'b', tag: 'p/b', quantization: 'int4',
          pricing: { prompt: 1e-6, completion: 5e-6 }, status: 0,
          context_length: 0, service_tier: 'standard' },
        { provider_name: 'b', tag: 'p/b', quantization: 'fp8',
          pricing: { prompt: 2e-6, completion: 10e-6 }, status: 0,
          context_length: 1000000, service_tier: 'standard' },
        { provider_name: 'c', tag: 'p/c', quantization: 'fp8',
          pricing: { prompt: 3e-6, completion: 12e-6 }, status: 0,
          context_length: -1, service_tier: 'standard' }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert [r["isBaseline"] for r in out] == [False, True, False]
    assert run_js(f"baselineNote({entry})") is None
    # Non-positive context lengths (0 and -1) render "-" in endpointRow, never "0"/"-1".
    rendered = run_js(
        f"(function () {{ var tr = endpointRow({entry}, true);"
        " var rows = tr.children[0].children[1].children[1].children;"
        " return rows.map(function (r) { return r.children[5].textContent; }); })()"
    )
    assert rendered == ["-", "1.00M", "-"]


def test_endpoint_rows_uses_quoted_precision_for_duplicate_live_tag():
    entry = """
    {
      default_precision: 'int4',
      baseline_precision: 'fp8',
      pricing: {
        input_per_1m: 2.0,
        output_per_1m: 10.0,
        base: { input_per_1m: 2.0, output_per_1m: 10.0 }
      },
      steering: { model: 'm', provider: { order: ['p/b'], ignore: [] } },
      endpoints: [
        { provider_name: 'b', tag: 'p/b', quantization: 'int4',
          pricing: { prompt: 2e-6, completion: 10e-6 }, status: 0,
          context_length: 1000000, service_tier: 'standard' },
        { provider_name: 'b', tag: 'p/b', quantization: 'fp8',
          pricing: { prompt: 2e-6, completion: 10e-6 }, status: 0,
          context_length: 1000000, service_tier: 'standard' }
      ]
    }
    """
    out = run_js(f"endpointRows({entry})")
    assert [r["isBaseline"] for r in out] == [False, True]

    unknown_entry = entry.replace(
        "baseline_precision: 'fp8'", "baseline_precision: null"
    ).replace("quantization: 'fp8'", "quantization: 'unknown'")
    out = run_js(f"endpointRows({unknown_entry})")
    assert [r["isBaseline"] for r in out] == [False, True]
