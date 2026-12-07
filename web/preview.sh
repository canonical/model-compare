#!/usr/bin/env bash
# preview.sh — serve web/site/index.html locally for a visual check.
#
# Data sources, in order of preference:
#   1. --build    run the full publish pipeline (web/publish.py) locally:
#                 fetches the live site's previous history/highlights and
#                 may call OpenRouter (LLM spend) if OPENROUTER_API_KEY is
#                 set; AA_API_KEY improves quality scores
#   2. default    fetch live data.json/best.txt from the deployed site
#   3. fallback   synthesize placeholder rows if the live fetch fails
#
# Ctrl-C stops the server; the temporary preview dir is removed on exit.

set -euo pipefail

PORT=8734
BUILD=0
LIVE_URL="https://model-compare.dev"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SITE_DIR="$SCRIPT_DIR/site"
# The site's static files: the four pages, their external CSS/JS assets, the
# two dialog screenshots and the favicon set. This is publish.SITE_FILES
# verbatim; test_preview_sh.py fails if the two lists drift.
SITE_FILES="index.html plugin.html how-to-use.html faq.html style.css app.js plugin.js picks-dialog.png report-dialog.png favicon.svg favicon-16x16.png favicon-32x32.png apple-touch-icon.png"
SRV_PID=""

die_usage() {
	echo "preview.sh: $1 (see --help)" >&2
	exit 2
}

usage() {
	cat <<EOF
usage: preview.sh [--port N] [--build] [--live-url URL] [--site-dir DIR]

Serves web/site/index.html at http://127.0.0.1:PORT (default 8734) together
with data.json and best.txt.

  --port N        port to serve on (default: 8734)
  --build         build fresh data locally by running the full publish
                  pipeline (web/publish.py): fetches the deployed site's
                  previous history/highlights and may call OpenRouter for
                  highlights (LLM spend) if OPENROUTER_API_KEY is set
  --live-url URL  deployed site to fetch data from
  --site-dir DIR  directory holding the site files (default: ./web/site)
EOF
	exit 0
}

while [ $# -gt 0 ]; do
	case "$1" in
	--port)
		[ $# -ge 2 ] || die_usage "--port requires a value"
		case "$2" in '' | *[!0-9]*) die_usage "--port wants a number, got '$2'" ;; esac
		port_num="${2#"${2%%[!0]*}"}"
		if [ -z "$port_num" ] || [ "${#port_num}" -gt 5 ] || [ "$port_num" -gt 65535 ]; then
			die_usage "--port must be between 1 and 65535, got '$2'"
		fi
		PORT="$port_num"
		shift 2
		;;
	--build)
		BUILD=1
		shift
		;;
	--live-url)
		[ $# -ge 2 ] || die_usage "--live-url requires a value"
		LIVE_URL="$2"
		shift 2
		;;
	--site-dir)
		[ $# -ge 2 ] || die_usage "--site-dir requires a value"
		SITE_DIR="$2"
		shift 2
		;;
	-h | --help)
		usage
		;;
	*)
		die_usage "unknown option: $1"
		;;
	esac
done

command -v python3 >/dev/null || {
	echo "preview.sh: python3 is required" >&2
	exit 1
}
for f in $SITE_FILES; do
	[ -f "$SITE_DIR/$f" ] || {
		echo "preview.sh: no $f in $SITE_DIR" >&2
		exit 1
	}
done

PREVIEW_DIR="$(mktemp -d)"
trap '
	if [ -n "$SRV_PID" ]; then
		kill "$SRV_PID" 2>/dev/null || true
	fi
	rm -rf "$PREVIEW_DIR"
' EXIT

for f in $SITE_FILES; do
	cp "$SITE_DIR/$f" "$PREVIEW_DIR/$f"
done

if [ "$BUILD" -eq 1 ]; then
	echo "building data locally with web/publish.py..."
	python3 "$SCRIPT_DIR/publish.py" --output-dir "$PREVIEW_DIR"
	# publish.py always copies web/site/*; restore a custom --site-dir
	for f in $SITE_FILES; do
		cp "$SITE_DIR/$f" "$PREVIEW_DIR/$f"
	done
elif command -v curl >/dev/null &&
	curl -fsSL --max-time 10 "$LIVE_URL/data.json" -o "$PREVIEW_DIR/data.json" &&
	curl -fsSL --max-time 10 "$LIVE_URL/best.txt" -o "$PREVIEW_DIR/best.txt"; then
	curl -fsSL --max-time 10 "$LIVE_URL/highlights.json" -o "$PREVIEW_DIR/highlights.json" 2>/dev/null || true
	curl -fsSL --max-time 10 "$LIVE_URL/history.json" -o "$PREVIEW_DIR/history.json" 2>/dev/null || true
	curl -fsSL --max-time 15 "$LIVE_URL/catalog.json" -o "$PREVIEW_DIR/catalog.json" 2>/dev/null || true
	curl -fsSL --max-time 15 "$LIVE_URL/catalog-nonzdr.json" -o "$PREVIEW_DIR/catalog-nonzdr.json" 2>/dev/null || true
	curl -fsSL --max-time 15 "$LIVE_URL/catalog-unscored.json" -o "$PREVIEW_DIR/catalog-unscored.json" 2>/dev/null || true
	curl -fsSL --max-time 15 "$LIVE_URL/catalog-unscored-nonzdr.json" -o "$PREVIEW_DIR/catalog-unscored-nonzdr.json" 2>/dev/null || true
	echo "using live data from $LIVE_URL"
else
	echo "live data unavailable; using synthetic placeholder data" >&2
	python3 - "$PREVIEW_DIR/data.json" <<'PY'
import json
import sys
from datetime import datetime, timezone


def row(model, q, inp, outp, disc, ctx, age, score):
    return {
        "model": model,
        "opencode_model": "openrouter/" + model,
        "name": model.split("/")[1],
        "score": score,
        "quality_index": q,
        "input_usd_per_m": inp,
        "output_usd_per_m": outp,
        "blended_usd_per_m": (inp + outp) / 2,
        "discount": disc,
        "discount_pct": f"{disc:.0%}" if disc else "--",
        "context_tokens": ctx,
        "age_days": age,
        # data.json v2/v3/v4 row keys: the preview stub serves the
        # degraded pre-endpoint shape -- nulls/false where no record exists.
        "default_precision": None,
        "risk_flag": False,
        "price_spread": None,
        "session_cost_usd": None,
        "quant_note": None,
        "quality_source": "openrouter",
        "quality_as_of": None,
        "quality_drift": None,
        "quality_or_index": None,
        "quality_or_as_of": None,
        "quality_effort": "none",
        "default_effort": None,
        "preferred_effort": None,
        "effort_basis": None,
        "highest_supported": None,
        "zdr_status": "strict",
    }


rows = [
    row("google/gemini-2.5-pro", 71.2, 1.25, 10.0, 0, 1048576, 320, 0.862),
    row("deepseek/deepseek-v4", 68.9, 0.27, 1.1, 0.5, 163840, 210, 0.847),
    row("qwen/qwen3-max", 66.4, 0.6, 2.4, 0.75, 262144, 190, 0.831),
    row("openai/gpt-5.2-mini", 64.1, 0.55, 4.4, 0, 400000, 150, 0.812),
    row("anthropic/claude-haiku-4.5", 62.0, 1.0, 5.0, 0, 200000, 400, 0.795),
    row("mistralai/mistral-large-3", 59.8, 2.0, 6.0, 0.5, 128000, 260, 0.774),
    row("meta-llama/llama-4-maverick", 57.5, 0.22, 0.85, 0, 1048576, 180, 0.751),
    row("x-ai/grok-4-fast", 55.9, 0.2, 0.5, 0.75, 2000000, 120, 0.733),
    row("amazon/nova-pro-2", 53.1, 0.4, 1.6, 0.5, 300000, 240, 0.705),
    row("cohere/command-a-2", 50.4, 2.5, 10.0, None, 256000, 300, 0.682),
    row("z-ai/glm-5.3-flash", 49.2, 0.14, 0.56, 0, 200000, 12, 0.669),
    row("openai/gpt-6-mini", 48.1, 0.3, 1.2, 0, 400000, 60, 0.657),
    row("google/gemini-3-flash-lite", 47.0, 0.1, 0.4, 0, 1048576, 33, 0.646),
    row("nvidia/llama-4-nemotron-super", 45.8, 0.12, 0.48, 0, 128000, 74, 0.634),
    row("microsoft/phi-5-mini", 44.7, 0.05, 0.25, 0, 128000, 21, 0.623),
    row("bytedance-seed/doubao-2.0-lite", 43.5, 0.09, 0.36, 0, 256000, 40, 0.612),
    row("amazon/nova-lite-3", 42.4, 0.08, 0.32, 0, 300000, 110, 0.601),
    row("baidu/ernie-5.0", 41.2, 0.35, 1.4, 0, 128000, 15, 0.59),
    row("tencent/hy3", 40.1, 0.132, 0.528, 0, 262144, 7, 0.579),
    row("moonshotai/kimi-k2.5", 39.0, 0.6, 2.5, 0, 256000, 41, 0.568),
]
# One unmeasured row makes the QUAL-ranked / All switch previewable. Keep it
# out of `rows`: the quality sort below reads quality_index as a number.
unscored = row("acme/unscored-preview", None, 0.02, 0.08, 0, 1048576, 15, 0.5)
unscored.update(
    {
        "quality_source": None,
        "quality_as_of": None,
        "quality_effort": None,
        "default_effort": None,
        "preferred_effort": None,
        "effort_basis": None,
        "highest_supported": None,
    }
)
all_rows = rows + [unscored]
data = {
    "schema_version": 5,
    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "best": "openrouter/google/gemini-2.5-pro",
    "priorities": {
        "balanced": rows,
        "price": sorted(rows, key=lambda r: (r["input_usd_per_m"], -r["score"])),
        "quality": sorted(rows, key=lambda r: -r["quality_index"]),
    },
    "priorities_all": {
        "balanced": all_rows,
        "price": sorted(rows, key=lambda r: (r["input_usd_per_m"], -r["score"]))
        + [unscored],
        "quality": sorted(rows, key=lambda r: -r["quality_index"]) + [unscored],
    },
    # The synthetic fallback has no non-ZDR catalog, so leave this empty:
    # the site hides the non-ZDR rows rather than offering a dead toggle.
    "priorities_nonzdr": {"balanced": [], "price": [], "quality": []},
    "priorities_nonzdr_all": {"balanced": [], "price": [], "quality": []},
    # v5 shape: build_data always emits the key (empty without a catalog).
    # The detail catalogs are intentionally not synthesized; expanding a row
    # in this fallback shows the documented unavailable notice.
    "schedules": [],
}
with open(sys.argv[1], "w") as fh:
    json.dump(data, fh, indent=2)
    fh.write("\n")
PY
	python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['best'])" \
		"$PREVIEW_DIR/data.json" >"$PREVIEW_DIR/best.txt"
fi

python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$PREVIEW_DIR" >/dev/null 2>&1 &
SRV_PID=$!

probe() {
	python3 -c "import urllib.request as u; u.install_opener(u.build_opener(u.ProxyHandler({}))); u.urlopen('http://127.0.0.1:$PORT/index.html', timeout=1)" 2>/dev/null
}

ready=0
for _ in $(seq 1 25); do
	if probe; then
		ready=1
		break
	fi
	if ! kill -0 "$SRV_PID" 2>/dev/null; then
		echo "preview.sh: server failed to start (is port $PORT already in use?)" >&2
		exit 1
	fi
	sleep 0.2
done
[ "$ready" -eq 1 ] || {
	echo "preview.sh: server did not become ready" >&2
	exit 1
}

echo "preview: http://127.0.0.1:$PORT  (Ctrl-C to stop)"
wait "$SRV_PID"
