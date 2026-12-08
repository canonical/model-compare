# Design

How the tool works under the hood. End-user docs are in the
[README](README.md), and the site's docs are in [web/README.md](web/README.md).

## Data sources

1. **OpenRouter** — `https://openrouter.ai/api/v1/models` (public, no key),
   the same endpoint used by
   [openrouterlist](https://github.com/jvrck/openrouterlist). Provides the
   catalog: per-token input/output prices, context window, listing date,
   supported parameters (used for the tool-calling and text-generation
   checks) and modality info.
2. **Artificial Analysis** — the [AA intelligence index](https://artificialanalysis.ai/models),
   a 0–100 composite of reasoning/coding/knowledge benchmarks. AA returns
   one row per measured reasoning-effort variant, so the index is per effort;
   by default, the tool ranks on each model's best measured effort that
   OpenRouter can run and keeps every measured depth for display (see
   "Quality sources and reconciliation" below). Reached through three
   ranked quality sources:
   - **AA API v2 (primary, keyed)**
     (`artificialanalysis.ai/api/v2/language/models/free`), when an API key
     is supplied through `--aa-api-key` or the `AA_API_KEY` env var
     ([free key](https://artificialanalysis.ai)); full model coverage. It
     matches to OpenRouter ids by exact slug/name only. The previous
     token-overlap fuzzy pass is gone: it paired `z-ai/glm-5.3-flash` with
     AA's `glm-5-3` entry and published the wrong model's index. An API
     failure or an empty result warns and leaves the fill to the next tier.
   - **The published catalog (unkeyed runs)** — the repo's own
     `catalog.json` at `https://model-compare.dev/catalog.json`, built by
     keyed CI runs and hydrated by keyless local runs, joined by exact
     catalog id.
   - **OpenRouter benchmarks (last resort)**: the same undocumented frontend
     API behind the [`?discount=true`](https://openrouter.ai/models?discount=true)
     and ZDR filters also republishes the AA intelligence/coding/agentic
     indices per model (`benchmarks.aa`), keyed by exact catalog slug. Used
     only for models neither AA path covers. Unmatched models simply score
     0 on quality — the tool degrades gracefully rather than failing.

If no quality data is obtainable at all, the quality weight is dropped and the
remaining weights renormalize.

## Scoring

Each criterion is normalized to [0, 1] across the candidate pool and combined
with priority-dependent weights:

| priority  | quality | price | context | age |
|-----------|--------:|------:|--------:|----:|
| balanced  | 0.40    | 0.40  | 0.10    | 0.10 |
| price     | 0.20    | 0.60  | 0.10    | 0.10 |
| quality   | 0.60    | 0.20  | 0.10    | 0.10 |

- **price score** — prices are converted to USD per 1M tokens and blended:
  `blended = input_share × $in/M + (1 − input_share) × $out/M` (default
  `--input-share 0.75`, i.e. a 3:1 input:output mix, the convention used by
  Artificial Analysis and typical of coding-agent traffic). The score is the
  model's position on a **log-scaled** price axis within the current candidate
  pool: `1.0 − (log10(price+0.01) − log10(min+0.01)) / span`, clamped to
  [0, 1]; free listings score 1.0. Log-scaling keeps the pool's
  three-orders-of-magnitude price spread from crushing everything above the
  cheapest listing into one undifferentiated bucket.
- **quality score** — the AA intelligence index at the selected effort ÷
  `--quality-ref` (default 70), clamped to [0, 1]. By default, this is the
  highest index among measured efforts the model can run; ties prefer the
  deeper effort. Missing metadata considers all measured efforts; an empty
  list is a single-state model and admits only the internal `reasoning` row
  (plus `none` when reasoning is not mandatory). If no measured depth
  resolves, a finite unlabeled AA measurement fills it in a default run
  (`quality_effort: null`). An explicit `--reasoning-effort` selects exactly
  that effort and never uses the unlabeled row.
- **context score** — logarithmic ramp from `--min-context` up to 4× that
  threshold: headroom helps, but with diminishing returns.
- **age score** — exponential decay with a `--recency-half-life` of 120 days:
  a listing twice as old scores half as high on this axis (60 days vs 120
  days is ~1.41×, not 2×).
- **context filter** — hard minimum (`--min-context`, default 1M tokens),
  so a cheap small-window model can never win a big-context job.

`--reasoning-effort <effort>` (default `default`; choices `default`, `none`,
`minimal`, `low`, `medium`, `high`, `xhigh`, `max`) selects the effort used
for quality. `default` uses each model's best measured selectable effort,
with ties going to the deeper effort. Missing metadata considers all measured
efforts; an empty list is a single-state model, so only `reasoning` (and
`none` when non-mandatory) is selectable. It does not filter models. An
explicit effort selects exactly that effort and drops models that cannot run
it (`reasoning effort`); another effort is never substituted. If no quality
record is available at the selected effort after the known non-reasoning
`none` OpenRouter fallback, a default run may use a finite unlabeled AA
measurement as the last tier; it fills `quality` with `quality_effort: null`.
An explicit effort never uses that tier: `QUAL` is `-` and quality scores 0.
`cand["quality"]` remains the float index; only which effort's record fills it
changes.

## What gets filtered out

Below-minimum context, non-text outputs (image/audio), listings without
tool-calling support (`--no-require-tools` to relax), tool-call-only listings
that advertise no text-generation parameter (constrained-decoding models that
never return content), known safety/classifier and other specialized non-chat
models (`--include-non-chat` to keep them), OpenRouter meta-models
(`openrouter/*` routers, composites and utilities that do not name a fixed
upstream model), unparseable/negative prices, expired listings,
`:free` variants (the class OpenRouter rate-limits as free-model requests;
`--include-free` to keep them), `:batch` variants (asynchronous completion —
no good for interactive agents; `--include-batch` to keep them), models without
a zero-data-retention (ZDR) endpoint by default (`--no-zdr` to consider
everything), (with `--exclude-free`) all zero-priced candidates, including
genuinely free models, and (with `--reasoning-effort <effort>`) models that
cannot run the selected effort.

The baseline endpoint must also carry the capability the model advertised:
when tools are required it must advertise `tools`, and its separate
`supports_tool_choice` map must report both `none` and `auto` true. `none` is
the final-step switch that stops tool calls and forces a text answer; `auto`
is normal tool selection. The endpoint's `supported_parameters` need not
repeat `tool_choice` when the mode map proves it. A missing or malformed mode
map fails closed, as does a present `supported_parameters` list with no
text-generation parameter (even under `--no-require-tools`). The quote is the
cheapest endpoint that passes these gates, so the published price, PREC and
tier belong to that endpoint, not to a cheaper sibling that cannot disable
tools. Missing `supported_parameters` metadata falls back to the model-level
tools list, but the mode map is still required.

When either the endpoint's `max_prompt_tokens` or its `context_length` is
non-positive or below `--min-context`, it cannot serve the requested prompt
and is not quoted. The `max_prompt_tokens` rule is deliberately stricter than
the catalog context filter: `context_length` is prompt plus completion
capacity, so an endpoint can advertise a 1M window and still be unable to
accept a 1M-token prompt. Several OpenAI endpoints sit just below the 1M
prompt floor (922k) while their total window is 1.05M; they are dropped rather
than quoted as 1M-context models that cannot serve the job.

The frontend `models/find` rows also carry per-endpoint policy flags the
public endpoint payload lacks. A baseline endpoint whose row is marked
`is_byok_only` is not quoted unless `--byok` is set, because a plain
OpenRouter key cannot call it; one marked `is_deranked` is not quoted while a
non-deranked endpoint exists, because OpenRouter's default routing
deprioritises it; one marked `moderation_required` is not quoted under
`--no-moderation`; and one whose data policy says `training: true` is not
quoted under the default ZDR mode, because a provider that trains on prompts
is not zero-data-retention even if OpenRouter's ZDR list includes the
endpoint. A model whose only standard endpoint is deranked keeps that
baseline as a last resort (`--include-deranked` quotes deranked endpoints
unconditionally; `--no-zdr` is the explicit opt-out for training endpoints).

Rows are keyed by the **candidate id** — a `:free`/`:batch` row keeps its
variant suffix, mirroring the discount keying, so a variant candidate finds
its own policy instead of colliding with the standard row. Because the
frontend reports moderation and training **provider-wide** but lists rows
per region/quantization, each row also produces a provider-level entry keyed
by the base model id and the tag's first segment (`amazon-bedrock` for
`amazon-bedrock/eu-west-1`), carrying only those two flags. A baseline on an
unlisted regional sibling therefore inherits them, and a batch-only row
still informs the base candidate (provider-wide flags do not vary by
variant). `is_byok_only` and `is_deranked` stay endpoint-level: they
genuinely differ per endpoint/variant. When the endpoint's `data_policy` and
the provider's `provider_info.dataPolicy` disagree about `training`, the
stricter value wins for that **endpoint** (either saying True marks it as
training); the provider-wide entry takes only the provider-level value, so a
`:free` variant's endpoint-level training flag cannot reject its paid
sibling. The frontend listing only covers the endpoints the site shows, so
an endpoint absent from both entries is allowed (fail-open on unknown
policy, fail-closed on a known rejection).

`:free` variants are dropped at the model stage by default (the class
OpenRouter rate-limits as free-model requests); `--include-free` keeps them.
A genuinely free model without the suffix — one whose endpoints are all
zero-priced — keeps a baseline: the zero-price "variant" rule identifies a
cheap variant of a *paid* model, so it only applies when the model has at
least one paid endpoint. It still passes the same ZDR, context and tool gates
as any other model, so a non-ZDR free model normally ranks only under
`--no-zdr`. `--exclude-free` additionally drops models whose quoted baseline
endpoint is zero-priced (applied post-baseline alongside `--discount`).

## Quality sources and reconciliation

Every quality value is a record, not a bare float:
`{"index", "source", "as_of", "effort", "drift", "or_index", "or_as_of"}`.
The record travels end to end: `--json` rows carry the five provenance
fields (`quality_source`, `quality_as_of`, `quality_drift`,
`quality_or_index`, `quality_or_as_of`) plus `quality_effort` and the
top-level `default_effort`, catalog v6 entries carry `quality_as_of` and
`quality_drift` verbatim, the winning source label in `quality_match`,
`quality_effort`, and a `reasoning` block with the effective default, the
expanded supported-effort list and every measured depth; the CLI footer's
quality note names each source with its own as-of, and the site's QUAL
tooltip renders it. Scoring reads only `record["index"]`: `cand["quality"]`
stays the float index downstream consumers already expect, and
`build_schedules` stores that float into the deals index — never the record
dict.

Selection is effort-aware. When `--reasoning-effort` is `default`,
`resolve_quality` selects the measured record with the highest AA index among
efforts OpenRouter can run (`supported_efforts`); ties prefer the deeper
effort. Missing support metadata considers all measured efforts; an empty
list is a single-state model and selects only `reasoning`/`none`. The model's
effective OpenRouter default is still carried in
`default_effort`, determined by `default_enabled` and `default_effort` (the
models API's `reasoning` object first, the frontend `reasoning_config` as
fallback), but does not choose the quality record. An explicit
`--reasoning-effort` selects exactly the requested effort; unsupported models
are filtered, and a missing measurement at that effort yields `QUAL -` rather
than borrowing another record. Unknown quality scores 0. Every depth record is
`{"effort", "index", "cost_per_task_usd", "source", "as_of"}` — `index`, not
`quality_index`, the same vocabulary as the main record. The depth block's
`select` (`#<effort>`) and `cost_ratio_vs_default` are derived by consumers,
not stored. AA `$/task` is AA's reference-price benchmark cost: display-only,
never in the weighted score.

Precedence is a strict rank, never freshness — `as_of` never outranks
precedence; it is display-only provenance. The chain is mode-scoped:

- **Keyed runs** (`--aa-api-key`/`AA_API_KEY` set): live AA API → OpenRouter
  benchmarks → none. The published catalog is **never fetched** on a keyed
  run: a CI/site build hydrating from its own published output would be a
  self-reference loop.
- **Unkeyed runs**: published catalog → OpenRouter benchmarks → none. The
  AA API is not consulted at all (there is no key), so keyless local runs
  agree with the published site, which is itself built keyed.

OpenRouter's benchmarks are the shared last resort for models neither AA
path covers — never a competitor of a higher tier.

Per-source matching and `as_of` semantics:

1. **`aa` — live AA API** (`/api/v2/language/models/free`; any tier key
   works, free is enough; responses paginate at 200 models per page and are
   followed). Each row is one measured effort variant; the effort is parsed
   from the trailing parenthetical in `name` first and the `slug` suffix
   second. A row with no effort label at all is the unlabeled measurement: a
   default run may use it as the last tier with `quality_effort: null`. A row
   whose trailing parenthetical is not a recognized effort (and not an
   ambiguity) is display-only — never promoted, never guessed from the
   model's default — and an ambiguous parenthetical (two
   effort tokens, or `non-reasoning` plus an effort) is not used for a
   discrete-depth match. The lookup is `base key → effort → record`;
   duplicate `(base, effort)` records from different rows are dropped as
   ambiguous, and entries are deduped by AA `id` (fallback `(slug, name)`) so
   variants cannot overwrite each other. Matched by exact slug/name tiers
   only — the fuzzy pass exists
   in code but stays off in production (it is the proven variant-conflation
   bug that paired `z-ai/glm-5.3-flash` with AA's `glm-5-3` entry).
   `as_of` is the **fetch timestamp**: the Free API exposes no evaluation
   date (checked against its OpenAPI spec — only `release_date` and the
   envelope), so the fetch stamps itself; one ISO timestamp covers the
   whole fetch and a cache hit reuses the stamped payload verbatim. The
   envelope's `intelligence_index_version` (number or null; AA types it as
   a number, displayed as "v4.3") is captured for the footer and
   `sources.aa`. An API failure or an empty result warns and drops to the
   next tier.
2. **`catalog` — the published catalog** (`https://model-compare.dev/catalog.json`;
   the github.io host 301s to plain http — an unauthenticated downgrade on
   ranking-critical data — so the direct https URL is used deliberately).
   The values were produced by a keyed CI run, so hydration is an exact
   catalog-id join with no re-matching across both `models` and enriched
   `filtered` entries (plain `filtered` stubs without quality/reasoning keys are
   skipped; duplicate ids within or across `models` and `filtered` fail closed).
   Gates: `schema_version` must be
   exactly 6 (anything else — a v2–v5 artifact or a future version — warns
   and hydrates no quality rather than mixing quality semantics); rows keep
   their recorded `quality_as_of` and `quality_effort`. Because the catalog
   carries every depth record, an unkeyed run re-selects the candidate's
   quality at its best measured selectable effort even when the keyed run's
   support metadata differed (including when relaxing filters locally via
   `--no-zdr`, `--min-context`, `--no-require-tools`, or `--include-batch`);
   schedule rows instead use the entry's recorded
   quality and effort (see the catalog contract). The
   row labels are the keyed CI run's row-level truth inside the artifact
   (`aa`/`openrouter` — a real catalog row never carries `catalog`); the
   catalog tier labels every hydrated record `catalog` — the run-level
   provenance is the source chain (read from our published catalog), not
   the row's own label. A `generated_at` older than 14 days warns but is
   used — the records' `as_of` makes the staleness visible downstream (the
   check runs only when rows actually hydrate). Any shape surprise — a non-dict
   document, a non-list `models` or `filtered`, duplicate ids, a matched row
   whose quality is not a
   finite number — skips the **whole artifact** with a warning: never a
   partial hydration, never a raise; one malformed row means this is not
   the artifact we think it is. A transport failure returns None; a
   fetched-but-unusable artifact returns an empty map. The two sentinels
   are deliberately indistinguishable downstream — both degrade to "catalog
   unavailable" — and only a usable (non-empty) result is ever cached, so a
   degraded payload self-heals on the next run.
3. **`openrouter` — the frontend benchmarks**: keyed by exact catalog slug
   via the frontend payload's slug/permaslug pairs, mapped in three passes
   (permaslug pairs first; undated keys map to themselves only when
   unclaimed; dated keys date-strip only when unambiguous — ambiguous
   strips are dropped, never borrowed, and same-slug dated permaslugs
   resolve latest-date-wins). `as_of` is the permaslug date (YYYYMMDD):
   the listing's snapshot date, a proxy for the AA measurement date.
   Matched via `base_model_id`, so a `:variant` suffix inherits its base's
   trio. The trio carries no effort label, so it supplies the main quality
   only for a known non-reasoning model (`quality_effort: "none"`); for a
   reasoning model it is a reference only.

AA also returns some rows with no effort label at all (no name parenthetical,
no slug suffix — "GLM-5.3-Flash"). The index cannot be tied to a selectable
effort, but it is a real measurement: in a default run it fills `QUAL` as the
last tier, with `quality_effort: null`, after every known-effort depth and the
known non-reasoning OpenRouter trio. `reasoning.aa_unlabeled` carries the
record (`index`, `cost_per_task_usd`, `source`, `as_of`) whether or not it
supplied the main score. `DEPTH` displays `unknown`, the Simple view and the
website display `NN.N · unknown`, and both CLI `--depths` and the site's depth
detail table append a trailing `unknown` row (not selectable, `vs default` `-`)
and mark the recommended target effort (`→`, computed once as `preferred_effort`,
with `effort_basis: "unlabeled"`) whenever the model exposes discrete efforts.
An explicit `--reasoning-effort` never uses it: `QUAL` stays `-` and the
reference stays display-only. A trailing parenthetical that names no recognized effort (for
example "(Novel Shape)") is not treated as unlabeled: it is display-only and
never promoted.

Drift is always winner-vs-OR, and only like-for-like: the comparison is
valid only when both sides are non-reasoning. When the winner is `aa` or
`catalog` for a non-reasoning model at `quality_effort: "none"` and the OR
trio for the same base id has a finite index, the record carries
`or_index`/`or_as_of` and `drift = |index − or_index| ≥ 3.0`. A reasoning
model keeps `or_index`/`or_as_of` as a reference but `drift` is null — even
when its effective default is `none`: OpenRouter's snapshot reports no
effort, so a difference may be a depth difference, not drift. When the
winner IS `openrouter`, or no OR value exists, the drift pair is None. Drift surfaces in `--json`, the
catalog, the footer ("; drift vs OpenRouter snapshot: N comparable
(non-reasoning) row(s)" — the count covers like-for-like rows only) and the
site tooltip ("differs from OpenRouter snapshot (<or_index>, <or_as_of>)").

The `sources.aa` block (reshaped in catalog v4) describes the **run's
chain, not a match outcome**: `mode` names the tier that yielded — `aa`
when the AA API returned usable entries (a keyed run whose fetch failed
publishes `none`), `catalog` when an unkeyed run hydrated the published
catalog (the branch fires on the counts alone, so hydrated rows still
credit the catalog when its `generated_at` was unusable), `none` when
neither tier produced data. OpenRouter is never a mode — its count is recorded
in `matched_openrouter`. The three counts are disjoint buckets (strict rank
gives every candidate at most one record); their sum is exactly the number
of entries with a non-null `quality_match`, an invariant
`web/build_site_data.py` enforces. The v5 block adds the candidate-scoped
depth counts: `depth_rows` (total depth records across candidates),
`matched_depth` (candidates with at least one depth record) and
`matched_default` (candidates with a main quality record under the current
selection; it equals the number of main quality records under strict
selection). The field name is retained for the publish gate. The counts are
separate and non-negative, and schedule entries never enter them.
`catalog_generated_at` and
`intelligence_index_version` are null when their source was not consulted.
The v3 block's `fallback` and `matched` keys are gone, and with them the
old gate's vocabulary: `web/publish.py`'s `check_aa_source` now fails
closed when `AA_API_KEY` is set but the published catalog shows no live AA
data — `mode` not `aa`, or `matched_aa`/`depth_rows`/`matched_default` not a
positive int — so a rejected key, an empty result or an AA-less chain can no
longer deploy silently; it also warns (without failing) when
`matched_default / candidates` falls below 25%, the provisional default-mode
quality-coverage threshold. It checks right after the
`--catalog` step, before any artifact is written, and never raises without
the key.

Cache keys pin the shapes: `aa-intelligence-v4` (one record per measured
effort: `id`, `name`, `slug`, `base`, `effort`, `index`, `cost_per_task`,
`as_of`, plus the envelope's `intelligence_index_version`),
`openrouter-frontend-aa-v2` (slug-keyed records
with `as_of`), `published-catalog-v2` (the hydration envelope, including enriched
`filtered` entries). Payloads cached under earlier keys predate those fields and
are never read. The source label `api` was renamed `aa` with the reconciliation; consumers
(`web/build_site_data.py`) accept exactly `aa`/`catalog`/`openrouter`.
Models with no quality record at all are excluded by default. `--allow-unscored`
keeps them: they score 0 on the quality criterion when another model has one;
if no model has any quality record, the quality weight is dropped and the
remaining weights renormalize. `--quality-ref` controls how generous the
quality normalization is.

## Caching

Responses are cached under `~/.cache/model-compare/` (`XDG_CACHE_HOME` is
honored) with a 6-hour TTL (`--cache-ttl`); `--no-cache` forces a refetch. The
cache keeps repeated invocations (e.g. in shell prompts or wrappers) fast and
polite. The frontend payload caches in four independent slices — discounts,
AA benchmarks, the reasoning projection, and the per-endpoint policy flags
(`is_byok_only`, `moderation_required`, `is_deranked`, and the provider data
policy's `training`) — so a payload that changes shape in one slice cannot
poison the others.

## Discounts

The `DISC` column describes the **quoted baseline endpoint**: `parse_endpoints`
keeps that endpoint's own `pricing.discount`, and `apply_endpoint_pricing`
replaces the frontend's model-variant discount with it. `--discount` is applied
after endpoint pricing for the same reason — a cheaper sibling's discount must
not make an undiscounted baseline look discounted. The frontend discount no longer
filters candidates (it describes only its featured endpoint); if the endpoint
payload omits its discount, the quote is treated as undiscounted.

Ranking uses the endpoint's net price: OpenRouter's endpoint `pricing`
already has the discount applied, while the frontend's `pricing_json` (and
`discount_to_user`) carries the pre-discount base price and the discount
fraction. The discount is therefore shown as information and is not applied a
second time. Variants are matched individually, so a `:batch` twin of a
discounted model only shows a discount when that variant itself is
discounted.

## What the price does not model

The quote is a per-token text price. Four audited cost surfaces are
deliberately outside it because their direction depends on the workload
rather than on the endpoint:

- **Caching.** `input_cache_read` and `input_cache_write` rates are parsed
  and published, but the blended price uses the prompt price. Repeated-prefix
  workloads pay less than the quote when a provider caches; one-off prompts
  do not. Folding a cache-hit rate into the default ranking would impose one
  workload's assumption on every user.
- **Regional endpoints.** The endpoint tag's region segment is not filtered
  or preferred. OpenRouter's default routing behaviour for regional endpoints
  is not documented consistently enough to rank them differently, and the
  audited effect runs in both directions (some regions cheaper, some
  pricier).
- **Web search, image and audio surcharges.** `web_search`, `image`,
  `image_token`, `image_output` and `audio` prices are per-use charges on
  top of tokens. They are omitted from the blended price because the default
  ranking is a text-agent workload; a search- or image-heavy run must budget
  them separately. Server-tool charges (`server_tool_cost` in the
  observability payloads) are post-hoc actuals and likewise outside the
  quote.
- **`internal_reasoning`.** The completion price is used for all output
  tokens. One audited endpoint prices internal reasoning tokens differently;
  the effect is below the ranking's precision and is not modelled.

These are documented limits, not silent drops: `parse_endpoints` keeps the
token and cache rates in the catalog's endpoint block, but it does not keep
the per-use surcharge keys, so a consumer that needs them must read
OpenRouter's endpoint API directly.

## Zero data retention

By default, only models with zero-data-retention (ZDR) endpoints are ranked —
providers that do not retain prompts or outputs. The ZDR set comes from
OpenRouter's public per-endpoint ZDR list
(`https://openrouter.ai/api/v1/endpoints/zdr`, public; its OpenAPI entry gives
the response shape but little semantics): one entry per ZDR endpoint, keyed by
the exact model id. A model id counts as ZDR if and only if it has at least
one entry in that list whose `status` is the integer `0`. OpenRouter's API
schema (`EndpointStatus` in `https://openrouter.ai/openapi.json`) lists the
values `0`, `-1`, `-2`, `-3`, `-5` and `-10` without describing them, so the
meaning of the non-zero values is unverified; any status other than `0`,
including a missing one, does not count (fail closed). The website's
`zdr=true` model filter matches this at the model level, but the list is per
variant, so non-ZDR variants of a ZDR model are excluded — NVIDIA's `:free`
endpoints, for example, train on prompts and are not listed, while their paid
twins are. The default filter drops every `:free` variant at the model stage;
the ZDR distinction matters under `--include-free`, where a `:free` variant
without a ZDR endpoint of its own still drops as `not ZDR`. `:batch` variants
drop as well: the list currently has no `:batch` ids, so `--include-batch`
keeps nothing unless `--no-zdr` is also given (by default `:batch` ids are
dropped as `batch`; with `--include-batch` they are dropped as `not ZDR`
instead). The list and the
previous source (the `models/find?zdr=true` frontend filter) also differ in
other ids, in both directions; in a comparison on 2026-10-08, none of the ids
only the list had was a text-output model, and almost all of the text-output
ids it lacked were `:batch` or `:free` variants. If the list cannot be fetched
or yields no entries, the tool refuses to rank rather than silently
considering non-ZDR models; pass `--no-zdr` to explicitly consider everything.

The model-level test is necessary but not sufficient: a model in the list may
also be served by endpoints that are not in it. The baseline endpoint is
therefore filtered at the endpoint level as well. `fetch_openrouter_frontend`
builds a policy keyed by `(model_id, tag)` for the live (`status == 0`) list
entries; `baseline_eligible` admits an endpoint only when its key is present
and its `safety_retention` is allowed by the run's mode. An endpoint absent
from the policy is never a baseline, so the quoted price and the steering
`order[0]` always describe a ZDR-compliant endpoint. The policy rides on the
`FrontendResult` tuple's `zdr_endpoints` attribute and is cached in the v6 ZDR
cache payload (`{"zdr": [...], "strict": [...], "sr": [...],
"endpoints": [[model_id, tag, safety_retention], ...]}`). Under `--no-zdr`
the policy is `None` and the endpoint gate is skipped.

### Safety Retention

The list is wider than zero data retention. Each entry also carries a
`safety_retention` boolean, and `true` marks an endpoint whose provider — or
OpenRouter itself — may keep prompts and responses from any request, flagged
or not, solely to detect and investigate abuse. Such an endpoint never trains
on the data, but it does store it, so it is not ZDR and a guardrail that
enforces ZDR may refuse it outright. OpenRouter decides whether ZDR-enforced
requests may use them **per model group**: separately for Google's models and
for all other models, with the stricter setting winning across account and
guardrail. A model served on Google Vertex is grouped by its author, so
`meta/muse-ember` on a Google endpoint falls under "all other models".

Parsing therefore yields three sets of ids: every listed model; the *strict*
ones, with at least one entry whose `safety_retention` is exactly `False`; and
the *safety-retention* ones, with at least one entry whose `safety_retention`
is exactly `True`. A missing, `null` or non-boolean value lands in neither of
the latter two, so an unknown retention status is never strict and never
counts as the explicit Safety Retention a Google model may use (fail closed).
`--safety-retention` decides which set survives: `none` (the default)
keeps the strict set only; `google` also keeps an explicitly Safety Retention
model whose author slug is `google`; and `all` keeps every listed model,
including unknown-status ones, which is the behaviour before this distinction
existed. The drop is reported as `safety retention`, distinct from `not ZDR`
(absent from the list entirely), and `--no-zdr` makes the whole knob inert.
The same split applies at the endpoint level: the baseline must be an endpoint
whose own `safety_retention` is allowed by the mode, so a strict model cannot
quote a retaining endpoint merely because another endpoint of the same model
is strict. The model-level `safety_retention` field stays as it was: `true`
when the model has an explicit Safety Retention endpoint and no strict one.

The default is `none` because it is the only setting that is right for a
stranger running the script against their own account. The published site
passes `google`, because that is what the org's guardrail permits: it enforces
ZDR and allows Safety Retention for Google's models only. Excluding Safety
Retention outright would remove 26 usable Google models from the tables,
including the top balanced picks, so the published artifacts state the choice
rather than hiding it.

`parameters.allow_safety_retention` (the policy, named for what it is rather
than for the flag that sets it) and the per-model `safety_retention` field are
both additive — the meaning of `zdr` is unchanged — so `schema_version`
stays `6`. `web/build_site_data.py` accepts a catalog without them (written
before this change) and checks them when present, including that no candidate
depends on the allowance under `none` and that the field is `null` when no ZDR
gate ran. The same block records `byok`, `no_moderation` and
`include_deranked`, so a published artifact states which endpoint-policy gates
were active; they are additive and carry the run's defaults on the site.

## The published site: ZDR and All providers

The site publishes four catalogs of the same schema, all validated by
`web/build_site_data.py`: `catalog.json` from the default ZDR run,
`catalog-nonzdr.json` from `--catalog --no-zdr --zdr-facts`, and
`catalog-unscored.json` / `catalog-unscored-nonzdr.json` as detail-only
all-model artifacts for the QUAL-ranked/All switch. The detail catalogs never
feed the ranked priorities or history. `--zdr-facts` is
an internal flag: it fetches the ZDR policy only to annotate each quote with
`zdr_status` (`strict`, `safety-retention`, `listed-unknown`, `not-listed`, or
`null` when no policy was available) and never gates a quote. The field is
additive on catalog entries and on `--json` rows, so the catalog stays schema
6. `--no-zdr` without `--zdr-facts` keeps its old behaviour: no ZDR fetch,
null facts, no badges.

`data.json` is v5: `priorities` carries the ZDR ranked rows and the additive
`priorities_nonzdr` block carries the All-providers ranked rows. The additive
`priorities_all` and `priorities_nonzdr_all` blocks carry the producer's
combined scored-plus-unscored order for the site's QUAL-ranked/All switch; an
empty block hides the switch, and the ranked `priorities` mapping remains the
downstream contract. Every row carries `zdr_status`; the site shows `SR` in both views and `ZDR` only in All providers
(in the ZDR view the badge would be redundant). The retired `ZDR*`/`SR*`
base-inference badge is not part of this contract: the backend's ZDR match is
exact, so only the quoted endpoint's own listing decides the badge. A missing
badge means the endpoint is not listed, its retention flag is unknown, or the
build had no policy data.

The All-providers catalog and the all-model detail catalogs are fetched lazily
on first use; provider detail loads with them. `best.txt`, history, highlights,
deals and the LiteLLM artifacts remain ZDR-canonical. The publish gate is split: endpoint fetch
failures must stay at or under 5% of the entered pool, and semantic endpoint
drops (`no_baseline_eligible_endpoint`) at or under 75%; the non-ZDR catalog
has its own 50% wipe gate and requires a real non-ZDR identity
(`zdr_required=false`, `sources.zdr=skipped`, null `zdr`/`safety_retention`).
An empty All-providers catalog fails the publish; the site still hides the
switch defensively if a `data.json` has an empty block.

## CLI output

The plain table path splits across the two streams. stdout carries the table,
the `Weights:` line, the wrapped `Quality source:` block, the column legend
right under them, and the depth details when `--depths` is passed
(`--bare` keeps only the table(s); `--off-peak` adds the deals table, with
its title and legend dropped under `--bare`). stderr
carries the cache note, the `N of M listed models ranked` line and the dim
`(dropped: …)` line, which is omitted when nothing was dropped. Piping stdout
does not change which lines go where, because a pipe never pages.

When the pager is active the whole human stream is paged, summary included:
stderr notes printed before the pager starts would be painted over by the
pager's first screen and never reach scrollback, so the same lines are
rendered into the pager's stream above the table instead.

Color is SGR attributes only (bold, dim, green, yellow, cyan), never pinned
hex, so the terminal theme picks the actual hues and light themes stay
readable. Legend text is marked up with inline markers rather than styled
ad hoc: `{b:…}` bold, `{c:…}` cyan, `{d:…}` dim, `{y:…}` yellow, rendered by
`render_legend`. Term labels are bold, CLI options and typed tokens
(`--depths`, `#effort`) cyan, literal values and the `-` placeholder dim,
symbol markers (`*`, `!`) yellow. Bold is reserved for labels and headers,
so an option never reads as another label; the depth detail's `select`
column carries no styling of its own.
`--color auto` colors a stream only when that stream is a TTY and `NO_COLOR`
is unset or empty — the built-in pager counts as the terminal it feeds —;
`on` forces it and `off` never does. Column widths are computed from the raw
text before any escape codes are added, so color never shifts alignment.

`--json`, `--catalog`, and `--best` are unaffected by `--color`, `--detail`,
`--off-peak`, and `--bare`: they keep their documented output byte-for-byte,
and `--best` still prints only the opencode id (`openrouter/<model>`, built
from a single provider prefix constant in `model_compare.py`). `--json` rows
carry both `model` (bare catalog id) and `opencode_model` (provider-qualified
id), `discount_pct` (the `DISC` column's display string, e.g., `25%` or `--`),
`baseline_precision` (the quoted endpoint's format, or null when unknown) and
`default_precision` (the model-level derivation), the quality provenance fields (`quality_source`, `quality_as_of`,
`quality_drift`, `quality_or_index`, `quality_or_as_of`, `quality_effort`,
`default_effort`, `preferred_effort`, `effort_basis`, `highest_supported`;
`quality_effort: null` means a measured-but-unlabeled record,
identified by `reasoning.aa_unlabeled`, or a legacy/unmatched record),
`quant_note` (cheapest non-baseline endpoint and price
spread), `steering`, and the tiered/schedule fields
(`pricing_tier_prompt_tokens`, `base_input_usd_per_m`,
`base_output_usd_per_m`, `tier_note`, `sched_note`, `sched_detail`, and
`time_schedule`).

On a terminal the human output runs through a pager: `$PAGER` verbatim when
set (an empty value counts as unset), else
`less --quit-if-one-screen --RAW-CONTROL-CHARS --no-init` — page only what
exceeds one screen, keep the SGR codes, leave the screen intact on exit.
The summary travels through the pager (see above), so nothing depends on
stderr surviving. A pager that cannot start falls back to direct
printing; quitting early truncates the unwritten tail; Ctrl-C terminates the
pager and exits 130. `--no-pager` skips the pager, and `--best`, `--json`,
`--catalog` never page. The pager is spawned with `LESS=FRX` when `$LESS`
is unset — git's convention (raw control chars, quit-if-one-screen, no
alt-screen init), one only `less` honors — so a bare `PAGER=less` renders
the forced-on color instead of escape junk; a user-set `$LESS` always
wins — include `-R` in it or pass `--color off`. POSIX terminals only.

## Catalog output contract

`--catalog` prints the full evaluation as one machine-readable JSON document:
every surviving candidate, ranked, plus every filtered-out model with its drop
reasons. The published site serves it as
[`catalog.json`](https://model-compare.dev/catalog.json),
refreshed on the same 3-hour schedule as the picks.

```console
$ ./model_compare.py --catalog | python3 -m json.tool
```

The document is a **stable contract**. Downstream, `data.json` — not the
catalog — feeds internal Canonical tooling: tokens.canonical.com (the
`canonical/agent-provisioner` backend) fetches `data.json` daily and reads
only its `priorities` mapping (rows with a string `model` id, optional
`quality_index`, optional `discount`), and pins its schema. `data.json` is
now v5: `priorities` keeps the existing row shape and meaning (the
`quality_index` semantics described below), while `priorities_nonzdr`,
`priorities_all`, `priorities_nonzdr_all`, the `baseline_precision` row key,
and `zdr_status` are additive. Its `ARTIFACT_SCHEMA_VERSION` pin is 3 today,
so it is already behind schema 4; this release requires it to reach 5 in the
same window, tracked in the `canonical/agent-provisioner` work for the
model-compare data contract. The backend fails closed until then and keeps its
previous snapshot. The
catalog's strict consumer is the [model-compare OpenCode
plugin](https://www.npmjs.com/package/model-compare-opencode-plugin). The
2026-10-20 downstream investigation (re-verified against npm 0.1.3 on
2026-10-23; see
`docs/superpowers/notes/2026-10-20-downstream-investigations.md`) found that
release pinned `schema_version === 2`; its default `auto` source used a
vendored v2 catalog producer, while remote-source users needed a plugin
release that accepted the published schema. That is historical: the current
plugin catalog reader consumes schema 6 and reads `quality_effort` to pin each
alias at the effort used for its scored quality. The earlier v5 handoff was
tracked in `canonical/model-compare-opencode-plugin#16`. Same inputs still
produce the same output apart from `generated_at` and the age score
(`age_days`/`listed_at` use UTC date precision, but `scores.age` decays
continuously, so two runs on the same day differ slightly in `scores.age`).
`schema_version` is now `6` (v1 pinned the pricing scalars to the base tier;
v2 added the top-level `schedules` index; v3 made the per-model `pricing`
block describe the baseline endpoint — see below; v4 added the quality
provenance fields and reshaped `sources.aa`; v5 added `quality_effort` and the
per-model `reasoning` block; v6 changed the default meaning of `quality` to
the best measured selectable-effort score — see "Quality sources and
reconciliation"): fields may be added without notice, but renaming,
removing, **or changing the meaning of** one bumps the version. The
unlabeled-quality promotion keeps the catalog at v6: the field shape did not
change, `quality_effort: null` already meant "unknown" in v6, and the existing
readers (including the deployed plugin) accept the combination. A bump would
break the plugin's v6 reader for no shape change.

Top level: `schema_version`, `tool`, `generated_at`, `data_as_of`, `parameters` (all knobs,
including the requested `reasoning_effort`, `allow_safety_retention` — the
mode the run applied, one of `none`/`google`/`all`, inert under `--no-zdr` —
the quality/free/non-chat filters (`require_quality`, `allow_unscored`,
`include_non_chat`, `include_free`, `exclude_free`), plus the **effective**
per-priority `weights` — reproducing `scores.overall`
needs nothing else), `sources` (`openrouter`, `aa` with `mode`
`aa`/`catalog`/`none` — the run's quality chain, not a match outcome; see
"Quality sources and reconciliation" — plus the disjoint counts
`matched_aa`, `matched_catalog` and `matched_openrouter`, the depth counts
`depth_rows`/`matched_depth`/`matched_default`, and the provenance
meta `catalog_generated_at`/`intelligence_index_version`, `zdr`
`ok`/`skipped`/`unavailable`, `discounts`
`ok`/`unavailable` — where `unavailable` covers both a failed discount fetch
and a live pool with zero discounts, `endpoints` always `ok` — endpoint-stage
failures surface as pool drops, never as source state, `session_cost`
`ok`/`unavailable`/`skipped`), `pool` (`listed`, `candidates`,
`dropped`), `models`, `rankings`, `schedules`, `filtered`, plus an optional
`session_cost` block (present only when the per-task-cost fetch succeeded —
consumers branch on key presence, never on a null shape).

`generated_at` is the catalog assembly time. The additive `data_as_of`
timestamp is the oldest HTTP fetch time among the inputs used for ranking.
Cache hits retain their original fetch time. Under `--no-cache` the time
comes from requests made during the current run. Display-only inputs such
as session-cost medians, frontend discounts, and stale endpoint annotations
are excluded. Source-specific benchmark dates are recorded separately.

`session_cost` is the per-task cost dimension (OpenRouter's `session-cost`
dataset; a third-party median USD cost of real sessions through the pinned
published harness `app_slug = hermes-agent`). It carries `attribution`
(`"Data © OpenRouter, CC BY 4.0"` — the dataset's license, quoted verbatim),
`app_slug`, `as_of`, `window_days`, `window_end_date`, and `medians` — a
`model id → {turn range → median USD}` mapping; each model's cells are a
subset of the dataset's four turn ranges (`1-turn`, `2-9-turns`,
`10-49-turns`, `50-plus-turns`) — the ranges the dataset covers for it. The
block is
**excluded** from the weighted score: the score never reads it, the site
surfaces it as its own column, and a missing key renders as "not available",
never a zero.

`schedules` is a catalog-wide off-peak deals index built from the **raw**
OpenRouter model list, deliberately **not** filtered by the candidate pool
(ZDR, tool support, modality, expiry, context floor): today's live schedule
models mostly sit below the 1M context floor, and filtering would shrink the
deals table from three rows to two. Router aliases (`~` ids) and malformed
ids are excluded; `:batch` variants are included as distinct deals. Each
entry carries `id`, `name`, `context`, `quality` (the best measured
selectable AA depth record by default, using the highest index and preferring
the deeper effort on ties; missing support metadata considers all measured
efforts, while an empty list selects only the single-state `reasoning`/`none`
row; a known non-reasoning model may use the
OpenRouter trio with `quality_effort: "none"`, but a reasoning model never
uses the trio; a default run may instead use a finite unlabeled AA
measurement, copying `quality_effort: null`), `quality_effort`/`quality_as_of`/`quality_source` (the winning
record's provenance, hydrated verbatim on unkeyed runs), `preferred_effort`/`effort_basis`/`highest_supported` (computed by the same helper as `models`, and projected onto `data.json` schedules), `score` (the balanced
overall for candidates, else `null`), `max_discount` (4-decimal-rounded), `sched_note`,
`sched_detail`, `peak`/`offpeak` price blocks (per-1M; `offpeak` is the
cheapest window) and the full `schedule` window list. Schedule entries are
not candidates: they never enter `sources.aa`'s counts or the pool
invariants, and on an unkeyed run `--reasoning-effort` affects candidates
only (the entry carries no depth list to re-select from). Downstream
time-weighted price for a window list: `Σ coverage × price` (per key).

`sources.aa` was reshaped in v4 — the `fallback` and `matched` keys are
gone, and with them the vocabulary that could report the removed JSON-LD
page-scrape `scrape` mode. The block now names the run's quality chain, not
a match outcome; the full semantics — the mode enum, the disjoint bucket
counts, the v5 depth counts and their sum invariants — are in "Quality
sources and reconciliation" above. With `AA_API_KEY` set, `web/publish.py`
(`check_aa_source`) fails the run unless the block shows live AA data —
`mode` `aa` with positive `matched_aa`, `depth_rows` and `matched_default`;
a rejected key, an empty per-effort result or an AA-less chain fails
closed — and it warns, without failing, below 25% default-mode quality coverage.
It checks right after the `--catalog` step, before any
artifact is written.

`rankings` maps each priority (`balanced`, `price`, `quality`) to the full
ordered list of candidate ids for that priority (every `models` id exactly
once; rank = index + 1). The order is exactly what a `--priority P` run
prints: the unrounded weighted score, then quality descending, blended price
ascending, id. `rankings` is an additive field, so it arrived without a
`schema_version` bump. It adds no new source of
drift; the only intra-day variance remains the decaying age score.

Each `models` entry carries: `id` (bare `provider/model`), `name`,
`provider`, `family` (heuristic: leading token of the slug, e.g. `glm-5.3`
→ `glm`; `null` when there is none), `pricing` — **under v3 the
baseline endpoint's price structure in full** (see below) — `context`,
`max_output_tokens` (the baseline endpoint's `max_completion_tokens`, else
the models-API `top_provider.max_completion_tokens`; null when neither is
known), `input_modalities` (the models-API `architecture.input_modalities`
list, possibly empty),
`listed_at`, `age_days`, `tool_calling`, `zdr`, `safety_retention` (`true`
when the model has an explicit Safety Retention endpoint and no strict
endpoint, so it survives only because the mode allows it; a model with only
unknown-status endpoints, admitted by `all`, is `false`; `null` under
`--no-zdr`),
`discount`, `expired`,
`quality` (the AA intelligence index at the scored effort — best measured
selectable by default, or the exact explicit effort; a default run may instead
use an unlabeled AA measurement with `quality_effort: null` — or `null`), `aa`
(the OpenRouter-published
trio `intelligence_index`/`coding_index`/`agentic_index`, each possibly
`null`), `quality_match` (`aa`/`catalog`/`openrouter` — the winning
source's label — or `null`) with the v4 additive `quality_as_of` and
`quality_drift` (the record's fields verbatim; `null` when unmatched), the
v5 additive `quality_effort` (the effort behind `quality`; `null` = unknown,
including a promoted unlabeled measurement) and `reasoning`
block, `scores` —
the four component scores plus
`overall` for all three priorities, so downstream consumers never re-run
the scorer — the v3 additive per-model blocks `endpoints`,
`baseline_precision`, `default_precision`, `advertised_pricing`,
`annotations`, the additive
`zdr_status` (the quoted endpoint's own ZDR-list status; null when the policy
was unavailable) (plus `steering`, below).

**The `reasoning` block (v5) is always present**: `default_effort` (the
effective default, not the raw pre-select value),
`supported_efforts` (expanded from `null` to the full gateway set, never
`null`; an omitted field stays empty), `default_enabled`, `mandatory`,
`supports_max_tokens` (the raw flags, for provenance), `preferred_effort`
(the canonical target effort to run at for the scored quality: the measured
gateway effort when known, the highest selectable non-`none` effort when
promoted unlabeled, or `null` when unscored/non-reasoning/single-state),
`effort_basis` (`"measured"`, `"unlabeled"`, or `null`), `highest_supported`
(the highest accepted gateway effort excluding mandatory `none`, or `null`),
`depths` (the
per-depth records above; empty only when no source measured an effort) and
`aa_unlabeled` (the unlabeled AA measurement record: the AA index and AA
`$/task` measured without an effort label, with its source and `as_of`; null
when AA measured every row at a known effort. A default run may use it for
`quality`, in which case the main record's `quality_effort` is `null`). A
non-reasoning model with an
AA or OpenRouter record carries exactly one `none` record. `--json` emits the
same block, with its own top-level `default_effort`, `preferred_effort`,
`effort_basis`, and `highest_supported` duplicated so `data.json`
rows keep them after the nested block is dropped.

**The `pricing` block describes the baseline endpoint.** The baseline is the
cheapest live (status-0) baseline-eligible endpoint at the model's default
precision (ties break by provider name, then tag — deterministic; see the
precision ladder, eligibility and derivation rules in
`docs/superpowers/specs/2026-10-19-provider-aware-eval-design.md` §4.1–§4.5).
Baseline eligibility is also **tier-aware**: standard-tier endpoints always
qualify, Flex endpoints qualify only with `--flex`, and priority, ultrafast
and unknown tiers never do. The default quote is therefore the standard-tier
price — a floor, not a bill prediction, because OpenRouter may serve an
unsteered open-weight request from a priority endpoint at a higher rate. With
`--flex`, the cheapest publishable eligible Flex endpoint wins even when a
standard endpoint is cheaper, so the quote matches `steering.order[0]`.
Publishable (finite effective and base prices — the
`apply_endpoint_pricing` bar) is preferred in both modes, so a cheap
tier-priced-over-null-base endpoint cannot be selected and then dropped while
a usable alternative exists.
The block keeps its v2 shape — `input_per_1m`, `output_per_1m`,
`blended_per_1m` in USD per 1M tokens (the tier in effect at a prompt size of
`min_context` tokens), `base` (the baseline endpoint's base tier; for
time-windowed endpoints the deterministic peak window), `tiers` (ascending
cumulative long-context tiers) and `schedule` (all windows, peak included,
with per-window `coverage`). `pricing`, `pricing.base`, every tier and every
schedule window also carry nullable `input_cache_read_per_1m` and
`input_cache_write_per_1m` (the 1-hour write variant stays endpoint-only) —
but every value now comes from that endpoint's
own `pricing.overrides`, so the block stays self-consistent: the blended
price always matches the tiers and schedule displayed next to it. The models
API's top-level (advertised) scalars are **not** discarded: they move to the
per-model `advertised_pricing` block (`input_per_1m`, `output_per_1m`,
`blended_per_1m`, `source: "models-api"`), kept for comparison with
OpenRouter's website. That scalar is endpoint-derived (it exactly equals some
endpoint's base price — the default service tier where one exists, else the
cheapest listed endpoint, which may be non-routable), but OpenRouter
documents no general derivation rule, so it is **documentation-only**:
nothing may interpret it and no consumer reads it for ranking.

The other per-model additive blocks:

- `endpoints` — every endpoint from the OpenRouter endpoints API, each with
  `provider_name`, `tag`, `quantization` (a precision-ladder label,
  `"unknown"` or `null`), `pricing` (`prompt`, `completion` — USD per token —
  plus nullable `input_cache_read`/`input_cache_write`/`input_cache_write_1h`
  and the raw `overrides` list), `context_length`,
  `max_completion_tokens`, `max_prompt_tokens`, `supported_parameters`,
  `supports_tool_choice` (a complete `none`/`auto`/`required`/`function`
  boolean map, or `null` when the API omits or malforms it), `status`
  (`0` = live; OpenRouter's `EndpointStatus` enum otherwise lists only
  negative values) and `service_tier`. `service_tier` is the tier authority:
  `null`/`default`/`standard` -> standard, `flex` -> flex,
  `priority`/`fast` -> priority, `ultrafast` -> ultrafast, anything else ->
  unknown. A documented tier suffix on the endpoint's `tag`/`slug`
  (`/priority`, `/flex`, `/ultrafast`, `/fast`, `/turbo`, `/highspeed`,
  `/prime`) that disagrees with the field classifies the endpoint as unknown,
  fail-closed.
  The per-model endpoint cache key is
  `endpoints-v5:<id>`; the stale-annotation read uses the same helper.
- `baseline_precision` — the quantization of the endpoint that actually sets
  the ranked price, or `null` when unknown. `PREC`, the site endpoint detail,
  and LiteLLM strict routing read it; `default_precision` remains the
  model-level derivation below.
- `default_precision` — the model-level baseline precision derived from the
  live non-variant endpoints that pass the schedule gate (the maker's own
  best, else the best available). It is not necessarily the precision of the
  endpoint that sets the ranked price, and it is view-independent: both the
  ZDR and All-providers catalogs derive it the same way. One of the
  precision-ladder labels, or `null` when no live endpoint names a known
  quantization (common for closed models — eligibility then relies solely on
  the first-party carve-out). The carve-out matches the maker's own author
  slug or a partner host by the endpoint's stable provider slug (the first
  segment of its `tag`, e.g. `amazon-bedrock`), never by display name; a
  display-name rename cannot silently disable it. The partner-host list is a
  short policy list; its slugs were live-verified against
  `/api/v1/providers` and should be re-checked when the catalog changes.
- `annotations` — quantization risk around the baseline, all four fields
  derived from one shared universe: the live non-variant **standard-tier**
  endpoints whose only rejection reason is a quantization or schedule gate
  (sub-default quantization, third-party unknown/null, schedule-gate-failed).
  ZDR, endpoint-policy, capability, tier and variant rejections are excluded:
  a cheaper non-ZDR or short-context endpoint is not a quantization risk and
  must not drive the `!` badge. The eligible denominator is standard-only too,
  so Flex, priority, ultrafast and unknown tiers never enter either side.
  - `price_spread`: cheapest non-eligible blended price ÷ cheapest eligible
    blended price (the `--input-share` blending convention on both sides);
    `null` when the universe is empty — generalized to `null` when either
    side has no priceable member — and `null` when either side's cheapest
    price is zero.
  - `cheapest_quantized`: `{provider, quantization, price}` of the cheapest
    member of the quantization-caused subset of the universe (schedule-gate
    failures are excluded even when cheaper); `null` when the subset has no
    priceable member.
  - `risk_flag`: boolean, true iff the sum of inverse-square blended-price
    weights (OpenRouter's default routing) over the universe **strictly
    exceeds** the sum over the baseline-eligible endpoints — default routing
    would send more than half its traffic to non-eligible endpoints (exact
    tie → `false`).
  - `baseline_context_below_catalog`: true iff the baseline endpoint's
    `context_length` is smaller than the catalog `context` (the models-API
    capability ceiling).
- `steering` — the OpenRouter `provider` routing object for callers that
  steer: `order` (baseline-eligible tags, grouped Flex-first with `--flex`,
  otherwise standard only; cheapest first), `ignore` (every live endpoint
  not in `order`, variants included — no exemptions, because `order` is
  always emitted and `allow_fallbacks` is true, so an endpoint in neither
  list would be an unlisted billed fallback), `quantizations` (known
  quantizations ≥ default; omitted entirely when `default_precision` is
  `null` — never an empty list) and `allow_fallbacks`. `order[0]` is always
  the baseline endpoint.
  The endpoint stage
  attaches it per candidate; both the `--json` rows and the catalog `models`
  entries publish it (an optional entry key — pre-endpoint documents may
  lack it, and candidates that skipped the stage carry `null`). The plugin,
  which vendors this script, reads it from either surface and decides
  `require_parameters`/`zdr`/`data_collection` policy itself.

`filtered` entries are `{"id", "name", "reasons"}` plus optional additive
keys: `annotations` (a dropped model's stale cached annotations, marked
`"stale": true`, display-only) and, sparsely when the model has AA/quality,
depth, unlabeled AA, or OpenRouter benchmark data, the same atomic 7-key
quality/reasoning block carried by `models` entries (`aa`, `quality`,
`quality_match`, `quality_as_of`, `quality_drift`, `quality_effort`,
`reasoning`). Router aliases (`~` ids) and entries with zero AA data stay bare
stubs without the block; non-default `--reasoning-effort` gates
`filtered[].quality`/`quality_effort` to null when unsupported while still
publishing all measured `reasoning.depths`; a default run promotes a finite
unlabeled AA measurement the same way as a candidate, and an explicit effort
leaves the pair null. `sources.aa` counts remain
strictly candidate-scoped (`models` only). The reason keys are the same strings
the tool counts internally:

```
malformed id, context, pricing, schedule, free, batch, no discount, not ZDR,
safety retention, modality, tool calling, text generation, router, non-chat,
expired, age, reasoning effort, no quality, no_baseline_eligible_endpoint,
endpoint_fetch_failed
```

`no quality` is produced by the default quality filter after quality
resolution; `--allow-unscored` disables it and restores the documented
zero-quality policy.

The `schedule` reason is fail-closed by design: a model whose
`pricing.overrides` time windows do not tile the week exactly (or whose
windows fail validation) has no deterministic price, so it is dropped
entirely rather than ranked at a fetch-time-dependent top level. The
`reasoning effort` reason appears only when `--reasoning-effort` names a
specific effort: models whose `supported_efforts` does not contain it are
dropped. `default` never filters. It enters the pool-accounting invariant
but not the site's endpoint drop-rate gate. The two new
endpoint-stage reasons are snake_case while the older ones are human phrases
— a deliberate, documented mixed convention: they are machine-readable keys
for the endpoint-stage drops. That registry sync is load-bearing:
`pool.dropped` is projected zero-filled from the `CATALOG_DROP_REASONS` tuple
in `model_compare.py`, which discards unknown reasons — so both the
pool-accounting invariant (`sum(dropped) + candidates == listed`, enforced by
`web/build_site_data.py`) and the publish drop-rate gate below, which read
`pool.dropped`, break if a reason is produced but not registered.

Version gates: catalog `schema_version` 6, `data.json` 5, and
`history.json` 7 — each a strict identity check accepting exactly that value
and rejecting anything else. The catalog producer in `model_compare.py` and
its reader gate (`CATALOG_QUALITY_SCHEMA_VERSION`, derived from the producer)
use v6; the web catalog validator in `web/build_site_data.py` also requires
v6. The `max_output_tokens`, `input_modalities`, cache-rate and endpoint
`max_completion_tokens` fields are additive, so v6 stays 6; the validator
checks them only when present so pre-change catalogs still load.
`data.json` is at schema 5: `priorities_nonzdr`, `priorities_all`,
`priorities_nonzdr_all`, the per-row `baseline_precision`, and the
per-row `zdr_status` are additive, but the document version moved with the
site's QUAL-ranked/All contract; existing `priorities` rows keep their
meaning. Downstream consumers that pin the document version must accept 5. `highlights.json` stays at
schema 1.
The v5 cutover moved the catalog, data and history gates together: `quality`
changed to the selected/default-effort meaning, `data.json` gained the
required `quality_effort` and `default_effort` row keys, and the max-based
history was not comparable with those scores. The v6 cutover changes the
default meaning of catalog `quality` to the best measured selectable depth;
old default-effort history is not comparable with those scores or ranks, so
history moves from v4 to v5 and starts fresh. The history v6 cutover follows
the Flex service-tier correction: 35 models' quoted prices moved from the
opt-in Flex tier to the standard tier, a definitional change rather than a
market move, so the diff starts clean instead of reporting ~35 false price
rises. The history v7 cutover follows the unlabeled-quality promotion: models
that previously had no quality record now carry an AA index, so their scores
and ranks change; the catalog stayed 6 and `data.json` stayed 4 at that
cutover because neither shape changed. For backward compatibility,
`merge_history` treats a prior document without `schema_version` as current;
only an explicit version mismatch triggers the reset. `web/build_site_data.py` hosts
the catalog, `data.json` and history gates; `web/publish.py` pins
`data.json`'s version in `check_stamps`. It also fails the run when more than
5% of the entered pool (`candidates` + the two endpoint-stage drops) is
dropped for `endpoint_fetch_failed` (`MAX_ENDPOINT_DROP_RATE = 0.05`), or when
more than 75% is dropped for `no_baseline_eligible_endpoint`
(`MAX_SEMANTIC_ENDPOINT_DROP_RATE = 0.75`). The split distinguishes transient
API churn from endpoint-state churn: a provider outage should fail loudly,
while a few models legitimately losing their quote should not. A
first-party-detection miss still shrinks the public ranking loudly, never
silently. The non-ZDR catalog has its own 50% wipe gate
(`MAX_NONZDR_ENDPOINT_DROP_RATE`). The history bump at the pricing cutover reset
all snapshot history: prices, rank movement, the AA index and pool ids. Old
snapshots describe old price semantics (advertised models-API scalars), so
mixing them with baseline-endpoint prices would fabricate a fake price trend;
no continuity bridge is built. The v4 cutover reset it again: old snapshots
carried max-effort quality scores that are not diffable against the
then-default-effort scores. The v5 cutover resets it once more because old
snapshots carry quality and ranks based on the OpenRouter default effort,
which are not comparable with best-selectable-depth quality and ranks. The
v7 cutover resets it for the unlabeled-quality promotion: a promoted row's
quality moves from null to a real index, so its score and rank are not
comparable with v6 snapshots. Each
reset leaves the site's 7-day movement arrows and the weekly highlights diff
in their no-baseline state until fresh history covers the full week: both look
up the snapshot dated exactly seven days before today, and history snapshots
key on UTC dates, so that takes seven days of fresh snapshots to accumulate.
`highlights.json` remains schema 1 and degrades with the history reset.

`pool.dropped` lists all of the reason strings above zero-filled. `--top`
and `--priority` are ignored with `--catalog` (the document always covers the
full pool, sorted by the balanced overall score); `--catalog` cannot be
combined with `--best` or `--json`.

### LiteLLM artifacts

`web/build_litellm_artifacts.py` reads the validated catalog and writes four
artifacts in the publish scratch directory. They never change either JSON
contract above.

- `litellm_rate_card.json` — a pure LiteLLM cost-map fragment, one entry per
  candidate, keyed `openrouter/<catalog id>`. It carries
  `litellm_provider`, `mode: chat`, base per-token costs, `max_input_tokens`,
  `max_output_tokens`, `supports_function_calling`, `supports_vision`, the
  reasoning capability flags, base cache costs, `tiered_pricing` from
  `pricing.tiers` and `off_peak_pricing` from `pricing.schedule`. It carries
  no `_meta`, rank, score, quality or provenance key. Tier ranges are
  `[0, t0]`, `[ti, ti+1]`, `[t_last, context]`; LiteLLM's upper bound is
  inclusive, so shared boundaries match OpenRouter's strict-greater tier
  rule.
- `litellm_steering.json` — keyed identically, plus `_meta` (schema 1,
  generated_at, source_revision, catalog_schema_version, rate_card_sha256,
  entries, warnings). Each entry carries the catalog `steering.provider`
  verbatim, `provider_strict` (one endpoint from `order[0]`, no fallbacks,
  `max_price` at the base per-1M prices, baseline quantization only),
  `provider_reasoning` (a copy of `provider` when `preferred` is non-null,
  reordered so endpoints advertising `reasoning_effort` come first, unknown
  capability next, and non-advertising endpoints last; `null` when
  `preferred` is `null`), and
  `reasoning` (`preferred` as `{"effort": ...}` or `null`, sibling
  `effort_basis` and `highest_supported`, model default, supported efforts,
  mandatory, `supports_max_tokens`). The literal `max` is preserved.
- `litellm.json` — LiteLLM's upstream map plus the fragment, compactly
  serialized. Keys only in the fragment are added whole. For an overlapping
  key the two price schedules are compared (resolving `tiered_pricing` and
  `*_above_<N>[k]_tokens` according to LiteLLM's lookup rules); equal prices
  keep upstream's richer entry, and a reviewed
  `web/litellm_collision_overrides.json` may resolve a conflict in favor of
  either the `fragment` or `upstream` entry. It is optional.
- `litellm_merge_status.json` — merge provenance, colliding keys, per-key
  collision details (resolution, price equality and differing fields),
  consecutive upstream fetch failures, and the report decision. Each detail
  carries `key`, `resolution` (`upstream`, `fragment` or `blocked`),
  `price_equal`, `overridden`, optional `note`, optional `override_reason`,
  and `differences` records with `field`, `from_tokens`, `model_compare` and
  `upstream`.

The rate-card hash is the exact-byte SHA-256 of the published fragment; the
steering `_meta` and the status carry it so the pair cannot drift. A hash
mismatch, key-parity drift, stale stamp or missing required artifact fails
the publish (`check_litellm`).

The merged map is isolated from the site. A failed or invalid upstream fetch
increments `upstream_fetch_failures`, keeps the previous map and reports at
three consecutive failures. An upstream key collision is resolved by price
first: if both base `input_cost_per_token` and `output_cost_per_token` are
present and agree, no rate-card price (including cache rates) is missing
upstream, every comparable tier price matches, and any off-peak schedule
agrees, the map is merged automatically and upstream's entry is kept. A
genuine price conflict freezes the previous map, keeps the fragment and the
site publishing, and reports immediately with the per-key differences, unless
`web/litellm_collision_overrides.json` records a reviewed resolution
(`fragment` or `upstream`) for that key. `web/report_litellm_merge.py`
deduplicates one `bug` issue titled "LiteLLM merged map needs attention"; the
workflow grants `issues: write` and runs the report step after deploy with
`continue-on-error`. When a later run deploys a rebuilt map
(`merged.status: ok` with `deploy-pages` succeeding, which passes
`--allow-close`), the report step closes that issue.
A frozen map's keys are allowed to differ from the current rate card; only an
`ok` map must be a superset. `web/publish.py` fetches the previous merged map
and status from the live site, the same way it fetches history and highlights.

Consumer notes and representation limits:

- **Loading the cost map:** `litellm_rate_card.json` is a fragment — LiteLLM
  rejects a custom cost map that is too small to be a full price list. Point
  `LITELLM_MODEL_COST_MAP_URL` at `https://model-compare.dev/litellm.json` (~3.5
  MB) in the proxy's process environment before startup (not under
  `environment_variables` in the proxy config), or merge upstream and the
  fragment yourself with `jq -s '.[0] + .[1]' upstream.json
  litellm_rate_card.json > merged.json` (a shallow union: overlapping keys are
  replaced whole by our entry). That manual union always keeps our entry; the
  published `litellm.json` keeps upstream's entry when the prices are
  equivalent, as described above. Verify loading via
  `GET /model/cost_map/source` and alert on `fallback_reason`, since LiteLLM
  silently falls back to its bundled map on fetch or validation errors.
- **Applying `litellm_steering.json` in a hook:** `litellm_steering.json` is
  pure data, consumed from a LiteLLM `CustomLogger.async_pre_call_hook`.
  Resolve the request alias to `openrouter/<id>`, select `provider` (allows
  fallbacks across eligible endpoints; strong preference, not a hard price cap)
  or `provider_strict` (single endpoint, no fallbacks, `max_price` capped at
  the base rate; fails when that endpoint is down), and pass it via
  `extra_body.provider`. Send `reasoning.preferred.effort` via
  `extra_body={"reasoning": {"effort": ...}}` — never use LiteLLM's top-level
  `reasoning_effort` for `max` (LiteLLM rewrites `max` to `xhigh`), and never
  send `none` when `reasoning.mandatory` is `true`. Deployment policy (`zdr`,
  `data_collection`, `require_parameters`) belongs in proxy or hook config, not
  in the published file.
- **Representation limits:** the fragment covers ranked candidates only (never
  filtered models), and candidate count moves with the live pool — read key
  count or `_meta.entries` rather than assuming a fixed size. LiteLLM can
  express only one off-peak rate level per model: a model with multiple
  distinct off-peak levels is published without `off_peak_pricing`, and a model
  with both long-context tiers and an off-peak schedule keeps its tiers and
  omits `off_peak_pricing`. Both cases are recorded in `_meta.warnings`.

On the published site the catalog is the ranking and timestamping authority.
It carries the ranking itself in `rankings`, and everything else projects it
or is checked against it: the `data.json` table rows are reordered to it (and
the build fails if the `--json` runs ranked different models), the
`history.json` tabs and the weekly highlights diff slice it, and
`web/publish.py` fails the run unless `best.txt` is `rankings.balanced[0]`.
The CLI and the catalog share one score function and one sort key in
`model_compare.py` rather than copies of either. `web/publish.py` runs
`--catalog` first to prime the shared caches, which makes the later
invocations very likely to rank the same inputs. It is not a guarantee:
degraded fetches (an empty discount map, no AA benchmark entries) are
deliberately never cached, so a later run may fetch fresh, different data.
The publish contract is fail-loud: such a mismatch makes `order_rows` or
`web/publish.py` fail the run, and the next run recovers on its own.
`data.json` is stamped with the catalog's `generated_at` (as is the
newest `history.json` snapshot), and `web/publish.py` fails the run when the
deployed artifacts' stamps disagree.

## Tests

A `pytest` suite covers the ranking logic (`test_model_compare.py` — input
coercion, candidate filtering, scoring math, discount parsing, Artificial
Analysis matching, effort parsing, reasoning metadata and depth selection)
and the site tooling (`web/` — the data builder, the
highlights generator, the preview script and the publish orchestrator), with
no network access (external calls are stubbed). Run it from the repo root:

```console
$ pytest
```

The recorded AA page-set fixture the thinking-depth design requires (spec
§13) is captured on the first keyed CI run, and the design's §5.1 live
effort table is re-verified against it then.

## Release checklist

1. Bump `VERSION` in `model_compare.py` so `--version` and the user agent
   match; it is the only release version — `web/publish.py` and
   `web/generate_highlights.py` carry no `VERSION` (the latter imports
   `HISTORY_SCHEMA_VERSION` from `build_site_data`, and
   `HIGHLIGHTS_SCHEMA_VERSION` stays 1). Then update the pinned literal in
   `test_model_compare.py::test_version_flag` (it exists precisely so a
   forgotten bump fails the suite).
2. Add a `CHANGELOG.md` entry dated today.
3. Run `pytest` (collects the root and `web/` suites).
4. `git tag -a vX.Y.Z -m "model-compare X.Y.Z"`, push main + tag.
5. `gh release create vX.Y.Z` with notes linking the pinned standalone
   download:
   `raw.githubusercontent.com/canonical/model-compare/vX.Y.Z/model_compare.py`.
6. Never rename the catalog `tool` literal or remove schema fields without
   bumping `schema_version`. The version gates are defined in three files —
   `model_compare.py` (`CATALOG_SCHEMA_VERSION`),
   `web/build_site_data.py` (`CATALOG_SCHEMA_VERSION`, `DATA_SCHEMA_VERSION`,
   `HISTORY_SCHEMA_VERSION`) and `web/publish.py` (`check_stamps`' pinned
   `data.json` version) — and move together.
