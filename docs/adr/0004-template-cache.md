# ADR 0004: Caching LLM answers per template (plus params fingerprint)

Date: 2026-12-11 · Status: Accepted

## Context

Stage 3 is the expensive stage, but BGL traffic collapses to a few hundred
templates. The spec caches LLM verdicts keyed by (template_id, model_version)
so repeats are free and reports the cache hit rate.

The risk: a template like `reboot of node <n> failed, code <c>` masks parameter
values that can change the correct label. Caching on the template alone would
return one answer for every variant — fast, but silently wrong for some of
them, and a wrong verdict would be sticky because it is cached.

## Options

1. **Template + model_version key (spec as written).** Maximal hit rate,
   measurable wrongness on parameter-heavy templates.
2. **Template + model_version + params fingerprint.** Exact key; hit rate
   drops for parameter-heavy templates but every cached answer matches the
   line it is reused for.
3. **No cache.** Correct, but the LLM cost target (cascade under 20% of
   LLM-only cost) becomes much harder.

## Decision

Option 2, with the tradeoff measured rather than assumed: the eval's cache
ablation runs the cascade with and without the cache on the same rows and
reports hit rate, cost per 1,000 lines and macro-F1 for both. If the ablation
shows the fingerprint costs more F1 than it saves in wrong cached verdicts,
the key can be relaxed for specific templates — that change would be made on
evidence from the ablation, not by default.

The database key lives in the `llm_cache` table (migration 0004), keyed by a
SHA-256 over template + model version + canonical params JSON; template and
model version stay as columns so hit rates per version are measurable.

## Consequences

- Only successful, validated LLM verdicts are cached; failures and fallbacks
  never enter the cache, so an outage cannot poison it.
- A cache row is an optimisation, never a correctness dependency: read or
  write failures degrade to an uncalled LLM, not a broken pipeline.
- Cache entries are per model_version; redeploying a new model does not
  inherit stale verdicts.
- The demo's daily budget cap is enforced upstream of the cache and of the
  provider, so the cache cannot circumvent the spend limit.
