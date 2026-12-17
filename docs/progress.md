# Progress log

Dates and statuses are real; this file is the work queue record, not a report.

## 2026-12-17 — Day 19 (CI fix: XRANGE reply shape in the graceful-shutdown test)

Status: implemented locally; CI on the new commit pending observation

- CI run 49591437826 FAILED in exactly one split step: "Integration test
  3/3 - graceful shutdown". The other two real-service tests (worker crash,
  Postgres outage) passed, so connectivity and the runner loop are fine.
- Root cause: the graceful-shutdown test read the `logs.classified` XRANGE
  entry as `entries[0][1].items()`, i.e. as a dict — but real redis-py
  returns stream field sets as a LIST of (key, value) pairs, so `.items()`
  raised AttributeError only against real Redis. The unit FakeRedis returns
  dicts, which is why 234 unit tests never saw it. (Same
  fake-vs-real-reply-shape family as the earlier bytes-decode and nil-reply
  bugs; all caught by the integration tests doing their job.)
- Fix: a `_decode_xrange_entry` helper in the integration test accepts both
  shapes (dict or pair list) and decodes bytes keys/values. Test-only change;
  no production code behavior modified.
- Tests: 234 unit passing, lint, format, strict mypy green locally.
  CI on this commit is pending, not claimed passed. Once green, step 19
  (incident grouping + bounded LLM summaries) starts.

## 2026-12-15 — Day 17 (CI diagnosability: one integration test per CI step)

Status: implemented locally; CI on the new commit pending observation

- CI run 49579617241 (commit eb8221d) FAILED again, still only in the
  combined "Integration failure tests" step; the run summary does not expose
  the failing assertion or which of the three failure tests broke, and unit
  (234 passing), lint, format and strict mypy are all green locally.
- Change: the integration step is now split into one CI step per test
  (worker crash / Postgres outage / graceful shutdown). The failed step name
  in the next run summary then identifies the failing case directly, which
  is the only diagnosability lever available when run logs cannot be read
  from the supervisor's CI view. No source or test behavior changed, so no
  fix is claimed yet.
- Next: observe CI on this commit; fix the identified real-service
  divergence (with a unit regression fake) before starting step 19
  (incident grouping + bounded LLM summaries).

## 2026-12-15 — Day 17 (CI fix: nil XREADGROUP reply handling + diagnosability)

Status: implemented locally; CI on the new commit pending observation

- CI run 49348499615 (commit 29bc2a4) FAILED again, still only in the real
  Postgres/Redis integration step (lint + unit green); the run summary does
  not expose the failing assertion. Attacked the strongest real-redis-py
  divergence findable by inspection:
  - Blocking XREADGROUP timeouts come back as a nil reply (`None`) in
    redis-py, but every fake returned a list, so `read_batch` would crash
    iterating it. Fix: treat any falsy reply as "no messages" in
    `StreamConsumer.read_batch`; new unit regression test with a
    `NilReplyRedis` fake that returns None once, then the real batch.
  - CI integration step now runs with `-vv --tb=long -ra` so any remaining
    failure is diagnosable from the run log instead of being invisible.
- Tests: 234 unit passing (1 new). Lint, format, strict mypy green locally.
  CI on this commit is pending, not claimed passed. If the integration step
  still fails, the verbose output should give the exact assertion; if green,
  proceed to step 19 (incident grouping + bounded LLM summaries).


## 2026-12-14 — Day 16 (CI fix: outbox None payloads + missing consumer group)

Status: implemented locally; CI on the new commit pending observation

- CI run 49318263629 (commit aed7020) FAILED again, again only in the real
  Postgres/Redis integration step — exactly the class of bug unit fakes hide:
  - Root cause 1: parser outbox payloads carry `trace_context=None` when the
    upstream message has no trace context. redis-py's XADD rejects None field
    values, so `OutboxRelay.relay_once` raised DataError on every relayed
    batch in CI; the in-memory FakeStreamClient accepted None silently.
    Fix: the relay coerces None payload values to "" before XADD. The unit
    FakeStreamClient now mirrors redis-py by rejecting None, plus a
    regression test asserting the coercion.
  - Root cause 2: `run_worker_loop` never ensured the consumer group existed.
    Real Redis answers NOGROUP to XREADGROUP/XAUTOCLAIM on a missing group;
    the graceful-shutdown integration test calls run_worker_loop without a
    prior ensure_group. Fix: the loop calls `ensure_group(stream)`
    idempotently before reading, with a unit regression test on FakeRedis.
- Tests: 233 unit passing (2 new). Lint, format, strict mypy green locally.
- CI on this commit is pending, not claimed passed. Next: step 19 (incident
  grouping + bounded LLM summaries) once CI is green.

## 2026-12-14 — Day 16 (CI fix: bytes stream-name decode bug)

Status: implemented locally; CI on the new commit pending observation

- CI on 1d17a1c FAILED in the new integration step (real Postgres + Redis);
  lint and unit were green. Root cause: `StreamConsumer._decode` told the two
  reply shapes apart with `isinstance(entries[0][0], str)`, but redis-py
  without `decode_responses` returns XREADGROUP stream names as BYTES — so
  every real batch was misparsed as flat XAUTOCLAIM output. The unit fakes
  returned str keys and hid the bug; the integration tests caught it, which
  is exactly what they are for.
- Fix: shape detection is now structural (XREADGROUP payload is a list of
  (id, fields) pairs; XAUTOCLAIM payload is a field mapping), type-agnostic,
  with a `_as_str` helper for bytes stream names. New `BytesReplyRedis` fake
  in tests/unit/test_streaming.py reproduces real redis-py byte replies;
  regression test asserts the batch decodes correctly and acks normally.
- Tests: 231 unit passing (1 new). Lint, format, strict mypy green locally.
  CI on this commit is pending; once green, proceed to step 19 (incident
  grouping + bounded LLM summaries).

## 2026-12-14 — Day 16 (increment 18: shared runner, outbox relay in loops, integration failure tests)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit 01263ca (lint, unit, replay-acceptance,
  Postgres 16 migration validation), closing increments 15/16/17.
- Plan step 18 (graceful shutdown, batching, backpressure + integration
  failure tests). Ingest backpressure (429 + Retry-After), batching (batch_size
  in ConsumerConfig, 100/read) and worker backoff already existed; the gaps
  were the loop shape and the failure tests:
  - `logtriage_common/runner.py` `run_worker_loop`: one shutdown-aware loop
    shared by parser and classifier workers — read up to batch_size, ack after
    the handler's commit, drain the transactional outbox after every batch
    (previously outbox rows were written but nothing in the run loops relayed
    them — production streams would have stayed empty), periodic XAUTOCLAIM
    recovery pass, bounded backoff between failed batches, and on SIGTERM:
    finish the in-flight batch, ack it, drain the outbox with a pass cap so a
    dead Redis cannot hang shutdown. Both workers were rewired onto it; their
    `run_worker` now only builds the consumer, signal handlers and handler.
  - `tests/integration/test_worker_failures.py` (CI-only, skipped locally via
    `LOGTRIAGE_INTEGRATION=1` gate; skips itself if Postgres/Redis are
    unreachable): worker crash mid-run (pending messages claimed by a
    replacement consumer, full row count, nothing left pending, outbox relay
    publishes exactly one entry per event), Postgres interruption (failed
    batch stays pending without ack/DLQ, is claimed after recovery, commits
    exactly once), graceful shutdown (run_worker_loop with stop raised
    mid-flight: batch finished, acked, outbox drained to logs.classified,
    nothing stranded in Postgres).
  - `tests/unit/test_runner.py` (4 tests, FakeRedis + sqlite): process/ack/
    relay, transient failure retried via claim then recovered, graceful stop
    drains outbox after the in-flight batch, stale pending from a dead
    consumer claimed and processed.
  - CI: Redis 7 service + integration test step added; `asyncpg` added to dev
    extras for the async driver; classifier_worker added to mypy files (one
    latent strictness issue fixed with a cast, no behavior change).
- Tests: 230 unit passing (4 new) + 3 CI-gated integration tests. Lint,
  format, strict mypy green locally. CI on this commit is pending, not
  claimed passed; step 19 (incident grouping + summaries) next after
  observing CI.

## 2026-12-13 — Day 15 (increment 17: poison DLQ, backoff with jitter, redrive)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit e45f60e (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 16 (cost-vs-F1 frontier).
- Plan step 17 (retry policy with jitter, poison-message DLQ, XAUTOCLAIM
  recovery, safe redrive). XAUTOCLAIM claim-based recovery and attempt-bounded
  DLQ already existed in `libs/common/logtriage_common/streaming.py` (tested);
  this increment added the missing pieces:
  - `PoisonMessage`: a handler raising it dead-letters the whole batch
    immediately (attempt marker "poison") — spec rule that validation failures
    never enter the retry loop — and is acked so it cannot block the group.
  - DLQ provenance: every dead-letter entry now carries `_source_stream`
    alongside the existing `_attempts` / `_error`.
  - `redrive(client, dlq_stream, batch_size)`: reads DLQ entries with XRANGE,
    republishes each to its recorded source stream with bookkeeping fields
    stripped, then XDELs it. Entries without provenance are left in place
    (never blindly delete a foreign message). Partial failure keeps already-
    republished entries deleted (nothing lost) and propagates the error.
  - `backoff_delay(attempt, base, cap, jitter, rng)`: exponential backoff with
    additive jitter, capped at 30 s, injectable rng for deterministic tests.
    Both worker loops (parser, classifier) now sleep with bounded backoff on
    consecutive batch failures instead of spinning on a down database.
- Tests: 226 passing (8 new). Poison -> immediate DLQ + ack + no retry;
  redrive republishes to source with bookkeeping stripped and the redriven
  message is processable again; foreign entries skipped; empty DLQ; batch_size
  honoured; backoff exponential growth/cap, jitter bounds, never negative.
  Existing FakeRedis extended with xrange/xdel.
- Lint, format, strict mypy green locally. CI on this commit is pending and
  must be observed before step 18 (graceful shutdown + integration failure
  tests). Note: redrive is a library function; wiring it into an HTTP
  endpoint (POST /v1/dlq/redrive) comes with the query-api step 22.

## 2026-12-13 — Day 15 (increment 16: cost-vs-F1 frontier for the sweep; step 16 closed)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit 15f8afd (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 15 (eval command).
- Plan step 16 review: the validation-only tau sweep (`ml/tune_thresholds.py`),
  cache ablation, confusion matrices, unseen-template metrics and real
  provenance (dataset sha256, split sizes, model versions) already existed and
  were covered by tests. The remaining deliverable was the cost-vs-F1 curve.
- `ml/tune_thresholds.pareto_frontier`: cost-vs-F1 Pareto frontier derived
  from the measured sweep points — a point survives when no other measured
  point is both <= its cost and >= its macro-F1 (one strict). Deterministic:
  best point per cost level (highest F1, then lower tau), then strictly
  F1-increasing walk over ascending cost. Pure arithmetic over measured
  points; no new numbers. Exposed as `cost_f1_frontier` in
  `SweepResult.to_dict()` (eval.json) and rendered as a table in
  reports/eval.md ("plot these for the README chart").
- Tests: 218 passing (2 new). Frontier keeps only non-dominated points
  (cheapest / same-cost-higher-F1 / best-F1 cases, dominated same-F1-higher-
  cost removed), equal-cost duplicates keep the highest-F1 representative,
  empty/single input, serialization carries the frontier, markdown renders
  the frontier table.
- Lint, format, strict mypy green locally. CI on this commit is pending and
  must be observed before step 17 (retries, DLQ, XAUTOCLAIM, redrive).

## 2026-12-12 — Day 14 (increment 15: eval command, four approaches on one subset)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit 268c4b8 (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 14 (cascade + worker).
- `ml/eval.py`: evaluation command comparing baseline-only, embeddings-only,
  LLM-only and the cascade on the EXACT same rows (acceptance rule).
  - Default eligible subset is the golden set (indices from data/golden.json,
    validated to be inside the test split); `--subset full_test` evaluates
    every test row. Cheap models additionally run on the full test split when
    the headline subset is golden — stored in `full_test_cheap`, never mixed
    into the headline comparison.
  - Per approach: macro-F1, per-class P/R/F1, confusion matrix, unseen-template
    macro-F1 + row count (train templates computed via ml/templates), p50/p95
    per-line latency. LLM-only and cascade also report llm_calls and cost per
    1,000 lines taken from the clients' own accounting (0.0 unless a transport
    reports prices — no invented pricing); the cascade additionally reports
    stage shares and cache hits.
  - Cache ablation: run once with the template cache and once with
    `--no-cache`; quality must be identical, calls/cost differ.
  - `--mock-llm` wires a deterministic stub transport and is recorded as
    `mock_llm: true` in the report; without it an empty API key raises before
    any rows run, so a half-configured eval cannot produce fake numbers.
  - `make eval` target added (ARGS passthrough).
- Tests: 192 passing (10 new): identical-row counts across approaches, per-class
  + unseen-template metrics, stage shares / cost / calls per 1k, empty-row
  rejection, golden indices outside test rejected, unknown subset rejected,
  full_test subset leaves full_test_cheap empty, cache ablation (hits > 0 with
  cache, 1000 calls/1k without, equal macro-F1), build_llm key-or-mock rule,
  report JSON serialisation. No network, no real LLM.
- Lint, format, strict mypy green locally. Next: step 16 — validation-only tau
  sweep + cost/F1 curve, confusion matrices, unseen-template metrics and cache
  ablation in reports/eval.md with real dataset/model hashes.

## 2026-12-11 — Day 13 (increment 14: cascade routing + classifier worker)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit d90c109 (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 13 (LLM cache + budget).
- `ml/cascade.py`: three-stage routing — stage 1 accepts when calibrated max
  probability >= tau1; stage 2 when kNN vote share >= tau2; stage 3 otherwise,
  with the stage-2 neighbours as few-shot examples. Cache consulted before the
  LLM (key = template + model version + params fingerprint); the budget gate
  and the LLM client's breaker/fallback produce the deterministic stage-1
  label with `low_confidence=True` when stage 3 is unavailable. `CascadeDecision`
  carries full stage evidence (confidences, per-stage latency, cost, llm_calls,
  breaker/budget flags, cached flag) for the predictions row and eval report.
  Only successful LLM verdicts are cached — failures and fallbacks cannot
  poison the cache. tau1/tau2 are plain constructor parameters; tuning is the
  validation-only sweep (step 16).
- `services/classifier_worker/`: consumes logs.parsed per batch —
  idempotent predictions (INSERT ... ON CONFLICT DO NOTHING on the
  (event_id, model_version) unique key), new cache entries and outbox rows for
  logs.classified in ONE transaction, ack only after commit. The sync
  CacheStore protocol is bridged per batch: `prefetch_cache` loads existing
  llm_cache rows into a `_BatchCacheStore`, and `persist_cache_writes` flushes
  new verdicts inside the same transaction. Corrupt cache rows read as a miss.
  Missing stream fields raise poison so the batch dead-letters.
  `services/classifier_worker/build.py` wires the real artifacts (baseline
  joblib, kNN npz, classes.json, Z.ai LLM settings) and fails fast at startup
  on missing artifacts.
- Migration 0004: `llm_cache` re-keyed to the full cache_key PK (cache-only
  table; recreating it is safe). ORM + migration test updated; ADR 0004
  documents why the spec's (template_id, model_version) key alone would mask
  parameters that change the label, and that the hit-rate cost is measured in
  the eval cache ablation rather than assumed.
- ADR 0003 (cascade instead of LLM-only) and ADR 0004 (template cache +
  params fingerprint) written.
- Tests: 182 passing (16 new). Stage-1 shortcut, stage-2 vote acceptance,
  fall-through to LLM, cache hit skipping the call, params changing the key,
  budget block fallback, LLM failure fallback, tau validation, sklearn stage-1
  adapter; worker: predictions + outbox written, replay idempotent (one row
  per (event_id, model_version), one cache row per template, one LLM call per
  batch thanks to the per-batch cache), new model version writes a second
  prediction, poison payloads raise, payload shape.
- Lint, format, strict mypy green locally. Next: step 15 — evaluation command
  covering all four approaches on the same eligible subset.

## 2026-12-10 — Day 12 (increment 13: LLM cache + daily budget)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit b247e47 (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 12 (stage-3 LLM adapter).
- `ml/cache_budget.py`:
  - Cache key = SHA-256 over template_id, model_version and a canonical JSON
    fingerprint of the event's extracted parameters. Rationale: a template
    masks parameters that can change the label ("code <c>"); caching on
    template id alone would answer parameter-heavy templates with a single
    verdict. Params in the key cost hit rate on those templates — an explicit,
    measurable tradeoff over silently wrong cached answers. The eval report
    (step 16) will report cache hit rate and, in the ablation, the
    template-only-vs-params-keyed difference.
  - `CacheStore`/`SpendLedger` protocols so unit tests use in-memory fakes and
    the classifier worker (step 14) wires the Postgres-backed implementations;
    corrupt cache rows read as None, cache write failures are suppressed.
  - `Budget`: durable per-UTC-day spend ledger; `allow()` is False when the
    cap is reached or stage 3 is disabled (`daily_cap_usd <= 0` disables), so
    the demo cannot run up a bill; `status()` feeds the dashboard flag.
- Migration 0003 + `LlmSpend` ORM model: `llm_spend(day PK, cost_usd,
  llm_calls)`; the Postgres ledger must use an atomic upsert increment
  (multiple workers append concurrently) — wiring happens in step 14.
- Tests: 166 passing (15 new). Key determinism, params changing the key,
  param-order canonicalisation, template/model-version separation; roundtrip,
  corrupt rows (empty label, out-of-range / non-numeric confidence, missing
  label) reading as None, broken store not crashing `put_cached`; zero cap
  and disabled flag blocking stage 3, under-cap→blocked transition, day reset,
  status dict, shared-ledger visibility across two Budget objects (the
  property the Postgres ledger must preserve). Migration test extended to
  cover `llm_spend`.
- Lint, format, strict mypy green locally. Next: step 14 — cascade routing
  and the classifier worker (Postgres cache/ledger wiring, ADRs 3 & 4).

## 2026-12-09 — Day 11 (increment 12: stage-3 LLM adapter)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit dd79c4c (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 11 (stage-2 embeddings:
  `ml/embeddings.py` kNN over train-only labelled rows, `ml/build_index.py`
  artifact + optional Qdrant upload; MiniLM download deferred to CI/provisioned
  environments).
- `ml/llm.py`: stage-3 LLM adapter for any OpenAI-compatible provider — Z.ai
  by default (`base_url`/`model`/`api_key` from `LOGTRIAGE_LLM_*` env; no
  OpenAI key). The `openai` dependency is imported lazily; unit tests run
  without it and without network, using a scripted `Transport` stub.
  - Verdict output validated with Pydantic (`label`, `confidence` 0-1,
    `reason`); a hallucinated label outside the class list is a failure and
    never reaches the pipeline.
  - Retry design: transport errors (timeout, connection, missing key) retry
    up to 2 times (10 s timeout), then fall back to the stage-1 label with
    `low_confidence=True`. Invalid *output* (bad JSON, wrong label) is
    terminal and not retried — the same prompt would return the same answer,
    so retrying only spends money.
  - Circuit breaker: N consecutive failed classify calls open stage 3 for a
    cooldown (default 5 failures / 60 s); after cooldown one probe call is
    allowed and failure re-opens. When open, zero LLM calls happen and the
    caller gets the deterministic stage-1 fallback immediately.
  - Prompt carries candidate labels and stage-2 kNN neighbours as few-shot
    examples; missing api_key degrades to fallback rather than raising.
- Tests: 151 passing (13 new). Schema bounds, success path with prompt
  content, neighbour few-shot, transport-retry-then-success, terminal invalid
  output (1 call, no paid retry), hallucinated label fallback, retry
  exhaustion, breaker open (0 calls) / half-open after cooldown / re-open on
  probe failure / close on success, missing api_key fallback, default
  settings point at the Z.ai-compatible endpoint with 10 s timeout and 2
  retries.
- Lint, format, strict mypy all green locally. Next: plan step 13 (template
  cache + daily budget accounting), then the cascade worker (step 14).

## 2026-12-08 — Day 10 (increment 10: stage-1 baseline model)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit 8a14cb5 (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 9.
- `ml/baseline.py`: stage-1 baseline — TF-IDF word (1–2) + char_wb (2–5)
  FeatureUnion → LogisticRegression(class_weight="balanced"), wrapped in
  CalibratedClassifierCV with a PredefinedSplit: train rows marked -1, all
  validation rows fold 0, `ensemble=True`. This keeps exactly ONE fitted
  estimator, fit on train rows only, with probabilities calibrated on the
  later-in-time validation rows — random CV folds or `ensemble=False` (which
  refits on ALL rows) would leak validation/future data into the model.
  Features come solely from `BglRecord.text`, which the BGL loader builds
  AFTER the label/kind fields, so the label cannot enter the feature space.
- `ml/train_baseline.py` CLI: parse BGL file, time split, fit, save artifact
  + `baseline-<version>.json` metadata + `baseline-current.json` pointer.
  Test rows are never touched by this command — no test-based tuning path.
- Model versioning: model_version = SHA-256 of artifact bytes + class list +
  split sizes + vectorizer params (first 16 hex chars); deterministic for the
  same data/params, changes when data changes (tested).
- Val metrics recorded at train time only (accuracy, macro-F1, per-class
  P/R/F1, p50/p95 single-line predict latency). Test evaluation is deferred
  to the eval command (plan step 15), so the numbers reported later are
  measured once against the held-out set.
- `scikit-learn` + `joblib` moved into the dev extra so the default unit suite
  covers the baseline (heavy deps — sentence-transformers, qdrant, openai —
  stay in the `ml` extra, not installed here).
- Tests: 128 passing (9 new). Feature text is label-free identity, predict
  proba shape/normalization, perfect val accuracy/macro-F1 on a separable
  synthetic set, per-class metrics and latency fields, exactly one inner
  estimator fit on train rows, deterministic model_version, version changes
  when train data changes, save/load round-trip reproduces predictions and
  metadata, rejection of empty splits, length mismatch and labels outside the
  class list.
- Lint, format, strict mypy (sklearn/joblib added to the
  ignore-missing-imports override; sklearn is not stubbed) all green locally.
  CI on this commit must be observed before the next increment (plan step 11:
  Qdrant kNN embedding stage — heavy model download must happen in CI, not on
  this VM).

## 2026-12-07 — Day 9 (increment 9: time split, leakage report, golden set)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit 8baf1af (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 8.
- `ml/templates.py`: template extraction for leakage analysis — numbers, hex
  words, quoted/angle-bracketed values and key=value pairs are masked to
  `<*>`, applied repeatedly until stable so overlapping patterns (e.g. a
  decimal inside key=value) fully normalize. Deterministic; used only for
  template identity across splits, not as a model feature.
- `ml/splits.py`:
  - `time_split`: indices sorted by `(timestamp_epoch, input order)`, first
    70% train, next 15% val, last 15% test. Stable sort on ties makes the
    split deterministic for the same input; empty input raises.
  - `leakage_report`: counts test lines and distinct templates whose template
    also appears in train — the numbers that the eval report must carry
    (metrics on unseen templates reported separately, per plan step 15/16).
  - `select_golden_set`: stratified-by-class sample of the TEST split only,
    fixed seed 42, largest-remainder proportional allocation so the total is
    exactly the requested size; deterministic and reproducible.
- `ml/select_golden.py` CLI: writes `data/golden.json` with row fields,
  source-file SHA-256 (provenance), seed, size and `"reviewed": false`.
  No script can flip `reviewed`; that is the owner's manual step.
- `docs/golden-set-review.md`: manual-review checklist. It states explicitly
  that NO human has reviewed the golden set yet and no result may be called
  "hand-checked" until the checklist is completed and dated by the owner —
  per the rule against falsely claiming 300 hand-checked lines.
- Tests: 119 passing (16 new). Template normalization/idempotency, split
  proportions (700/150/150 on 1,000), out-of-order input still splits by
  time, tie determinism, disjoint coverage, empty input, leakage seen/unseen
  counting including shared-template detection via normalization, golden-set
  size, test-only membership, determinism, proportional stratification
  (80–95/100 normal on a 9:1 mix), too-large size rejection; CLI payload
  contents, provenance hash, reproducibility, unparseable-file error.
- Lint, format, strict mypy all green locally. CI on this commit must be
  observed before increment 10 (TF-IDF baseline).

## 2026-12-07 — Day 9 (increment 8: BGL loader + class mapping)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit 79a1c8c (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 7.
- `ml/bgl.py`: BGL line parser. The leading alert category ("-" = normal) and
  the alert-kind field are captured as the LABEL and excluded from `text`,
  which is the feature string every model will see — the no-label-leakage rule
  is enforced at the load boundary, not trusted to downstream stages. Node id
  maps to `device-<node>` (device framing). Unparseable lines return None
  rather than guessing; lowercase tokens are not treated as alert categories.
  No real Loghub data is committed; tests use synthetic BGL-shaped fixtures.
- `ml/classes.py`: top-K alert categories by count kept as-is, the rest merged
  into `other_alert`, `normal` always kept. Tie-break is alphabetical so two
  runs produce identical classes. `save/load_class_map` round-trip
  `ml/classes.json` (classes, raw->final mapping, raw counts, top_k);
  `apply_class_map` maps unseen labels to `other_alert` defensively.
- `ml/prepare_data.py` CLI: parse a BGL file, build the class map, write
  `classes.json` + `manifest.json` with source name, SHA-256 of the source
  file (provenance), class list, raw and final counts. No split, leakage or
  golden-set logic here — that is increment 9 (time-based split, leakage
  report, golden set + manual-review checklist).
- Tests: 103 passing (18 new). Parser: label resolution, label/kind/node
  stripped from feature text, device mapping, unparseable lines, lowercase
  tokens, file roundtrip with blank/garbage lines skipped. Class map: top-K
  merge, deterministic tie-break, normal never merges, save/load round-trip,
  unknown label fallback, parametrized mapping. CLI: classes.json +
  manifest content (sha256 length, counts consistency, normal label), empty
  input errors, output directory created.
- mypy strict extended to `ml/`. Lint, format, types, unit tests all green
  locally; CI on this commit must be observed before increment 9.

## 2026-12-06 — Day 8 (increment 7: Drain3 parser worker)

Status: implemented locally; CI on the new commit pending observation

- CI confirmed green on commit d757485 (lint, unit tests, replay-acceptance,
  Postgres 16 migration validation), closing increment 6.
- `services/parser_worker/parser.py`: Drain3 template mining. drain3 0.9.11
  does NOT mask numbers by default, so digit-bearing tokens are masked to
  `<*>` BEFORE mining — a fresh cluster's stored pattern is then deterministic
  and independent of insertion order (no "first line wins" artifacts across
  workers). Template id = SHA-256 of the pattern text, so any worker instance
  maps the same template to the same row. `extract_params` aligns masked raw
  tokens against pattern slots and returns nothing on token-count drift (a
  wrong param value is worse than no params).
- `services/parser_worker/worker.py`: `persist_batch` writes events (INSERT ...
  ON CONFLICT DO NOTHING on event_id), upserts templates bumping `count` only
  for newly inserted events, and adds outbox rows to `logs.parsed` — all in one
  transaction; the worker acks only after commit. Malformed stream payloads
  (missing event_id/raw/device_id/ts) raise so the message dead-letters instead
  of looping. `run_worker`: consumer-group loop with SIGTERM/SIGINT graceful
  shutdown (finishes the current batch, then exits).
- Dialect note: `ON CONFLICT DO NOTHING/UPDATE` is dialect-specific; the
  postgresql and sqlite insert constructs are selected from the session bind so
  unit tests run on in-memory sqlite with identical semantics.
- Tests: 85 passing (13 new). Parser: same line ⇒ same template id, SHA-256 id
  derivation, different messages ⇒ different templates, param extraction and
  slot alignment, no-guess on token drift, 50 heartbeat lines collapse to one
  template. Worker persistence (sqlite): double replay leaves exactly 2 unique
  events with counts not doubled and only ONE outbox payload per event,
  same-batch duplicate event ids count once, missing-field poison raises,
  outbox payloads carry parsed fields. This pins the DB-level Weekend-1
  acceptance behavior in unit form; the full 2,000-line double-replay against
  Postgres stays an integration-test item (not claimed as measured).
- mypy strict now covers `services/parser_worker` with `explicit_package_bases`
  + `mypy_path=libs/common`. Lint, format, types, unit tests all green locally.

## 2026-12-05 — Day 7 (increment 6: simulator + ADRs 1 & 2)

Status: implemented locally; CI pending observation on the new commit

- CI confirmed green on commit 5f823f5 (lint, unit tests, Postgres 16 migration
  validation), closing increment 5 and the migration fix.
- `simulator/replay.py`: replays a BGL-format log file against
  `POST /v1/logs` at `--rate` lines per second (absolute schedule, catches up
  instead of drifting; `--burst` skips pacing). Deterministic injection — a
  seeded arithmetic progression, not `random` — adds ~5% duplicates (verbatim
  re-send ⇒ same event_id) and ~1% malformed lines (invalid timestamp ⇒
  rejected per-line at ingest). Source batch size is 460 so injected lines
  never exceed the API's 500-line cap (a whole-batch 422 would otherwise break
  the acceptance check). BGL epoch timestamps are normalized to ISO-8601 UTC;
  labels are NOT stripped here — that is the ml loader's job (step 8 rule).
  `--dry-run` reports injection counts without HTTP.
- `scripts/replay_acceptance.py` + `make replay-acceptance` + a CI step:
  generates a 2,000-line BGL-shaped sample, runs batch preparation twice,
  asserts byte-identical output and exactly one canonical event id per
  distinct source line (duplicates collapse, malformed lines rejected). This
  is the deterministic part of the Weekend-1 acceptance criterion; the full
  DB-level check (exactly 2,000 events after double replay) needs the parser
  worker and stays an integration test — not claimed as measured.
- Tests: 72 passing (16 new). Injection determinism/seed sensitivity, duplicate
  verbatim-copy property, malformed timestamp, rate counts at 5%/1% on 1,000
  lines, batch cap vs API limit, node→device mapping, pacing math, HTTP batch
  posting with API key via a stubbed transport, dry-run counts. Coverage notes:
  `send_batch` error paths (non-202, transport errors) are exercised via the
  stub; the retry/error counters are asserted for the happy path.
- ADRs written: `docs/adr/0001-redis-streams.md` (options, switching point at
  ~10k lines/s, AOF persistence requirement) and
  `docs/adr/0002-at-least-once-idempotency.md` (ack-after-commit, outbox
  hand-off, per-table idempotency keys, LLM cache caveat).
- mypy strict now covers `simulator/` (11 files). Lint, format, types, unit
  tests all green locally. Weekend-1 remaining after this: parser-worker with
  Drain3 (plan step 6) then the full double-replay acceptance.

## 2026-12-05 — Day 7 (increment 6 fix: CI migration regression)

Status: fix pushed; Postgres migration validation rerun pending on the new
commit

- CI on commit a35ae38 failed only at "Validate migrations against Postgres 16".
  Root cause: migration 0001's `downgrade()` dropped the `outbox` table and its
  index, which are created by migration 0002 — so `alembic downgrade base`
  after `upgrade head` failed. The outbox drop already lives (correctly) in
  0002; removed the duplicated lines from 0001.
- Local checks: 55 unit tests, ruff check/format, strict mypy all green. The
  Postgres migration step runs only in CI; it must be observed green on the new
  commit before counting this fix done and resuming plan step 7 (simulator +
  ADRs 1/2).


## 2026-12-05 — Day 7 (increment 5: stream consumer + transactional outbox)

Status: implemented locally; CI on a35ae38 failed, see fix above

- CI confirmed green on commit 6f51ad3 (lint, unit tests, Postgres 16 migration
  validation), closing increment 4.
- `libs/common/logtriage_common/streaming.py`: `StreamConsumer` over Redis
  consumer groups — idempotent `ensure_group` (BUSYGROUP-safe), batched
  `XREADGROUP` reads, ack strictly after the caller's handler (which commits
  its own Postgres transaction) succeeds, `XAUTOCLAIM` recovery of stale
  pending messages, and DLQ routing after `max_attempts` failures with the
  original payload, `_attempts` and `_error` fields. Attempt counters are
  in-memory per consumer; retries flow through claim-after-idle, matching how
  a crashed worker's pending entries are recovered.
- `libs/common/logtriage_common/outbox.py` + `outbox` table (migration `0002`
  with partial index on unrelayed rows): transactional outbox for the
  DB→stream hand-off. Workers write outbox rows inside their result
  transaction; the relay publishes pending rows in id order, then marks them.
  Crash windows: uncommitted = nothing published; published-before-mark =
  replay, which is safe because consumers dedupe on event_id. This is the
  durable hand-off the at-least-once design requires; ack-after-commit alone
  does not cover the DB-to-stream boundary.
- Dev extra now includes `sqlalchemy[asyncio]`, `aiosqlite` and `greenlet` so
  the relay runs against in-memory sqlite in unit tests.
- Tests: 55 passing (13 new). Streaming: ack-after-commit ordering (message
  still pending inside the handler), failure keeps messages pending across
  claims, DLQ entry content after 5 attempts, claim + reprocess of stale
  messages, empty reads, read-failure propagation. Outbox: ordered publish,
  no double publish after relay, batching, rollback publishes nothing, and an
  explicit test documenting the publish-before-mark replay window.
- Lint, format, strict mypy clean. CI must be observed green before
  increment 6 (parser worker with Drain3).


## 2026-11-29 — Day 1 (increment 1: repository skeleton)

Status: done (agent run)

- Replaced placeholder `pyproject.toml`: removed a bogus `calibrated-ml`
  dependency and heavyweight ML deps from core install (now optional extras:
  `ml`, `web`, `db`), kept dev toolchain.
- Added `libs/common/logtriage_common/__init__.py`: canonical event identity
  (SHA-256 over device-separated fields), timestamp normalization to UTC,
  validation rules. Unit tests cover determinism, delimiter ambiguity, timezone
  normalization, duplicates, and invalid inputs.
- Added AGENTS.md, MIT LICENSE, Makefile (`lint`/`test`/`check`), GitHub Actions
  CI (lint + unit tests on pushes to agent/logtriage and PRs), `docs/spec.md`
  summarizing targets vs measurements, this progress log.
- First agent run on this date was blocked: Z.ai returned HTTP 429 after bounded
  retries; its uncommitted pyproject was preserved.
- Second agent run on this date: the previous run's saved work was verified and
  completed. Removed stale `tests/unit/test_event_id.py.tmp_imports`. All 10 unit
  tests pass (`pytest`: deterministic id, duplicates, device separation, delimiter
  ambiguity, UTC/offset/naive timezone normalization, invalid inputs, validation
  limits). `ruff check` and `ruff format --check` passed locally. The first CI run then exposed a missing PEP 561 marker; the setup follow-up adds `py.typed` and reruns types before pushing.

## 2026-11-30 — Day 2 (increment 2: event schema + common settings)

Status: implemented and verified locally; controller publication pending

- Split `logtriage_common` into `identity.py`, `schemas.py`, `settings.py`;
  package re-exports kept stable.
- Acted on the operator note: `compute_event_id` now hashes the *stripped*
  device id returned by `validate_device_id`, so `"node-1 "` and `"node-1"`
  produce one event id; whitespace identity is covered by a dedicated test.
- Added Pydantic v2 wire schemas: `LogLineInput`, `LogBatchInput` (cap 500,
  `extra="forbid"`), `LogBatchResponse` with per-line `RejectedLine` reasons,
  `StreamEvent` (with trace-context field for later OTel propagation), and
  `split_batch` for per-line validation with rejection indices.
- Added `CommonSettings` (pydantic-settings, `LOGTRIAGE_` env prefix): Redis,
  Postgres URLs, batch cap, stream backpressure limit, static API key,
  retry/DLQ knobs.
- Tests: 17 passing — event identity (determinism, duplicates, delimiter
  ambiguity, timezone normalization, whitespace-stable device id, malformed
  inputs) and schemas/settings (event-id consistency with identity module,
  per-line rejection indices, batch cap, env override). Lint, format and
  strict mypy clean locally. The agent stopped at its token safety limit before
  publication; the controller independently verified all 17 tests, lint, format
  and types. CI must be checked after publication.

## 2026-12-01 — Day 3 (increment 3: Compose + Postgres schema + Alembic)

Status: implemented and verified locally; CI (including real Postgres migration
validation) pending on the new commit

- `libs/common/logtriage_common/db.py`: SQLAlchemy 2.0 models for all six spec
  tables (events, templates, predictions, incidents, feedback, llm_cache) with
  the spec's indexes and the idempotency constraints: unique
  `(event_id, model_version)` on predictions, composite PK
  `(template_id, model_version)` on llm_cache, `event_id` PK on events.
- Alembic: `alembic.ini`, `migrations/env.py` (URL from
  `LOGTRIAGE_DATABASE_URL` via settings) and initial migration `0001`
  (upgrade + full downgrade).
- `infra/docker-compose.yml`: Postgres 16, Redis 7, Jaeger (OTLP enabled) with
  healthchecks; Makefile gained `up`/`down`/`migrate` targets. Docker is not
  available on this VM, so the compose stack itself is exercised in CI only.
- CI: new "Validate migrations against Postgres 16" step using a Postgres
  service container — `alembic upgrade head`, asserts all 6 tables exist, then
  `downgrade base` + `upgrade head` again. Dev extra now includes
  sqlalchemy/alembic so the default unit suite can check schema consistency
  locally without drivers.
- Tests: 28 passing (11 new: metadata table set, migration coverage per table,
  idempotency constraints, incident index). Lint, format and strict mypy clean.
- Not yet verified: the CI migration job itself — must be observed green on
  the pushed commit before counting Weekend 1's schema item as done.

## Remaining work

## 2026-12-04 — Day 6 (increment 4: ingest-api)

Status: implemented and verified locally; CI on the new commit pending
observation

- CI confirmed green on commit 8379142 (including the real Postgres 16
  migration job), closing increment 3.
- New `services/ingest_api` FastAPI app: `POST /v1/logs` with static
  `X-API-Key` auth, batches capped at 500 (`422` on violation), per-line
  validation via `split_batch` with exact rejected indices/reasons, canonical
  event ids, and pipelined XADD into `logs.raw`. Backpressure returns `429`
  with `Retry-After` when XLEN exceeds the limit; Redis failure returns `503`
  so producers retry instead of assuming success. `GET /healthz` liveness.
- New `RawStreamPublisher` shared enqueue path; duplicate lines are enqueued
  with identical event ids (dedup stays with the DB, per ADR 2 plan).
- Dependency notes: FastAPI pinned `<0.130` because newer versions ship
  native OTel telemetry that conflicts with opentelemetry-api 1.46 in the test
  suite (`get_logger` signature mismatch); fastapi/httpx/redis added to the
  dev extra so unit tests run without the `web` extra. One real behavior fix
  surfaced by tests: `validate_raw_line` now rejects whitespace-only lines.
- Tests: 42 passing (12 new ingest-API tests with a fake Redis: auth, batch
  limits, malformed-line isolation, duplicate event ids, backpressure 429 +
  Retry-After header on the error response, Redis outage 503). Lint, format,
  strict mypy clean. CI must be observed green before increment 5
  (consumer abstraction / durable hand-off).

## 2026-12-03 — Day 5 (CI regression fix, closing increment 3)

Status: fixed locally; CI on the new commit pending observation

- The 2026-12-02 push failed CI with **zero jobs executed**. Root cause: the
  Postgres `services:` block was nested inside `steps:` — GitHub Actions only
  accepts service containers at the job level, so the workflow file failed to
  parse. Local unit/lint/format/types were all green, confirming the workflow
  was the only broken part.
- Fix: moved `services:` and `LOGTRIAGE_DATABASE_URL` to the job level of
  `ci.yml`; the migration-validation step keeps the committed
  `scripts/check_migrations.py` (no inline `python -c` for the check).
- Added a unit-test regression guard asserting `services:` sits between the
  `test:` job and `steps:` in the workflow (would have caught this failure).
- Local verification before push: 30 unit tests pass, `ruff check`,
  `ruff format --check`, strict `mypy` clean. CI on the fixed commit must be
  observed green (including the real Postgres migration job) before counting
  increment 3 done and starting increment 4 (ingest API).


Next: increment 5 — Redis Streams consumer abstraction (groups, ack
boundaries, trace-context carriage) and a durable DB-to-stream hand-off. No
streaming, model, throughput or deployed-demo targets have been measured yet.

Setup review also removed accidentally staged Python bytecode. Generated files remain ignored locally and in the repository.

CI path fix: mypy now checks the source directory explicitly, so a clean runner does not depend on editable-install package discovery.

Editable imports: the Hatch development source directory is explicit, and CI invokes pip/tools through the selected Python and checks the installed import before tests.
