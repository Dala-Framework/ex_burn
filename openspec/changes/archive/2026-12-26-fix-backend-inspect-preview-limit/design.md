# Design

## Context

See `proposal.md` for motivation. `ExBurn.Backend.inspect/2` currently derives the preview limit from `Inspect.Opts`/keyword options and defaults to 50, but Elixir 1.20 `Inspect.Opts` defaults to a larger limit (200). The implementation compares element count to that limit, so a 150-element tensor is treated as previewable and emits a full `data:` preview.

## Goals / Non-Goals

**Goals:**
- Restore/ensure large tensor inspect omits inline preview.
- Keep small tensor inspect previews.
- Keep implementation local to inspect logic with no API changes.

**Non-Goals:**
- Changing overall inspect format beyond preview omission/inclusion behavior.
- Changing tensor printing for other backends.

## Decisions

### 1. Cap preview limit to ExBurn's intended preview size
**Decision:** Use an effective preview limit of `min(inspect_limit, 50)` (or equivalent constant) when deciding whether to show inline data. This keeps existing behavior for small tensors and prevents larger default inspect limits from forcing huge previews.

**Rationale:** Minimal, preserves test/UX intent, and respects smaller caller-provided limits.

**Alternatives considered:**
- *Ignore Inspect.Opts limit entirely*: breaks callers that pass smaller limits. Rejected.
- *Change test to match Elixir 1.20 default*: would codify noisy output. Rejected.

## Risks / Trade-offs

- [Callers expecting previews for 51-200 elements under Elixir 1.20 defaults] → Acceptable; preview remains for <=50 and metadata is still shown.

## Migration Plan

1. Update `ExBurn.Backend.inspect/2` preview limit calculation.
2. Run `test/backend_callbacks_test.exs` inspect cases (and targeted backend tests).
3. Rollback by reverting the single inspect change if needed.
