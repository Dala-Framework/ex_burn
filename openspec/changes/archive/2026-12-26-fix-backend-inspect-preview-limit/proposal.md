# Proposal

## Why

`ExBurn.Backend.inspect/2` shows a full data preview for tensors larger than the intended preview limit when `Inspect.Opts` provides a larger default limit (e.g. Elixir 1.20 defaults to 200). This causes noisy/incorrect inspect output and a failing test (`backend_callbacks_test.exs` "large tensors omit the preview").

## What Changes

- Fix backend tensor inspect preview limiting so large tensors omit the inline data preview while small tensors still include it.
- Make preview limiting robust to `Inspect.Opts` default limits (no API changes).
- Add/keep test coverage for the inspect preview behavior.

## Capabilities

### New Capabilities
- `tensor-inspection`: Defines inspect preview behavior for ExBurn-backed tensors (small previews shown, large previews omitted).

### Modified Capabilities
<!-- None. -->

## Impact

- Affected code: `lib/ex_burn/backend.ex` (inspect implementation).
- Affected tests: `test/backend_callbacks_test.exs` (existing failing case) and any inspect-related coverage.
- APIs: no public API/signature changes.
