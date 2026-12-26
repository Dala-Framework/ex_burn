# Tasks

## 1. Runtime and NIF error contract hardening

- [x] 1.1 Add/adjust runtime error normalization so `ExBurn.Runtime` returns `ExBurn.Error` with operation identity and preserved underlying reason/context for adapter failures, and verify with unit tests covering adapter-raised and NIF-style failures.
- [x] 1.2 Wrap `ExBurn.Nif`/`ExBurn.Runtime.BurnNif`/`ExBurn.NifHelper` failure paths to include operation and safe call-context details (no tensor payloads) while preserving public return/signature contracts, and verify with targeted tests for error shape/message context.
- [x] 1.3 Improve Rust NIF failure messages for representative invalid-shape/dtype/unsupported cases (keeping NIF function names/signatures stable) and verify with `cargo check` and existing Elixir NIF tests.

## 2. Backend and defn dispatch error consistency

- [x] 2.1 Normalize backend dispatch/operation failures to raise structured `ExBurn.Error` with operation context (including unsupported ops and fallback failures), and verify with backend tests asserting error op/context.
- [x] 2.2 Normalize defn compiler dispatch/evaluation failures to raise structured `ExBurn.Error` with operation context for unsupported/failed expressions, and verify with defn compiler tests asserting error op/context.

## 3. Backend/defn hot-path round-trip reduction

- [x] 3.1 Optimize backend hot paths to avoid unnecessary Nx `to_nx`/`from_nx`/binary round trips on supported direct runtime paths (keeping fallbacks for unsupported cases), and verify existing backend tests pass.
- [x] 3.2 Optimize defn compiler hot paths to reduce redundant tensor wrapping/materialization on supported execution paths while preserving results, and verify existing defn compiler tests pass.

## 4. Benchmark and integration verification

- [x] 4.1 Add/update a focused benchmark script under `bench/` for representative backend/defn hot paths and document the run command in the script header/comments, verifying the benchmark runs with `mix run`.
- [x] 4.2 Run targeted tests for touched modules and `mix format --check-formatted`, then run the benchmark command and record observed baseline/after output summary, verifying commands complete (or report pre-existing unrelated failures).
