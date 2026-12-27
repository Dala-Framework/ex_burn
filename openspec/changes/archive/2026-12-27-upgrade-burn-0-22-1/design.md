# Design

## Context

ExBurn's native layer (`native/ex_burn_nif`) is pinned to Burn 0.21.0 and exposes tensor ops via Rustler NIFs. Burn 0.22.0 removed backend generics and changed tensor/device/module APIs; 0.22.1 is the patch target. ExBurn's Elixir side exposes tensor ops, model/training helpers, and an optional CubeCL bridge. See proposal.md for motivation and `specs/*/spec.md` for requirements.

## Goals / Non-Goals

**Goals:**
- Migrate the native NIF to Burn 0.22.1 while preserving existing public behavior.
- Add selected new math/activation/loss operations (scope A) with ExBurn-style APIs.
- Add LoRA/QLoRA support for supported ExBurn model/layer paths (scope B).
- Add parameter groups and multi-optimizer training (scope C).
- Add graph-capture support where the runtime can provide it, with clear unsupported behavior (scope D).

**Non-Goals:**
- Rewriting ExBurn into a full Burn Rust Module graph mirror.
- Guaranteeing LoRA/QLoRA/graph capture on every backend; unsupported paths return explicit errors.
- Changing existing public API signatures/semantics except additive APIs and documented unsupported-case errors.

## Decisions

### 1. Burn 0.22.1 migration as a mechanical-first refactor
- **Decision:** Upgrade all Burn crates/Cargo.lock to 0.22.1, then adapt NIF code to the new API (tensor type/device selection, autodiff entrypoints, backend type aliases) before adding features.
- **Rationale:** 0.22 removes `B: Backend` generics; mixing migration with features will obscure regressions.
- **Alternatives:** Pin to 0.21.x (rejected: does not meet request). Partial upgrade (rejected: crate versions must align).

### 2. Preserve NIF/Elixir API contracts
- **Decision:** Keep existing NIF function names/signatures and existing Elixir wrappers stable; add new functions for new ops/features.
- **Rationale:** Satisfies public-api-compatibility and reduces downstream breakage.
- **Alternatives:** Rename APIs to match Burn 0.22 names (rejected: unnecessary breaking change).

### 3. New ops follow existing tensor-op pattern (scope A)
- **Decision:** Implement selected ops as native tensor operations (Rust NIF) plus Elixir wrappers in the same modules used today (NIF/Backend/BurnBridge/Model.Loss as appropriate). Candidate set: `hypot`, `mish`, `silu`/`swish`, `log_sigmoid`, `hard_tanh`, `rrelu`, `threshold`, and selected distance/loss ops confirmed against Burn 0.22.1.
- **Rationale:** Matches current architecture and keeps behavior testable.
- **Alternatives:** Implement in pure Elixir/Nx only (rejected: bypasses native runtime capability).

### 4. LoRA/QLoRA as ExBurn adapter layer (scope B)
- **Decision:** Implement LoRA adapters at the ExBurn model/training layer for supported linear/dense-style parameters (base weight frozen by default, trainable A/B adapter params, configurable rank/alpha/dropout). QLoRA uses quantized base weights only when the active Burn backend/runtime exposes a supported path; otherwise return an unsupported-capability error.
- **Rationale:** ExBurn does not currently expose Burn's Rust Module derive graph; an ExBurn-layer adapter is feasible without a full framework rewrite.
- **Alternatives:** Full Burn Module/derive integration in Rust (rejected for now: large architectural rewrite). Omit QLoRA (rejected: user selected E).

### 5. Parameter groups/multi-optimizer in training coordinator (scope C)
- **Decision:** Extend training config to accept parameter groups and one-or-more optimizer configs mapped to disjoint groups. The training step computes gradients once, then applies each optimizer to its group.
- **Rationale:** Fits existing Elixir training loop and maps to Burn 0.22 param-group/multi-optimizer capability.
- **Alternatives:** Single optimizer with manual per-param hacks (rejected: error-prone, not explicit).

### 6. Graph capture behind capability check (scope D)
- **Decision:** Add graph-capture API only for execution paths where Burn 0.22.1/CubeCL exposes a stable capture/replay mechanism in the used backend; gate with runtime capability check and return clear unsupported errors.
- **Rationale:** Graph capture is backend-specific; claiming universal support would be unsafe.
- **Alternatives:** Fake capture by caching Elixir closures (rejected: not Burn graph capture).

## Risks / Trade-offs

- [Burn 0.22 API breakage is wide] → Migrate in small compile/test steps by module; keep existing tests green before feature additions.
- [LoRA/QLoRA may not map 1:1 to current ExBurn model internals] → Limit initial support to explicitly supported layer/parameter shapes and return clear errors elsewhere.
- [QLoRA backend support may be limited] → Feature-detect and return unsupported-capability errors; document supported matrix.
- [Graph capture may lack stable API in the exact Burn/CubeCL stack used] → Implement capability-gated API; allow "unsupported" result as a defined outcome.
- [E scope is large] → Deliver in phases (migration/compat, ops, training groups, adapters, graph capture) with tests per phase.

## Migration Plan

1. Bump Burn crates to 0.22.1 and update lockfile; adapt native code to compile.
2. Run existing native/Elixir tests; fix regressions.
3. Add scope A ops (NIF + Elixir + tests/docs).
4. Add scope C parameter groups/multi-optimizer (training API + tests/docs).
5. Add scope B LoRA/QLoRA (model/training API + tests/docs).
6. Add scope D graph capture (capability-gated API + tests/docs).
7. Rollback: revert dependency bump and new APIs as one change; no data migration.

## Open Questions

- None blocking for planning. Implementation will confirm the exact Burn 0.22.1 function/type names for selected scope-A ops and the concrete graph-capture entrypoint available in the pinned Burn/CubeCL stack; unsupported cases will follow the explicit-error requirements.
