# Design

## Context

See `proposal.md` for motivation. ExBurn currently wires tensor execution directly through `ExBurn.Backend` / `ExBurn.Defn.Compiler` -> `ExBurn.NifHelper`/`ExBurn.BurnBridge` -> `ExBurn.Nif` (Rustler) -> `native/ex_burn_nif/src/lib.rs` (single Rust file). `ExBurn.Model` and `ExBurn.Training` also concentrate model compilation, loss/optimizer logic, training loop control, callbacks, and persistence in two large modules.

Constraints (from project context/request):
- Refactor both Elixir and native NIF sides, including backend and defn compiler dispatch.
- Make the runtime layer pluggable.
- Keep existing public functions/signatures working; use deprecation wrappers when moving entry points.
- Prioritize maintainability/readability, extensibility, and testability.
- No new external dependency expected; keep Nx/Axon/Rustler/ExCubecl integration working.

## Goals / Non-Goals

**Goals:**
- Define a runtime adapter boundary for tensor execution/device/resource operations with the Burn NIF runtime as default.
- Make backend and defn compiler operation dispatch modular and explicit so new operations can be added by adding handler modules/registrations.
- Split large orchestration modules into focused components with clear responsibilities.
- Organize Rust NIF code by operation/domain while preserving the exported NIF function surface.
- Preserve public API behavior and signatures; provide wrappers/deprecations for moved public entry points.
- Enable isolated tests with mock/stub runtime adapters and per-handler dispatch tests.

**Non-Goals:**
- Adding new ML features, ops, optimizers, or model types beyond what is needed to preserve behavior.
- Changing tensor numerical semantics or dtype support beyond existing behavior.
- Rewriting Burn/Rust computation logic or replacing Rustler.
- Introducing a dynamic plugin loading system from external packages (compile-time/configured pluggability is sufficient).

## Decisions

### 1. Runtime adapter behaviour with configured default
**Decision:** Introduce a `ExBurn.Runtime` behaviour (adapter contract) describing the runtime operations ExBurn needs (tensor creation, inspection/conversion, unary/binary ops, reductions, linalg, shape ops, device/memory, and capability checks). Provide `ExBurn.Runtime.BurnNif` as the default implementation that delegates to the existing Rustler NIF.

Runtime selection resolution order:
1. explicit option passed to internal API/Backend context (where supported)
2. application config `:ex_burn, :runtime` (default `ExBurn.Runtime.BurnNif`)

**Rationale:** A behaviour gives a stable extension point and makes tests able to inject a mock runtime. App config keeps existing callers unchanged.

**Alternatives considered:**
- *Keep direct `ExBurn.NifHelper` calls everywhere*: simplest but not pluggable or test-friendly. Rejected.
- *Process-dictionary runtime*: implicit and hard to reason about in concurrent tests. Rejected.
- *Only split modules without a behaviour*: improves readability but does not create a runtime extension point. Rejected.

### 2. Compatibility facades over the runtime boundary
**Decision:** Keep `ExBurn.NifHelper`, `ExBurn.BurnBridge`, and `ExBurn.Nif` as public-facing modules but make them thin compatibility/facade layers.
- `ExBurn.Nif` remains the Rustler binding module (NIF function declarations) to avoid breaking NIF loading; its public API remains.
- `ExBurn.NifHelper` delegates to the selected runtime/default Burn runtime and keeps `{:ok, _} | {:error, _}` wrapping behavior.
- `ExBurn.BurnBridge` keeps its high-level API and delegates through runtime/facade functions.

Any moved public helper is re-exported via wrapper with `@deprecated` pointing to the replacement.

**Rationale:** Preserves existing call sites and Rustler loading constraints while moving real dispatch behind the adapter.

**Alternatives considered:**
- *Remove/rename NifHelper and BurnBridge immediately*: breaks public API. Rejected.
- *Bypass NifHelper and call Nif directly from Backend*: loses centralized error normalization and pluggability. Rejected.

### 3. Table-driven operation dispatch for Backend and Defn.Compiler
**Decision:** Replace monolithic op branching with explicit dispatch registries.
- `ExBurn.Backend.Dispatch` (or similarly named internal module) maps Nx backend callback/op names to handler modules/functions grouped by category (elementwise, reduction, linalg, shape/indexing, creation/conversion, type/device).
- `ExBurn.Defn.Compiler.Dispatch` maps defn expr ops/categories to handler modules.
- Shared operation metadata (op name, arity/kind, runtime function) lives in one place where practical to avoid backend/compiler drift.

Handlers receive normalized inputs and the runtime adapter/context, then return backend/defn results.

**Rationale:** Makes supported-op coverage explicit and allows new ops to be added by adding a handler + registry entry.

**Alternatives considered:**
- *Keep large case/defp blocks*: current state, hard to extend/review. Rejected.
- *Macro-generated dispatch from one giant table only*: compact but can become opaque. Rejected as sole mechanism; small explicit registry tables are preferred.

### 4. Focused decomposition of Model and Training
**Decision:** Extract cohesive internal modules while keeping `ExBurn.Model` and `ExBurn.Training` public APIs intact.

Planned internal boundaries:
- `ExBurn.Model.*`: parameter/state handling, compilation/predict preparation, loss/metric helpers, serialization/persistence.
- `ExBurn.Training.*`: loop/step execution, optimizer updates, scheduler handling, callback invocation, evaluation/data-batch helpers.

`ExBurn.Model` and `ExBurn.Training` functions remain entry points that delegate to internal modules. Public return shapes and option names remain compatible.

**Rationale:** Reduces cognitive load and isolates extension points (optimizer/loss/scheduler/callback behavior) without forcing a breaking API redesign.

**Alternatives considered:**
- *Leave Model/Training monolithic*: does not meet maintainability/extensibility goal. Rejected.
- *Full new public training framework API*: higher migration risk. Rejected for this refactor.

### 5. Native NIF module organization with stable NIF surface
**Decision:** Split `native/ex_burn_nif/src/lib.rs` into Rust modules by concern (e.g. tensor creation, conversion/inspection, elementwise ops, reductions, linalg, shape ops, device/memory). `lib.rs` keeps the Rustler module definition and exports the same NIF names.

**Rationale:** Improves native maintainability/testability boundaries while preserving the Rustler symbol surface expected by `ExBurn.Nif`.

**Alternatives considered:**
- *Rename NIF functions/modules*: risks load/runtime breakage and Elixir API churn. Rejected.
- *Leave single Rust file*: conflicts with requested NIF refactor. Rejected.

### 6. Compatibility and deprecation policy
**Decision:** For any moved public function/module:
- keep original function/signature as wrapper,
- delegate to new implementation,
- add `@deprecated` with replacement,
- add/adjust tests proving old and new entry points behave equivalently.

No existing public signature is removed in this change.

**Rationale:** Meets explicit compatibility requirement and supports safe migration.

**Alternatives considered:**
- *Hard move with changelog only*: breaking for users. Rejected.

## Risks / Trade-offs

- [Large refactor causes behavior regressions] → Keep wrappers, preserve signatures, move in small vertical slices, and run focused compatibility/dispatch tests.
- [Dispatch registry drifts from runtime/NIF capabilities] → Centralize op metadata and add coverage tests that assert every registered op resolves and unsupported ops error consistently.
- [Rust module split breaks NIF export/loading] → Keep NIF names/signatures stable in `lib.rs` and run NIF smoke/compile tests.
- [Performance overhead from adapter indirection] → Use direct function delegation (no runtime reflection in hot path beyond configured module lookup) and keep existing call patterns.
- [Decomposition increases module count] → Use consistent naming and category-based directories; keep public facades as the primary entry points.

## Migration Plan

1. Add runtime behaviour + default Burn NIF adapter and route NifHelper/BurnBridge through it (no public API change).
2. Extract backend dispatch handlers/registry and switch backend callbacks to dispatch through runtime context.
3. Extract defn compiler dispatch handlers/registry aligned with backend op coverage.
4. Split Model/Training internals into focused modules; keep public modules delegating.
5. Split Rust NIF `lib.rs` into modules while preserving exported NIF names.
6. Add/update tests (adapter substitution, dispatch coverage, compatibility wrappers, existing backend/training smoke paths).
7. Run `mix format`, tests, and existing lint/CI checks used by the project.

Rollback strategy: revert the refactor commits as a unit; because public APIs are preserved, no data migration is involved.

## Open Questions

- Final internal module naming for Model/Training submodules (for example `ExBurn.Training.Step` vs `ExBurn.Training.Loop`) can be finalized during implementation as long as public modules/functions remain stable.
