# Design

## Context

ExBurn wraps ExCubecl through `ExBurn.CubeclBridge` and exposes a small top-level API in `ExBurn`. The local dependency is already `ex_cubecl 0.9.0` (lock) with a compatible mix.exs range (`>= 0.5.0 and < 2.0.0`). ExCubecl 0.9.0 adds `runtime_info/0` and `select_runtime/1`, makes CPU fallback the default runtime, and reports device/runtime state through runtime-aware APIs. ExBurn currently ignores the backend passed to `init/2` and treats availability as a GPU-presence probe (`cuda_available?` includes nvidia-smi heuristics). See proposal.md for motivation and specs/cubecl-runtime/spec.md for requirements.

## Goals / Non-Goals

**Goals:**
- Expose ExCubecl runtime selection/info through ExBurn without requiring callers to call ExCubecl directly.
- Make `CubeclBridge.init/2` perform real runtime selection.
- Make availability semantics consistent with ExCubecl 0.9.0 runtime responsiveness, per the chosen option B.
- Keep existing function signatures callable.

**Non-Goals:**
- No changes to Burn NIF tensor operations, Nx backend dispatch, or training/pipeline APIs.
- No new GPU-kernel wrappers beyond what ExCubecl already provides.
- No dependency range change (already compatible).
- No attempt to preserve the old GPU-hardware-probing meaning for `available?/cuda_available?` (explicitly changed by option B).

## Decisions

### 1. Delegate runtime APIs directly to ExCubecl
- **Decision:** Add `CubeclBridge.runtime_info/0` and `CubeclBridge.select_runtime/1` as thin delegates to `ExCubecl.runtime_info/0` and `ExCubecl.select_runtime/1` when ExCubecl is loaded; return `{:error, "ExCubecl is not available"}` (or equivalent) when not loaded.
- **Rationale:** ExCubecl is the source of truth for runtime/backends; ExBurn should not duplicate runtime state.
- **Alternatives:** Cache runtime state in ExBurn process state (rejected: global mutable state, stale risk). Re-implement runtime parsing (rejected: unnecessary coupling).

### 2. `init/2` selects runtime, then returns a context ref
- **Decision:** `init(backend, _opts \\ [])` will validate/load ExCubecl, call `select_runtime(backend)` (accepting the existing backend atom), and return `{:ok, make_ref()}` on success to preserve the existing context shape. Errors from selection/loading are returned as `{:error, reason}` with normalized string reasons.
- **Rationale:** Preserves call shape while making the backend argument meaningful.
- **Alternatives:** Change return to `{:ok, runtime_info}` (rejected: breaks context contract). Accept only strings (rejected: unnecessary signature friction; atoms already used).

### 3. Availability semantics follow option B (runtime responsiveness)
- **Decision:** `available?/0` returns `true` when ExCubecl is loaded and `ExCubecl.available?/0` reports runtime responsiveness. `cuda_available?/0` also returns runtime responsiveness under the same model (no nvidia-smi/hardware probe, no CUDA-specific discrimination) as explicitly chosen.
- **Rationale:** Matches ExCubecl 0.9.0 default CPU-fallback model and the user-selected option B.
- **Alternatives:** GPU-hardware meaning (rejected: user chose B). CUDA-specific runtime-active check (would be less surprising, but not what option B selected). The naming tension for `cuda_available?` is documented as a breaking behavior note.

### 4. Top-level convenience delegates to bridge
- **Decision:** Add `ExBurn.runtime_info/0` and `ExBurn.select_runtime/1` delegating to `ExBurn.CubeclBridge`.
- **Rationale:** Consistent with existing `cuda_available?/0` / `device_info/0` convenience style.
- **Alternatives:** Bridge-only API (rejected by default assumption; easy to add).

### 5. Surface runtime in existing device/capability outputs
- **Decision:** Include runtime info (or active runtime fields) in `device_capabilities/1` / `device_summary/0` outputs when available, by merging `runtime_info()`/`device_info()` results.
- **Rationale:** Makes the new runtime state observable without breaking existing map keys.

## Risks / Trade-offs

- [Option B makes `cuda_available?` name misleading] → Document as breaking behavior in proposal/changelog/release notes; keep function for signature compatibility.
- [Existing tests may assert old availability meaning] → Update tests to assert runtime-responsive semantics and mock/expect ExCubecl behavior accordingly.
- [ExCubecl not loaded in some environments] → All new bridge functions guard with `cubecl_loaded?()` and return stable errors.
- [init/2 previously "succeeded" when ExCubecl reported available but ignored backend] → Now may fail for unsupported compiled backend (e.g. selecting `:cuda` when not compiled); this is intentional and surfaced as error.

## Migration Plan

1. Update `CubeclBridge` (runtime_info/select_runtime/init/available/cuda_available/summary/capabilities).
2. Add top-level ExBurn wrappers.
3. Update tests for new API and option B semantics.
4. Update README/guides/changelog notes mentioning CubeCL availability/runtime selection.
5. Rollback: revert the ExBurn API adaptation; dependency remains compatible.

## Open Questions

- None blocking. (Assumption recorded in proposal: top-level `ExBurn.runtime_info/0` and `ExBurn.select_runtime/1` convenience wrappers are included.)
