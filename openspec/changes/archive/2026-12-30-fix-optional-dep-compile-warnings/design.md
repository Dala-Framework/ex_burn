# Design

## Context

`ex_burn` declares `:ex_cubecl` and `:axon` as optional dependencies (`mix.exs`). When compiled as a dependency in an app that omits them, Elixir emits undefined-module/struct warnings for direct references in `ExBurn.BurnBridge` (ExCubecl.* calls) and `ExBurn.Model` (Axon/Axon.ModelState structs and calls). `ExBurn.CubeclBridge` already handles the same optional-ExCubecl case with `@compile {:no_warn_undefined, ExCubecl}` plus a `Code.ensure_loaded?` guard. See proposal.md for motivation.

Relevant code:
- `lib/ex_burn/burn_bridge.ex` — direct `ExCubecl.buffer/buffer!/read/shape/size` calls and `ExCubecl.buffer_ref()` typespecs; no load guard.
- `lib/ex_burn/model.ex` — `%Axon{}` / `%Axon.ModelState{}` pattern matches, `Axon.*` calls, and Axon types; optional but no warning suppression.
- `lib/ex_burn/cubecl_bridge.ex` — established optional-dep pattern to mirror.

## Goals / Non-Goals

**Goals:**
- Eliminate the reported compile warnings when `ex_burn` is compiled without optional `ex_cubecl`/`axon` deps present.
- Keep behavior unchanged when the optional deps are present.
- Make BurnBridge's ExCubecl helpers fail with a clear, explicit error when ExCubecl is unavailable.

**Non-Goals:**
- No new runtime features, no API signature changes, no dependency changes.
- No broader refactor of Axon integration or BurnBridge GPU API.
- No change to CubeclBridge behavior (it already compiles cleanly).

## Decisions

### 1. BurnBridge mirrors CubeclBridge's optional-ExCubecl pattern
- **Decision:** Add `@compile {:no_warn_undefined, ExCubecl}` and a private `cubecl_loaded?/0` (`Code.ensure_loaded?(ExCubecl)`) guard in `ExBurn.BurnBridge`. Each ExCubecl-backed helper (`buffer/3`, `buffer!/3`, `read_buffer/1`, `buffer_shape/1`, `buffer_size/1`) will check availability first and raise `ExBurn.Error` with `reason: "ExCubecl is not available"` (or equivalent clear message) when missing; otherwise delegate to ExCubecl as today.
- **Rationale:** Matches the existing pattern in `lib/ex_burn/cubecl_bridge.ex`, removes undefined-module call warnings, and avoids an opaque undefined-function crash when the optional dep is absent.
- **Alternatives considered:**
  - *Only `@compile {:no_warn_undefined, ExCubecl}`*: removes warnings but leaves runtime behavior as undefined-module crash when called without ExCubecl. Rejected as less clear than the established guard pattern.
  - *Conditional compilation (`if Code.ensure_loaded?(ExCubecl)`) around function defs*: can complicate exports/types and is not used elsewhere in this codebase. Rejected.

### 2. Model suppresses Axon optional warnings at module level
- **Decision:** Add `@compile {:no_warn_undefined, [Axon, Axon.ModelState]}` to `ExBurn.Model`.
- **Rationale:** Axon is optional; `Model` already documents/directly references Axon structs and functions. The attribute suppresses the reported struct/undefined-module compile warnings while preserving existing behavior when Axon is present. This is the minimal change aligned with the reported symptom.
- **Alternatives considered:**
  - *Runtime `Code.ensure_loaded?` guards for every Axon path*: would require restructuring function heads (`%Axon{}`/`%Axon.ModelState{}` patterns) and changing call semantics. Rejected as invasive and riskier than needed for a warning fix.
  - *Move Axon integration to a separate optional module*: cleaner long-term, but a larger API/architecture change out of scope.

### 3. Verification focuses on warning reproduction
- **Decision:** Verify by compiling the project (and/or compiling with the reported optional-dep-missing scenario) and running existing relevant tests. Add a small test for BurnBridge unavailable-ExCubecl guard behavior only if it fits existing test patterns; otherwise rely on existing coverage plus compile check.
- **Rationale:** The reported failure is compile-time warnings; the primary acceptance signal is a clean compile in the missing-optional-dep context.

## Risks / Trade-offs

- [BurnBridge guard changes missing-dep failure mode] → Mitigation: raise a clear `ExBurn.Error`/"ExCubecl is not available" message consistent with CubeclBridge, preserving "fails when unavailable" while improving clarity.
- [`@compile {:no_warn_undefined, ...}` can hide real misspellings] → Mitigation: scope attributes to only the known optional modules (`ExCubecl` in BurnBridge, `Axon`/`Axon.ModelState` in Model) and keep normal compilation/tests as coverage.
- [Type refs like `ExCubecl.buffer_ref()` may still be sensitive in some toolchains] → Mitigation: not in reported warnings; keep change minimal and confirm with compile.

## Migration Plan

- No migration. Ship as a normal library patch release.
- Rollback: revert the two module changes.

## Open Questions

- None. (If maintainers prefer BurnBridge to keep the previous undefined-module failure mode, the guard can be reduced to warning suppression only, but this is not required by the reported issue.)
