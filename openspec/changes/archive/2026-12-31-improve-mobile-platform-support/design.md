# Design

## Context

See `proposal.md` for motivation and `specs/mobile-runtime/spec.md` / `specs/mobile-nif-packaging/spec.md` for behavior contracts.

Current state (observed in the repo):

- `lib/ex_burn/nif.ex` uses `use Rustler, otp_app: :ex_burn, crate: :ex_burn_nif` and has ~50 raw NIF stubs; there is no `rustler_precompiled` dependency and no target/path resolution or load-failure diagnostics.
- `native/ex_burn_nif/Cargo.toml` defaults to `ndarray,autodiff`; `lib.rs` unconditionally calls `.autodiff()` and `base_device()` returns Metal/Vulkan when those features are enabled. The guide's cross-compile commands use `--no-default-features --features metal`/`vulkan`, which omits `burn/autodiff` even though the runtime requires autodiff-enabled devices — those commands do not match the code.
- `ExBurn.Model.quantize/2` converts params with `Nx.as_type/2`, while `ExBurn.Nif` rejects any dtype other than `f32` and `ExBurn.Tensor` documents f32-only storage. The guide claims f16 halves memory usage.
- `ExBurn.Serving.build/2` defaults to `batch_size: 32`, `batch_timeout: 50`, `partitions: System.schedulers_online()`, `padding: false` with no mobile-specific option.
- `ExBurn` has no platform detection; `ExBurn.device_info/0` only reports Burn/CubeCL device/backend info.
- CI runs desktop Linux/macOS tests and Rust fmt/clippy only; no mobile cross-compile or release artifact workflow exists.

Constraints:

- Keep existing public APIs (`ExBurn.Nif` function surface, `ExBurn.Serving.build/2`/`new/2`, `ExBurn.Model.quantize/2`, `ExBurn.device_info/0`) callable with unchanged default behavior.
- NIF runtime storage remains f32; implementing real f16/bf16 tensor kernels is out of scope.
- This environment can test Elixir logic locally; actual iOS/Android device loading must be validated in CI/device checks.

## Goals / Non-Goals

**Goals:**

- Add a small, dependency-free `ExBurn.Mobile` API for platform/arch/target resolution, capabilities, diagnostics, and mobile serving defaults.
- Make precision/quantization limitations explicit in code, diagnostics, and docs.
- Provide a NIF loading/packaging layer that works on desktop dev/test (source build) and on packaged mobile (precompiled or app-bundled artifact), with checksum verification and actionable structured errors.
- Provide working iOS arm64 (Metal) and Android arm64 (Vulkan) cross-compile tooling, CI compile checks, and release artifact generation.
- Align all mobile documentation with implemented behavior.

**Non-Goals:**

- Real f16/bf16 tensor storage or kernels in the NIF.
- Autodiff-free/inference-only native builds, 32-bit Android, x86 emulator, or iOS simulator artifacts.
- Static NIF linking into the BEAM VM for iOS (loader supports app-bundled dynamic library paths; host runtime integration is documented).
- Full mobile hosting framework (e.g., ElixirDesktop/LiveView Native) changes.

## Decisions

### 1. `ExBurn.Mobile` as a pure, testable platform/target API

**Decision:** Add `lib/ex_burn/mobile.ex` with:

- `platform/0` → `:ios | :android | :desktop | :other`
- `arch/0` → `:aarch64 | :x86_64 | :x86 | :arm | :other`
- `mobile?/0` → boolean
- `target_triple/0` → `{:ok, String.t()} | {:error, ExBurn.Error.t()}` (canonical Rust triple, e.g. `aarch64-apple-ios`, `aarch64-linux-android`, `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`)
- `capabilities/0` → map including `storage_dtypes: [:f32]`, `reduced_precision_storage?: false`, `quantization: :value_rounding_only`
- `serving_options/0` → `[batch_size: 8, batch_timeout: 50, partitions: 1, padding: false]`
- `diagnostics/0` → map with platform/arch/target, `nif_loaded?`, NIF source/path or load failure, device/backend info when the NIF is loaded, capabilities, and serving defaults

Inputs are parsed from `:os.type/0` and `:erlang.system_info(:system_architecture)` (charlist triple; parse the arch and detect `ios`/`android` tokens, plus Android environment markers such as `ANDROID_ROOT`/`ANDROID_DATA` when the OTP triple reports generic Linux), with pure helper functions taking explicit inputs so all platform cases are unit-testable on desktop.

**Override precedence (highest first):**
1. Environment `EX_BURN_TARGET` (canonical target triple; also implies platform/arch for diagnostics)
2. Application config `config :ex_burn, :mobile_target`
3. Auto-detected runtime triple

An override target that is not recognized as a canonical triple yields a structured `ExBurn.Error` rather than silently falling back (`platform/0` still returns `:other` only when no override is set and detection fails).

**Rationale:** A dedicated module keeps mobile concerns additive and avoids changing existing device APIs. Pure parsing functions avoid needing real mobile devices in tests.

**Alternatives considered:**
- Adding mobile fields to `ExBurn.device_info/0` only: rejected because platform detection, target resolution, capabilities, and diagnostics are broader than device info and need explicit testable APIs.
- Detecting platform only from `:os.type/0`: rejected because Android/iOS OTP builds often report Unix-like OS types; triple tokens plus override are more reliable.

### 2. Quantization stays value-rounding only; report it honestly

**Decision:** Keep `ExBurn.Model.quantize/2` behavior (returns model params converted to f16/bf16 Nx tensors), update its docs to state that values are rounded but NIF storage remains f32 with no memory reduction, and expose the limitation via `ExBurn.Mobile.capabilities/0`. Direct f16/bf16 tensor creation continues to raise `ExBurn.Error` from `ExBurn.Nif.validate_dtype!/1`. Correct all docs/guides that claim memory savings.

**Rationale:** Implementing genuine f16/bf16 storage requires extending `BurnTensor`, every NIF op, and the backend dtype conversion — a separate, much larger change. Removing `quantize/2` would break existing callers/tests. Honest reporting fixes the user-facing mismatch without breaking compatibility.

**Alternatives considered:**
- Real f16/bf16 NIF storage now: rejected as out of scope with wide native blast radius.
- Making `quantize/2` raise unsupported: rejected because it breaks existing documented API and tests; value rounding still has a legitimate use (accuracy simulation / weight rounding before f32 storage).

### 3. Opt-in mobile serving defaults

**Decision:** Add a `:mobile` boolean option to `ExBurn.Serving.new/2` and `build/2` (and preserve it through `with_batch_size/2`/`with_timeout/2` rebuilds by passing explicit resolved options). When `mobile: true`, defaults come from `ExBurn.Mobile.serving_options/0` (`batch_size: 8`, `batch_timeout: 50`, `partitions: 1`, `padding: false`); any explicitly provided option overrides the mobile default. Without `mobile: true`, existing defaults remain unchanged. `ExBurn.Serving.status/0` and struct fields remain compatible.

**Rationale:** Mobile devices have limited memory and scheduler duplication of model state across partitions is costly; single partition + small batch is a conservative default. Opt-in avoids changing desktop behavior.

**Alternatives considered:**
- Automatically switching defaults on detected mobile platform: rejected because it makes desktop behavior platform-dependent and harder to test/reason about; explicit option is predictable.
- Changing global defaults to 8/1: rejected due to backward compatibility and desktop throughput regression.

### 4. NIF loader with explicit resolution precedence and recorded failure

**Decision:** Replace the implicit Rustler load path with a small loader layer (`ExBurn.Nif.Loader` used by `ExBurn.Nif`'s `@on_load`, or equivalent private loader module) with this resolution order:

1. **Explicit local path override**: `EX_BURN_NIF_PATH` env var > `Application.get_env(:ex_burn, :nif_path)` > none. Load directly from that path (extension-less path or strip platform extension). Missing/invalid path fails with a structured `ExBurn.Error` naming the path and resolved target.
2. **Precompiled artifact for resolved target/version**: verify SHA-256 checksum against the generated checksum manifest before loading; checksum mismatch refuses to load and reports target + mismatch. If no artifact exists for target/version:
   - dev/test (or `EX_BURN_BUILD_FROM_SOURCE=1` / `config :ex_burn, :nif_mode, :build`): build from source via Rustler compiler and load the local `priv/native` artifact (preserves current `mix compile` workflow).
   - packaged/prod mode: fail with structured `ExBurn.Error` listing resolved target, expected artifact name, and remediation (bundle binary + set path, or build with source mode).
3. **Local source-built artifact** in `priv/native` (dev/test).

The loader records the last load failure/source in `:persistent_term` (or app env) instead of letting `@on_load` crash module loading; `ExBurn.Mobile.diagnostics/0` reports it. NIF API entry points check loader state and raise a structured `ExBurn.Error` with actionable details when the NIF is unavailable, preserving existing structured error contract.

**Precompiled distribution:** add `rustler_precompiled` (version compatible with Rustler 0.37; verify and lock during implementation) as the artifact packaging/checksum/drop-in download tooling, configured with mobile and desktop targets:
`aarch64-apple-ios`, `aarch64-linux-android`, `aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`. Use its checksum manifest format and Mix tasks (`mix rustler_precompiled.download ExBurn.Nif --all`) in release tooling to generate checksum entries. The custom loader owns runtime path resolution/override; precompiled artifact acquisition during build uses rustler_precompiled's download/verification helpers (or an equivalent pinned helper call) and is validated by tests that simulate missing/mismatched artifacts.

**Rationale:** `rustler_precompiled`'s generated loader loads only its compile-time-determined `priv/native` path and verifies checksums at build/download time; it cannot honor a runtime app-bundled path or surface structured runtime diagnostics. A thin loader gives mobile packaging flexibility and clear errors while still using the ecosystem tool and checksum format.

**Alternatives considered:**
- Plain `use RustlerPrecompiled` only: rejected for runtime local-path override and structured diagnostics requirements.
- `use Rustler` with compile-time `load_from`: rejected because mobile apps need runtime path flexibility and actionable errors.
- Fully custom downloader/checksum format: rejected; reuse rustler_precompiled where possible.

### 5. Mobile cross-compilation tooling and Cargo feature contract

**Decision:** Extend `build.sh` (or add a small `scripts/build_mobile.sh` invoked by `build.sh`) with `ios` and `android` modes:

- Both targets use explicit feature sets that satisfy `lib.rs`'s autodiff requirement: `--no-default-features --features metal,autodiff` for iOS and `--no-default-features --features vulkan,autodiff` for Android. Alternatively, make `metal`/`vulkan` features in `Cargo.toml` imply `autodiff` so existing feature flags documented for mobile remain valid; choose the Cargo implication if native compilation verifies it cleanly (preferred to keep commands simple). `build.sh cuda|metal|vulkan|cpu` desktop behavior stays unchanged.
- Preflight checks: verify `rustup target list --installed` contains `aarch64-apple-ios` (actionable `rustup target add aarch64-apple-ios` message) or Android NDK linker is configured (e.g., `ANDROID_NDK_HOME`/`ANDROID_NDK_ROOT` + `aarch64-linux-android<API>-clang`, or `cargo ndk`); exit non-zero with setup guidance before invoking Cargo.
- Android: configure linker via `CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER` and link arg `-Wl,-z,max-page-size=16384` (or NDK r27+ default with verification), targeting 16 KB page size. After build, if `llvm-readelf`/`readelf` is available, verify LOAD segment alignment ≥ 16 KB and fail/warn clearly.
- Output artifacts placed under `native/ex_burn_nif/target/<triple>/release/` as produced by Cargo; build script prints the artifact path. Release/CI copies them into rustler_precompiled-compatible archive names.

**Rationale:** The current documented commands are likely broken due to missing `autodiff`; explicit feature implication and preflight checks make mobile builds reproducible and self-diagnosing. Making backend features imply autodiff keeps `--features metal`/`vulkan` working for both desktop and mobile commands.

**Alternatives considered:**
- Leave Cargo features as-is and document long feature lists: rejected as error-prone.
- Add custom Cargo mobile features (`ios`, `android`): viable, but implying `autodiff` from `metal`/`vulkan` is less surface area unless it causes native issues.

### 6. CI/release mobile artifact pipeline

**Decision:**

- Extend `.github/workflows/ci.yml` with `mobile-ios` (macos runner; install Rust target `aarch64-apple-ios`; run iOS build script) and `mobile-android` (ubuntu runner; install Android NDK + Rust target `aarch64-linux-android`; set linker; run Android build script) compile-check jobs. They validate native compilation and artifact production, not device runtime.
- Add a release workflow (`.github/workflows/release.yml`, triggered on version tags / release publish) that builds `aarch64-apple-ios` (Metal) and `aarch64-linux-android` (Vulkan) artifacts, packages them in rustler_precompiled archive naming, attaches them to the GitHub release, and generates/checks in the checksum manifest needed by `ExBurn.Nif`. Desktop source/precompiled behavior remains supported.
- Document that first mobile precompiled release requires publishing artifacts + checksum file before prod precompiled downloads succeed; until then dev/test source builds and explicit `nif_path` overrides work.

**Rationale:** Catches cross-compile regressions early and completes the packaging story; release artifacts are required for `rustler_precompiled` downloads to work on devices without Rust toolchains.

**Alternatives considered:**
- CI compile-only without release workflow: rejected; precompiled loading would remain theoretical.
- Building artifacts on every PR and uploading: rejected as unnecessary cost for PRs; compile check suffices.

### 7. Documentation accuracy

**Decision:** Rewrite `guides/03_mobile_deployment.md` around actual behavior: supported targets (iOS arm64 Metal, Android arm64 Vulkan), prerequisites, working build commands/features, precompiled vs app-bundled loading and config overrides, diagnostics usage (`ExBurn.Mobile.diagnostics/0`), honest quantization semantics (value rounding, f32 storage, no memory savings), mobile serving option (`mobile: true`), Android 16 KB alignment note, and a device smoke-test checklist. Update related guides/`README.md`/`CHANGELOG.md` references that claim unsupported f16 memory savings or incorrect build flags.

**Rationale:** The request explicitly includes docs accuracy; users currently cannot distinguish working from aspirational features.

## Risks / Trade-offs

- [Custom loader + rustler_precompiled integration complexity] → Keep loader small and covered by Elixir unit tests for precedence, missing path, checksum mismatch, dev fallback, and diagnostics; pin a rustler_precompiled version and verify its public helper behavior against the lockfile.
- [iOS/Android runtime behavior cannot be exercised in local CI] → CI validates cross-compilation/artifact format; docs include device smoke-test checklist; diagnostics make load failures inspectable; explicit local path override supports app-bundled binaries.
- [16 KB alignment varies by NDK version/toolchain] → Build script checks alignment when tooling is available and documents required NDK/link flag; fail with clear message if check cannot be satisfied.
- [Autodiff implication increases mobile binary size] → Accepted to preserve behavior; inference-only build optimization is an explicit non-goal for a follow-up.
- [Checksum manifest missing before first mobile release] → Dev/test and explicit local-path modes work without downloads; prod missing-artifact case has actionable structured error; release workflow generates manifest.
- [`Model.quantize/2` name still suggests memory savings] → Docs/diagnostics explicitly state value-rounding only; future change can add real reduced-precision storage if desired.
- [Extra runtime deps from rustler_precompiled (`castore`/`:inets`/`:ssl`)] → Optional in effect for dev/test source builds; document offline/prebundled path and keep dependency optional if feasible or accept for precompiled support.

## Migration Plan

1. Add `ExBurn.Mobile` and serving option with tests (no impact on existing default behavior).
2. Correct quantization docs/capabilities and update guides.
3. Introduce loader/packaging changes with dev/test source build preserved first, then precompiled mode and override/checksum tests.
4. Add mobile build script modes and fix Cargo feature implications; verify desktop `mix compile`/tests still pass.
5. Add CI mobile compile jobs and release workflow; publish checksum manifest generation steps.
6. Rollback: code/workflow revert; no data/schema migration. Existing `nif_path`/env overrides can be unset to restore default loading.

## Open Questions

- Which mobile Elixir runtime/hosting setup (e.g., embedded OTP in a native app with app-bundled dylib vs static NIF linking) is the primary target for iOS packaging documentation? The loader supports explicit app-bundled paths; the guide can document the supported dynamic-library path and note static linking depends on the host runtime.
