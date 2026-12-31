# Tasks

## 1. Mobile platform and target runtime API

- [x] 1.1 Add tests for platform/architecture detection and target-triple resolution (`ExBurn.Mobile`): iOS arm64, Android arm64 (triple tokens and Android environment markers), desktop macOS/Linux, unknown platform/arch, and override precedence (env > app config > auto-detect), using pure helper inputs so tests run on desktop; verify the new tests fail before implementation.
- [x] 1.2 Implement `ExBurn.Mobile` (`platform/0`, `arch/0`, `mobile?/0`, `target_triple/0`, override support for `EX_BURN_TARGET` and `config :ex_burn, :mobile_target`, structured `ExBurn.Error` on unresolved target) and verify the platform/target tests pass.
- [x] 1.3 Add tests for precision capabilities (`storage_dtypes: [:f32]`, `reduced_precision_storage?: false`, `quantization: :value_rounding_only`), `serving_options/0` defaults, and `diagnostics/0` shape (platform/target/arch/NIF status/device info when available); implement those functions and verify tests pass.
- [x] 1.4 Document `ExBurn.Mobile` public functions and override precedence in its `@moduledoc` (including structured error behavior), and verify `mix test` covers all documented branches without warnings.

## 2. Quantization honesty and mobile serving defaults

- [x] 2.1 Update `ExBurn.Model.quantize/2` docs to state value-rounding-only semantics and no memory reduction, and add a regression test asserting quantized models remain usable for inference while `ExBurn.Mobile.capabilities/0` reports no reduced-precision storage and direct f16/bf16 tensor creation still raises structured `ExBurn.Error`; verify affected model/NIF tests pass.
- [x] 2.2 Add serving tests for the `:mobile` option on `ExBurn.Serving.new/2` and `build/2`: mobile defaults (single partition, small batch, no padding), explicit batch/partition options overriding mobile defaults, `with_batch_size/2`/`with_timeout/2` preserving resolved mobile values, and unchanged defaults when the option is omitted; verify tests fail before implementation.
- [x] 2.3 Implement the `:mobile` option in `ExBurn.Serving` (merging `ExBurn.Mobile.serving_options/0` with explicit options so explicit wins) and verify the serving tests pass.
- [x] 2.4 Document the `:mobile` serving option and quantization limits in `ExBurn.Serving` and `ExBurn.Model` module docs; verify `mix test test/model_test.exs test/serving_edge_case_test.exs test/serving_server_test.exs` passes and docs mention no f16 storage savings.

## 3. Mobile cross-compilation tooling and Cargo features

- [x] 3.1 Fix the mobile Cargo feature contract so `metal` and `vulkan` builds include the autodiff requirement used by `native/ex_burn_nif/src/lib.rs` (e.g., backend features imply `autodiff` or equivalent), keeping default desktop features unchanged; verify with available `cargo check` invocations (default features and `--no-default-features --features metal`/`vulkan` where the host can build them) and note any host-only limitations.
- [x] 3.2 Extend build tooling (`build.sh` or a new mobile build script) with `ios` and `android` modes: preflight Rust target check (`rustup target list --installed` with actionable install command), Android NDK/linker preflight with actionable setup error, proper target/feature invocation, Android `-Wl,-z,max-page-size=16384` link configuration and page-alignment verification when tooling is available, and printed artifact path; verify via `bash -n`, preflight failure-path checks (missing target/NDK), and an actual build if the toolchains are available.
- [x] 3.3 Add CI jobs to `.github/workflows/ci.yml`: `mobile-ios` on macOS (install `aarch64-apple-ios`, run iOS build script) and `mobile-android` on Ubuntu (set up Android NDK, install `aarch64-linux-android` target/linker, run Android build script); verify workflow YAML syntax and that job commands match the build script interface.
- [x] 3.4 Add a release workflow that builds and packages iOS arm64 (`aarch64-apple-ios`, Metal) and Android arm64 (`aarch64-linux-android`, Vulkan) artifacts in precompiled-NIF archive naming, attaches them to the release, and generates the checksum manifest; verify the workflow structure and run the checksum-generation command against a local artifact if available.

## 4. NIF packaging, loading, and diagnostics

- [x] 4.1 Add the compatible `rustler_precompiled` dependency (Rustler 0.37-compatible), update `mix.lock`, and configure precompiled targets/version/base URL plus the checksum manifest generation step; verify `mix deps.get` and `mix compile` still work in dev via the existing source-build path.
- [~] 4.2 Add unit tests for NIF loader resolution/verification using injected env/config/path inputs: explicit local path overrides precompiled selection, env path beats app config, missing/invalid local path raises structured `ExBurn.Error` containing path and target, matching precompiled artifact loads, checksum mismatch refuses to load with target/checksum details, dev/test falls back to source build, packaged mode with no artifact raises actionable error naming target/expected artifact/remediation; verify tests fail before implementation.
- [x] 4.3 Implement the NIF loader integration in `ExBurn.Nif` (preserving raw NIF function surface and dev source-build compilation), including checksum verification, override resolution, recorded load failure, and structured NIF-unavailable errors; verify loader tests, existing `test/nif_api_test.exs`, and a clean `mix compile` (after removing `_build`/`priv/native` artifacts) pass.
- [x] 4.4 Extend `ExBurn.Mobile.diagnostics/0` to expose loader source/path/failure details and device/backend info when the NIF is loaded; add/update tests for loaded and unavailable NIF diagnostics without raising, and verify they pass.
- [x] 4.5 Document NIF packaging/loading configuration (precompiled artifacts, checksum manifest, target override, local path override, dev build fallback) in `ExBurn.Nif` module docs and verify the documented options match the loader implementation.

## 5. Mobile documentation accuracy

- [x] 5.1 Rewrite `guides/03_mobile_deployment.md` to match implemented behavior: supported platforms (iOS arm64 Metal, Android arm64 Vulkan), prerequisites, working build script commands and feature flags, precompiled vs app-bundled loading with `EX_BURN_TARGET`/`config :ex_burn, :mobile_target` and `EX_BURN_NIF_PATH`/`config :ex_burn, :nif_path`, diagnostics usage, `mobile: true` serving option, honest quantization semantics (value rounding only, f32 storage, no memory savings), Android 16 KB page alignment note, and device smoke-test checklist; verify every referenced API exists and commands match the build script.
- [x] 5.2 Update related documentation (`README.md`, `guides/01_getting_started.md`, `guides/04_architecture.md`, `guides/05_training_optimization.md`, `guides/06_deep_learning_guide.md`, `CHANGELOG.md`) to remove incorrect f16 memory-saving claims, describe mobile support status accurately, and reflect precompiled NIF availability; verify via grep for stale claims and review of changed docs.
- [x] 5.3 Add `ExBurn.Mobile` to the module overview/docs references (README and `ExBurn` moduledoc) and verify `mix docs` (or docs build) succeeds with the new module.

## 6. Integration verification

- [~] 6.1 Run `mix format --check-formatted`, `mix compile --warnings-as-errors`, `mix credo`, and the full `mix test` (including NIF-tagged tests where available) and fix any failures; verify all pass and coverage remains at/above the configured threshold.
- [~] 6.2 Run `cargo fmt -- --check` and `cargo clippy -- -D warnings` in `native/ex_burn_nif`, and verify the desktop NIF still builds/loads (plus mobile build preflight checks where toolchains are present).
- [x] 6.3 Run `openspec validate improve-mobile-platform-support` and verify the change artifacts validate cleanly.

## Workflow follow-up

- Review the completed change and archive it with `openspec archive` after implementation is accepted.
