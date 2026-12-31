# Proposal

## Why

ExBurn advertises iOS (Metal) and Android (Vulkan) deployment in `guides/03_mobile_deployment.md`, but mobile platforms are not actually supported end to end: the NIF must be built locally with a desktop Rust toolchain, there is no way for a mobile app to package or load the precompiled NIF reliably, there is no mobile platform/runtime introspection API, and the guide claims f16 quantization halves memory even though the NIF stores all tensors as f32. This makes real on-device deployment fail or silently mislead users.

## What Changes

- Add a mobile platform/runtime API (`ExBurn.Mobile`) exposing runtime platform/architecture detection (`:ios`, `:android`, `:desktop`, `:other`), canonical Rust target triple resolution (with explicit override for packaged apps), precision/storage capabilities, mobile-oriented serving defaults, and diagnostics (platform, target, NIF load status, device/backend info, capability flags).
- Add memory-conscious mobile defaults to `ExBurn.Serving` via an opt-in `:mobile` option (single partition, smaller batch size, explicit options still win) without changing existing default behavior.
- Report quantization capabilities honestly: `ExBurn.Model.quantize/2` keeps value-rounding behavior, but APIs/docs state that parameters are still stored as f32 and no memory reduction occurs; capability queries report only f32 storage and reduced-precision tensor creation keeps returning a structured `ExBurn.Error`.
- Add cross-compilation and NIF packaging for iOS arm64 (`aarch64-apple-ios`, Metal) and Android arm64 (`aarch64-linux-android`, Vulkan):
  - build script support with toolchain/NDK preflight checks and valid Cargo feature combinations,
  - precompiled-NIF loading/selection with checksums, target override, local NIF path override for app-bundled binaries, and actionable structured errors when no compatible binary exists,
  - CI compile checks for both mobile targets and a release workflow that publishes mobile NIF artifacts plus checksum metadata.
- Correct mobile deployment documentation (guide, README, architecture/optimization docs) so every documented API, command, and claim matches implemented behavior (including quantization limits, cross-compilation prerequisites, Android page-size guidance, and iOS/Android packaging/loading).

## Capabilities

### New Capabilities

- `mobile-runtime`: On-device mobile platform detection, target resolution, capability/diagnostics reporting, honest precision/quantization semantics, and mobile-friendly serving defaults.
- `mobile-nif-packaging`: Cross-compilation, precompiled artifact selection and loading, target/local-path overrides, actionable load errors, and automated mobile artifact builds for iOS/Android arm64.

### Modified Capabilities

- (none — existing public APIs and behaviors remain callable as documented by `public-api-compatibility`, `tensor-runtime`, and `burn-native-runtime`.)

## Impact

- Affected code: new `lib/ex_burn/mobile.ex`; `lib/ex_burn/serving.ex`; `lib/ex_burn/nif.ex` (NIF loading/packaging); `lib/ex_burn/model.ex` docs/quantization metadata; `lib/ex_burn.ex` docs; build tooling (`build.sh` or new script) and native config (`native/ex_burn_nif/Cargo.toml` features/loader compatibility).
- Affected tests: new tests for platform/target resolution, serving defaults, quantization capability reporting, NIF loading error/override behavior; existing quantization/serving/NIF tests preserved.
- Dependencies: add `rustler_precompiled` (compatible with Rustler 0.37) for precompiled NIF distribution and checksum verification.
- CI/release: CI adds iOS (macOS runner) and Android (Linux + NDK) cross-compile validation; release workflow publishes mobile artifacts and checksum manifest.
- Documentation: `guides/03_mobile_deployment.md`, `README.md`, `guides/01_getting_started.md`, `guides/04_architecture.md`, `guides/05_training_optimization.md`, `guides/06_deep_learning_guide.md`, `CHANGELOG.md`.
- Compatibility: existing desktop builds, runtime adapter APIs, NIF function surface, and default `ExBurn.Serving` behavior remain unchanged; new APIs/options are additive.
- Platforms in scope: iOS arm64 and Android arm64. Out of scope: 32-bit Android/x86 emulator packaging, iOS simulator artifacts, autodiff-free inference builds, and real f16/bf16 tensor storage in the NIF.
