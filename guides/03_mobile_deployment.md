# Mobile Deployment with ExBurn

## Overview

ExBurn supports mobile inference deployment for:

- **iOS arm64** (`aarch64-apple-ios`) via Burn **Metal** backend
- **Android arm64** (`aarch64-linux-android`) via Burn **Vulkan** backend

The intended workflow is: train on desktop → save model → package/load the NIF on device → run inference.

> NIF tensor storage is currently **f32-only**. `ExBurn.Model.quantize/2` rounds parameter values (f16/bf16) but does **not** reduce tensor storage or memory usage. See `ExBurn.Mobile.capabilities/0`.

## Runtime Detection and Diagnostics

```elixir
ExBurn.Mobile.platform()      # :ios | :android | :desktop | :other
ExBurn.Mobile.arch()          # :aarch64 | ...
ExBurn.Mobile.target_triple() # {:ok, "aarch64-apple-ios"}
ExBurn.Mobile.mobile?()       # true on iOS/Android

ExBurn.Mobile.capabilities()
# %{storage_dtypes: [:f32], reduced_precision_storage?: false, quantization: :value_rounding_only}

ExBurn.Mobile.diagnostics()
# platform/target/arch/nif_loaded?/nif_source/nif_path/nif_error/device_info/capabilities
```

### Target and NIF overrides

Precedence (highest first):

1. `EX_BURN_TARGET` / `config :ex_burn, :mobile_target` (canonical Rust target triple)
2. Auto-detected runtime target

For loading an app-bundled NIF:

- `EX_BURN_NIF_PATH` (env) or `config :ex_burn, :nif_path` (app config)

Invalid or missing configured paths return a structured `ExBurn.Error` including the path and resolved target.

## Build Prerequisites

### iOS (Metal)

- macOS with Xcode/Apple SDK toolchain
- Rust target: `rustup target add aarch64-apple-ios`

### Android (Vulkan)

- Android NDK installed
- Rust target: `rustup target add aarch64-linux-android`
- `ANDROID_NDK_HOME` (or `ANDROID_NDK_ROOT`) set
- Optional: `ANDROID_API` (default `26`)

## Cross-Compilation

Use the project build script (it performs preflight checks and prints the artifact path):

```bash
# iOS arm64 (Metal)
./build.sh ios

# Android arm64 (Vulkan, NDK)
export ANDROID_NDK_HOME=$HOME/Library/Android/sdk/ndk/<version>
./build.sh android
```

Equivalent Cargo commands (features must include `autodiff`):

```bash
# iOS
cd native/ex_burn_nif
cargo rustc --release --target aarch64-apple-ios --no-default-features --features "metal,autodiff"

# Android
cargo rustc --release --target aarch64-linux-android --no-default-features --features "vulkan,autodiff"
```

Android builds configure `-Wl,-z,max-page-size=16384` for 16 KB page-size compatibility (required by modern Android devices/Play requirements for native libs).

## Packaging and Loading

### Precompiled NIF artifacts

Release builds publish mobile artifacts named:

`libex_burn_nif-v<VERSION>-nif-<NIF_VERSION>-<TARGET>.so.tar.gz`

with checksum metadata. Precompiled loading verifies checksums before loading.

### App-bundled/local NIF

For embedded/mobile app packaging, bundle the compiled library and point ExBurn at it:

```bash
export EX_BURN_TARGET=aarch64-apple-ios
export EX_BURN_NIF_PATH=/path/to/libex_burn_nif
```

`EX_BURN_NIF_PATH` may point to the library path with or without the platform extension.

### Dev/test source builds

In development/test, ExBurn can build the NIF from source (`mix compile` / Rustler) when no precompiled artifact is selected. In packaged mode, missing artifacts fail with an actionable `ExBurn.Error` that includes target and remediation.

## Inference

```elixir
{:ok, model} = ExBurn.Model.load(compiled, "model.bin")
{:ok, output} = ExBurn.Model.predict(model, input_tensor)
```

## Mobile-Oriented Serving Defaults

Use the opt-in `:mobile` option to select memory-conscious defaults (explicit options still win):

```elixir
serving = ExBurn.Serving.build(model, mobile: true)
# defaults: batch_size: 8, batch_timeout: 50, partitions: 1, padding: false

serving = ExBurn.Serving.build(model, mobile: true, batch_size: 16, partitions: 2)
# explicit options override mobile defaults
```

## Quantization (Honest Semantics)

```elixir
quantized = ExBurn.Model.quantize(model, :f16)
```

- Rounds parameter values to f16/bf16 precision.
- **Does not** change NIF tensor storage type (still f32).
- **Does not** reduce memory usage.
- Use for numerical experiments/value rounding only; verify accuracy.

## Device Smoke Test Checklist

On a real device/emulator-integrated app build:

1. Call `ExBurn.Mobile.diagnostics()` and confirm `target`, `nif_loaded?: true`, and expected backend.
2. Run a small tensor op (`Nx.add(Nx.tensor([1.0]), Nx.tensor([2.0]))` or `ExBurn.Nif.zeros_tensor([2], :f32)`).
3. Load a small saved model and run one prediction.
4. If loading fails, inspect the structured `ExBurn.Error` reason/details (target, path, checksum/artifact hints).

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `NIF not loaded` / structured nif load error | wrong target/path or missing artifact | check `ExBurn.Mobile.diagnostics()`, set `EX_BURN_TARGET`/`EX_BURN_NIF_PATH` |
| Android build fails before compile | missing NDK/target | install `aarch64-linux-android` target and set `ANDROID_NDK_HOME` |
| iOS build fails before compile | missing Rust iOS target | `rustup target add aarch64-apple-ios` |
| f16/bf16 tensor creation error | NIF storage is f32-only | keep tensors f32; use quantize only for value rounding |
