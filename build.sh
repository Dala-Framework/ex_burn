#!/bin/bash
# Builds the NIF for desktop or mobile targets.
#
# Usage:
#   ./build.sh                                # auto-detect desktop backend
#   ./build.sh cuda|metal|vulkan|cpu          # force desktop backend
#   ./build.sh ios                             # build iOS arm64 (Metal)
#   ./build.sh android                         # build Android arm64 (Vulkan, NDK)
#
# Environment (Android):
#   ANDROID_NDK_HOME / ANDROID_NDK_ROOT
#   ANDROID_API (default: 26)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required command: $1" >&2
    exit 1
  fi
}

require_rust_target() {
  local target="$1"
  if ! rustup target list --installed | grep -qx "$target"; then
    echo "Missing Rust target '$target'." >&2
    echo "Install it with: rustup target add $target" >&2
    exit 1
  fi
}

detect_backend() {
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "cuda"
    return
  fi
  case "$(uname)" in
    Darwin) echo "metal" ;;
    Linux) echo "vulkan" ;;
    *) echo "cpu" ;;
  esac
}

build_desktop() {
  local backend="$1"
  case "$backend" in
    cuda) echo "Building with CUDA support..."; export RUSTLER_NIF_CARGO_FEATURES="cuda" ;;
    metal) echo "Building with Metal support..."; export RUSTLER_NIF_CARGO_FEATURES="metal" ;;
    vulkan) echo "Building with Vulkan support..."; export RUSTLER_NIF_CARGO_FEATURES="vulkan" ;;
    cpu) echo "Building CPU-only (NdArray)..."; unset RUSTLER_NIF_CARGO_FEATURES ;;
    *) echo "Unknown backend: $backend (expected cuda, metal, vulkan, cpu, ios, android)" >&2; exit 1 ;;
  esac
  mix compile
}

build_ios() {
  require_cmd rustup
  require_cmd cargo
  local target="aarch64-apple-ios"
  require_rust_target "$target"

  echo "Building iOS arm64 (Metal)..." >&2
  (cd native/ex_burn_nif && cargo rustc --release --target "$target" --no-default-features --features "metal,autodiff")
  local artifact="native/ex_burn_nif/target/$target/release/libex_burn_nif.dylib"
  if [ ! -f "$artifact" ]; then
    artifact="native/ex_burn_nif/target/$target/release/libex_burn_nif.a"
  fi
  echo "Built artifact: $artifact"
}

build_android() {
  require_cmd rustup
  require_cmd cargo
  local target="aarch64-linux-android"
  local api="${ANDROID_API:-26}"
  require_rust_target "$target"

  local ndk="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
  if [ -z "$ndk" ]; then
    echo "Missing Android NDK. Set ANDROID_NDK_HOME (or ANDROID_NDK_ROOT) to your NDK path." >&2
    echo "Example: export ANDROID_NDK_HOME=\$HOME/Library/Android/sdk/ndk/<version>" >&2
    exit 1
  fi

  local host_tag
  case "$(uname)-$(uname -m)" in
    Darwin-arm64) host_tag="darwin-x86_64" ;;
    Darwin-x86_64) host_tag="darwin-x86_64" ;;
    Linux-x86_64) host_tag="linux-x86_64" ;;
    *)
      echo "Unsupported host for Android NDK toolchain lookup: $(uname)-$(uname -m)" >&2
      exit 1
      ;;
  esac

  local toolchain_bin="$ndk/toolchains/llvm/prebuilt/$host_tag/bin"
  local linker="$toolchain_bin/${target}${api}-clang"
  if [ ! -x "$linker" ]; then
    # NDK r27+ may use slightly different layout; try to find a clang
    linker_candidate=$(ls "$toolchain_bin"/aarch64-linux-android*-clang 2>/dev/null | head -n 1 || true)
    if [ -n "$linker_candidate" ]; then
      linker="$linker_candidate"
    else
      echo "Android NDK linker not found: $toolchain_bin/${target}${api}-clang" >&2
      echo "Ensure ANDROID_NDK_HOME points to a valid NDK and ANDROID_API matches an installed platform." >&2
      exit 1
    fi
  fi

  export CC_aarch64_linux_android="$linker"
  export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$linker"
  export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-z,max-page-size=16384"

  echo "Building Android arm64 (Vulkan) with NDK linker $linker..." >&2
  (cd native/ex_burn_nif && cargo rustc --release --target "$target" --no-default-features --features "vulkan,autodiff")

  local artifact="native/ex_burn_nif/target/$target/release/libex_burn_nif.so"
  echo "Built artifact: $artifact"

  if command -v llvm-readelf >/dev/null 2>&1; then
    if llvm-readelf -l "$artifact" | awk '/LOAD/{print $NF}' | grep -q '0x4000'; then
      echo "Verified 16 KB page alignment (0x4000 LOAD segment)." >&2
    else
      echo "Warning: could not confirm 16 KB LOAD segment alignment with llvm-readelf." >&2
    fi
  elif command -v readelf >/dev/null 2>&1; then
    if readelf -l "$artifact" | awk '/LOAD/{print $NF}' | grep -q '0x4000'; then
      echo "Verified 16 KB page alignment (0x4000 LOAD segment)." >&2
    else
      echo "Warning: could not confirm 16 KB LOAD segment alignment with readelf." >&2
    fi
  else
    echo "Note: llvm-readelf/readelf not found; skipped 16 KB alignment verification." >&2
  fi
}

MODE="${1:-auto}"
case "$MODE" in
  auto)
    build_desktop "$(detect_backend)"
    ;;
  ios)
    build_ios
    ;;
  android)
    build_android
    ;;
  cuda|metal|vulkan|cpu)
    build_desktop "$MODE"
    ;;
  *)
    echo "Unknown mode: $MODE (expected auto, cuda, metal, vulkan, cpu, ios, android)" >&2
    exit 1
    ;;
esac
