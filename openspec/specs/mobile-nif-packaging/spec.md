# Mobile NIF Packaging Specification

## Purpose

Define how ExBurn builds, selects, verifies, and loads native NIF binaries for iOS and Android arm64 so mobile applications can package and run ExBurn without a local Rust toolchain.

## Requirements

### Requirement: iOS arm64 cross-compilation is supported
The system SHALL provide a build path that compiles the NIF for the `aarch64-apple-ios` target with the Metal backend enabled and a feature set compatible with ExBurn's runtime expectations.

#### Scenario: iOS artifact is built
- **WHEN** a builder with the Rust iOS target and Apple SDK toolchain runs the iOS mobile build path
- **THEN** a native library artifact for `aarch64-apple-ios` with Metal support is produced

#### Scenario: iOS build uses compatible features
- **WHEN** the iOS mobile build path configures Cargo features
- **THEN** the resulting build includes the backend and autodiff-related feature requirements needed for the NIF to compile and preserve existing runtime behavior

### Requirement: Android arm64 cross-compilation is supported
The system SHALL provide a build path that compiles the NIF for the `aarch64-linux-android` target with the Vulkan backend enabled and produces an artifact aligned for modern Android page sizes.

#### Scenario: Android artifact is built
- **WHEN** a builder with the Rust Android target and an Android NDK linker runs the Android mobile build path
- **THEN** a native library artifact for `aarch64-linux-android` with Vulkan support is produced

#### Scenario: Android artifact supports 16 KB page sizes
- **WHEN** the Android arm64 artifact is produced by the mobile build path
- **THEN** the artifact satisfies 16 KB page-alignment requirements or the build fails with a clear diagnostic explaining the alignment requirement

### Requirement: Mobile build preflight reports missing toolchains clearly
The system SHALL check mobile build prerequisites before compiling and SHALL fail with an actionable message identifying the missing target, SDK, linker, or NDK configuration.

#### Scenario: iOS Rust target is missing
- **WHEN** the iOS build path runs without the required Rust target installed
- **THEN** the build fails with an error naming the missing target and the command to install it

#### Scenario: Android NDK or linker is missing
- **WHEN** the Android build path runs without the required Android NDK/linker configuration
- **THEN** the build fails with an error naming the missing prerequisite and the expected environment or setup

### Requirement: Target and local NIF overrides take precedence
The system SHALL allow the host application to override the auto-detected target triple and to provide an explicit local NIF path for app-bundled binaries. Explicit overrides SHALL take precedence over precompiled artifact selection and auto-detection.

#### Scenario: Explicit target override is configured
- **WHEN** the host application configures a target override
- **THEN** artifact selection and diagnostics use the overridden target instead of the auto-detected target

#### Scenario: Explicit local NIF path is configured
- **WHEN** the host application configures a local NIF path
- **THEN** the NIF is loaded from that path regardless of precompiled artifact selection

#### Scenario: Explicit local NIF path is invalid
- **WHEN** the configured local NIF path does not exist or cannot be loaded
- **THEN** loading fails with a structured `ExBurn.Error` that includes the configured path and the resolved target

### Requirement: Precompiled NIF artifacts are selected and verified
The system SHALL select a precompiled NIF artifact matching the resolved target triple and ExBurn version and SHALL verify the artifact's checksum before loading it.

#### Scenario: Matching precompiled artifact is available
- **WHEN** a precompiled artifact exists for the resolved target and version and its checksum matches
- **THEN** the system loads that artifact and the NIF becomes available

#### Scenario: Checksum verification fails
- **WHEN** a precompiled artifact's checksum does not match the expected checksum
- **THEN** the system refuses to load it and raises a structured `ExBurn.Error` identifying the target and checksum mismatch

### Requirement: Missing precompiled artifacts have explicit fallback or failure behavior
The system SHALL fall back to building from source during development and test workflows when supported, and SHALL fail with an actionable structured `ExBurn.Error` in packaged/production mobile workflows when no compatible artifact is available.

#### Scenario: Development build without precompiled artifact
- **WHEN** ExBurn is compiled or tested in a development environment without a precompiled artifact for the current target
- **THEN** the local source-build path is used as before

#### Scenario: Production or mobile build without compatible artifact
- **WHEN** ExBurn runs in a packaged/production mode and no precompiled artifact matches the resolved target and version
- **THEN** loading fails with a structured `ExBurn.Error` naming the resolved target, expected artifact, and remediation options

### Requirement: Automated builds validate mobile targets
Continuous integration SHALL compile-check the iOS arm64 and Android arm64 NIF builds so mobile build regressions are detected before release.

#### Scenario: Native change breaks a mobile target
- **WHEN** a change causes the iOS or Android mobile target build to fail
- **THEN** CI fails the corresponding mobile target job and reports the target that failed

#### Scenario: Release publishes mobile artifacts
- **WHEN** a release is published
- **THEN** iOS arm64 and Android arm64 NIF artifacts are built and attached to the release together with checksum metadata used for precompiled artifact verification

### Requirement: Mobile build documentation matches tooling
The mobile deployment guide SHALL document the supported mobile targets, prerequisites, and build commands consistent with the implemented build tooling and Cargo feature sets.

#### Scenario: Builder follows the iOS guide
- **WHEN** a builder with the documented prerequisites follows the iOS build commands
- **THEN** the documented commands invoke the supported build path and produce the iOS arm64 artifact

#### Scenario: Builder follows the Android guide
- **WHEN** a builder with the documented prerequisites follows the Android build commands
- **THEN** the documented commands invoke the supported build path and produce the Android arm64 artifact
