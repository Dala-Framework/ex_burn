# Mobile Runtime Specification

## Purpose

Define how ExBurn reports and adapts to mobile runtime platforms, including platform detection, target resolution, capability diagnostics, honest precision semantics, and mobile-oriented inference defaults.

## Requirements

### Requirement: Mobile platform and architecture are reported
The system SHALL expose the current runtime platform (`:ios`, `:android`, `:desktop`, or `:other`), the CPU architecture (`:aarch64`, `:x86_64`, `:x86`, `:arm`, or `:other`), and whether the runtime is a mobile platform.

#### Scenario: Runtime detects iOS arm64
- **WHEN** ExBurn runs on an iOS arm64 device
- **THEN** platform is reported as `:ios`, architecture as `:aarch64`, and mobile is reported as true

#### Scenario: Runtime detects Android arm64
- **WHEN** ExBurn runs on an Android arm64 device
- **THEN** platform is reported as `:android`, architecture as `:aarch64`, and mobile is reported as true

#### Scenario: Runtime detects desktop
- **WHEN** ExBurn runs on macOS, Linux, or Windows
- **THEN** platform is reported as `:desktop` and mobile is reported as false

#### Scenario: Runtime encounters an unknown platform or architecture
- **WHEN** ExBurn runs on an architecture or operating system it does not recognize
- **THEN** platform and/or architecture are reported as `:other` without raising

### Requirement: Canonical Rust target triple resolution supports overrides
The system SHALL resolve the canonical Rust target triple for the current runtime (for example `aarch64-apple-ios` or `aarch64-linux-android`) and SHALL honor an explicit target override configured by the host application with higher precedence than auto-detection.

#### Scenario: Auto-detect iOS arm64 target
- **WHEN** the target triple is requested on iOS arm64 without an override
- **THEN** the resolved target is `aarch64-apple-ios`

#### Scenario: Auto-detect Android arm64 target
- **WHEN** the target triple is requested on Android arm64 without an override
- **THEN** the resolved target is `aarch64-linux-android`

#### Scenario: Explicit target override wins
- **WHEN** the host application configures an explicit target override
- **THEN** the configured target is reported instead of the auto-detected target

#### Scenario: Target cannot be resolved
- **WHEN** the target triple is requested on an unknown platform or architecture without an override
- **THEN** the system returns a structured `ExBurn.Error` identifying the unsupported platform or architecture

### Requirement: Mobile diagnostics report runtime and precision capabilities
The system SHALL provide a diagnostics report containing platform information, resolved target, current architecture, whether the NIF is loaded, active device/backend information when available, and precision/storage capability flags. Diagnostics SHALL succeed even when the NIF is unavailable.

#### Scenario: Diagnostics on a loaded runtime
- **WHEN** diagnostics are requested and the NIF is loaded
- **THEN** the report includes platform, target, architecture, `nif_loaded?: true`, device/backend information, and capability flags

#### Scenario: Diagnostics when the NIF is unavailable
- **WHEN** diagnostics are requested and the NIF cannot be loaded
- **THEN** diagnostics do not raise and report `nif_loaded?: false` together with an actionable failure reason

### Requirement: Precision capabilities reflect f32-only tensor storage
The system SHALL report that only f32 tensor storage is supported and that reduced-precision (f16/bf16) tensor storage is unavailable. Creating f16/bf16 tensors through the tensor API SHALL continue to fail with a structured `ExBurn.Error`.

#### Scenario: Capabilities are queried
- **WHEN** a caller queries precision/storage capabilities
- **THEN** the supported storage dtypes list contains only `:f32` and reduced-precision storage is reported as unavailable

#### Scenario: Direct reduced-precision tensor creation is requested
- **WHEN** a caller attempts to create or import an f16 or bf16 tensor directly through the tensor runtime
- **THEN** the operation fails with a structured `ExBurn.Error` rather than silently storing f32 data

### Requirement: Model quantization semantics are reported honestly
The system SHALL keep `ExBurn.Model.quantize/2` performing value rounding to f16/bf16 precision while documenting and reporting that parameter storage remains f32 and memory usage is not reduced.

#### Scenario: Model is quantized for inference
- **WHEN** a caller quantizes a compiled model to f16 or bf16
- **THEN** the model parameters are rounded to the requested precision, the model remains usable for inference, and capability reporting still indicates no reduced-precision storage

#### Scenario: Quantization is inspected in documentation or diagnostics
- **WHEN** a user reads quantization documentation or queries capabilities
- **THEN** the system states that quantization is value-rounding only and does not claim a memory reduction

### Requirement: Mobile serving defaults are opt-in and memory conscious
The system SHALL provide mobile-oriented serving defaults (single partition, smaller batch size, no padding) and allow serving creation to opt into them via a `:mobile` option. Explicit serving options SHALL override mobile defaults, and serving built without the option SHALL keep existing desktop defaults.

#### Scenario: Serving opts into mobile defaults
- **WHEN** a serving is built with the mobile option enabled
- **THEN** it uses the mobile defaults including one partition and a smaller batch size

#### Scenario: Explicit option overrides mobile default
- **WHEN** a serving is built with the mobile option enabled and an explicit batch size or partition count
- **THEN** the explicit values are used instead of the mobile defaults

#### Scenario: Serving without mobile option keeps existing defaults
- **WHEN** a serving is built without the mobile option
- **THEN** its batch size, timeout, partitions, and padding match the pre-change defaults

### Requirement: Mobile deployment guidance matches implemented behavior
The mobile deployment documentation SHALL only describe APIs and commands that exist and SHALL match actual precision, serving, and build behavior.

#### Scenario: Mobile guide is reviewed
- **WHEN** a user follows the mobile deployment guide
- **THEN** referenced APIs, options, build commands, and feature flags exist and are consistent with the implemented mobile behavior

#### Scenario: Quantization guidance is reviewed
- **WHEN** a user reads the mobile quantization section
- **THEN** it describes value rounding and f32 storage limits and does not claim memory savings
