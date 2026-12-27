# cubecl-runtime Specification

## Purpose

Lets ExBurn callers select and inspect the ExCubecl runtime/backend and interpret runtime availability consistently with ExCubecl 0.9.0.

## Requirements

### Requirement: Runtime information is exposed
The system SHALL expose ExCubecl runtime information through the CubeCL bridge, including the active runtime and compiled backend information reported by ExCubecl.

#### Scenario: Runtime information is requested
- **WHEN** a caller requests CubeCL runtime information and ExCubecl returns runtime information
- **THEN** the system returns that runtime information without requiring direct ExCubecl calls

#### Scenario: Runtime information is unavailable
- **WHEN** a caller requests CubeCL runtime information and ExCubecl cannot provide it
- **THEN** the system returns an error describing why runtime information is unavailable

### Requirement: Runtime selection is exposed
The system SHALL allow callers to select an ExCubecl runtime/backend through the CubeCL bridge using ExCubecl runtime selectors.

#### Scenario: Supported runtime is selected
- **WHEN** a caller selects a runtime supported by the loaded ExCubecl build
- **THEN** the system selects that runtime and reports the selected runtime

#### Scenario: Unsupported runtime is selected
- **WHEN** a caller selects a runtime that is unknown or unsupported by the loaded ExCubecl build
- **THEN** the system returns an error and does not report a successful runtime change

### Requirement: Bridge initialization selects the requested runtime
The system SHALL use the backend requested during CubeCL bridge initialization to select the corresponding ExCubecl runtime before reporting initialization success.

#### Scenario: Initialization selects a supported backend
- **WHEN** a caller initializes the CubeCL bridge with a supported backend and runtime selection succeeds
- **THEN** initialization succeeds and the selected runtime matches the requested backend

#### Scenario: Initialization fails when runtime selection fails
- **WHEN** a caller initializes the CubeCL bridge but the requested backend cannot be selected
- **THEN** initialization returns an error describing the selection failure

### Requirement: Availability reflects runtime responsiveness
The system SHALL report CubeCL availability based on ExCubecl runtime responsiveness (NIF/runtime usable), not on GPU-hardware presence alone.

#### Scenario: Runtime is responsive with CPU fallback
- **WHEN** ExCubecl is loaded and its runtime responds while only CPU fallback is active
- **THEN** CubeCL availability is reported as available

#### Scenario: Runtime is not responsive
- **WHEN** ExCubecl is not loaded or its runtime does not respond
- **THEN** CubeCL availability is reported as unavailable

### Requirement: CUDA availability reflects runtime responsiveness
The system SHALL report CUDA availability using the same ExCubecl runtime responsiveness model selected for this change, rather than GPU-hardware probing.

#### Scenario: Runtime is responsive
- **WHEN** ExCubecl runtime is responsive
- **THEN** CUDA availability is reported as available

#### Scenario: Runtime is not responsive
- **WHEN** ExCubecl runtime is not responsive
- **THEN** CUDA availability is reported as unavailable

### Requirement: Top-level runtime convenience API
The system SHALL provide top-level ExBurn convenience functions for runtime information and runtime selection that delegate to the CubeCL bridge.

#### Scenario: Caller uses top-level runtime API
- **WHEN** a caller requests runtime information or selects a runtime through the top-level ExBurn API
- **THEN** the result matches the corresponding CubeCL bridge operation
