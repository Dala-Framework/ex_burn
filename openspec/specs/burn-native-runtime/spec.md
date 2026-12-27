# burn-native-runtime Specification

## Purpose

Ensure ExBurn's native runtime runs on Burn 0.22.1 while preserving existing tensor and NIF behavior.

## Requirements

### Requirement: Native runtime uses Burn 0.22.1
The system SHALL build and run the native ExBurn runtime against Burn 0.22.1.

#### Scenario: Native dependency is upgraded
- **WHEN** the native NIF dependencies are resolved for a supported build
- **THEN** the Burn crates used by the native runtime resolve to version 0.22.1

### Requirement: Existing tensor operations remain compatible after upgrade
The system SHALL preserve existing externally observable tensor operation behavior after the Burn 0.22.1 migration.

#### Scenario: Existing NIF operation is executed
- **WHEN** a caller invokes an existing tensor operation that was supported before the upgrade
- **THEN** the operation completes with behavior equivalent to the pre-upgrade contract for valid inputs

#### Scenario: Existing error behavior is preserved
- **WHEN** a caller invokes an existing tensor operation with invalid inputs
- **THEN** the operation returns an error consistent with the existing ExBurn error contract

### Requirement: Existing device selection behavior remains available
The system SHALL preserve existing device availability and device-transfer behavior after the Burn 0.22.1 migration.

#### Scenario: Device availability is queried
- **WHEN** a caller queries GPU availability or device name through existing APIs
- **THEN** the system returns a result using the same API contract as before the upgrade

#### Scenario: Tensor is moved between supported devices
- **WHEN** a caller moves a tensor to CPU or an available GPU device using existing APIs
- **THEN** the returned tensor preserves the input data and shape semantics
