# tensor-runtime Specification

## Purpose

Define a pluggable tensor runtime contract so ExBurn can execute tensor operations through a selectable runtime while keeping Burn NIF as the default.

## Requirements

### Requirement: Default runtime remains available
The system SHALL provide a built-in Burn NIF tensor runtime as the default runtime when no alternative runtime is configured.

#### Scenario: Default runtime is used
- **WHEN** a user performs tensor operations without configuring a custom runtime
- **THEN** the system executes those operations using the built-in Burn NIF runtime

### Requirement: Runtime adapter contract covers supported tensor operations
The system SHALL define a runtime adapter contract that covers the tensor operations ExBurn exposes, including creation, inspection, arithmetic, reductions, linear algebra, shape manipulation, type/device conversion, and resource management.

#### Scenario: Supported operation is invoked through an adapter
- **WHEN** ExBurn executes a supported tensor operation through a configured runtime adapter
- **THEN** the adapter receives the operation request and returns the operation result or a structured error

#### Scenario: Unsupported operation is requested
- **WHEN** a configured runtime adapter does not support a requested operation
- **THEN** the system returns a structured unsupported-operation error that identifies the operation

### Requirement: Runtime adapters are substitutable
The system SHALL allow a compatible runtime adapter to be substituted for the default runtime without changing caller-facing tensor operation semantics.

#### Scenario: Custom runtime is used in tests
- **WHEN** a test configures a compatible custom runtime adapter
- **THEN** tensor operations invoked by ExBurn use that adapter and produce the adapter's results through the same ExBurn APIs

### Requirement: Runtime errors preserve operation context
The system SHALL preserve operation context when a runtime adapter fails, returning a structured `ExBurn.Error` that includes the failed operation identity and failure reason. When a failure originates from the NIF/runtime boundary, the error reason SHALL include the underlying failure message and available call context.

#### Scenario: Adapter failure
- **WHEN** a runtime adapter returns or raises a failure for a tensor operation
- **THEN** the system surfaces an `ExBurn.Error` that includes the failed operation identity and the failure reason

#### Scenario: NIF boundary failure includes context
- **WHEN** a NIF-backed runtime operation fails during execution
- **THEN** the surfaced `ExBurn.Error` identifies the operation and includes the underlying NIF failure message
