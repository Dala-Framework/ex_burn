# Spec Delta

## MODIFIED Requirements

### Requirement: Runtime errors preserve operation context
The system SHALL preserve operation context when a runtime adapter fails, returning a structured `ExBurn.Error` that includes the failed operation identity and failure reason. When a failure originates from the NIF/runtime boundary, the error reason SHALL include the underlying failure message and available call context.

#### Scenario: Adapter failure
- **WHEN** a runtime adapter returns or raises a failure for a tensor operation
- **THEN** the system surfaces an `ExBurn.Error` that includes the failed operation identity and the failure reason

#### Scenario: NIF boundary failure includes context
- **WHEN** a NIF-backed runtime operation fails during execution
- **THEN** the surfaced `ExBurn.Error` identifies the operation and includes the underlying NIF failure message
