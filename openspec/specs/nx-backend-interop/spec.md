# nx-backend-interop Specification

## Purpose

Define how ExBurn tensors interoperate with other Nx backends and batched Nx workflows.

## Requirements

### Requirement: ExBurn tensors can be transferred to binary-compatible Nx backends
The system SHALL allow an ExBurn-backed tensor to be copied or transferred to a binary-compatible Nx backend without changing its shape, type, or values.

#### Scenario: Transfer ExBurn tensor to Nx.BinaryBackend
- **WHEN** a user transfers an ExBurn-backed tensor to `Nx.BinaryBackend`
- **THEN** the resulting tensor has the same shape, type, and values and can be used by Nx.BinaryBackend operations

#### Scenario: Copy ExBurn tensor to Nx.BinaryBackend
- **WHEN** a user copies an ExBurn-backed tensor to `Nx.BinaryBackend`
- **THEN** the original ExBurn-backed tensor remains usable and the copied tensor has the same shape, type, and values

### Requirement: Binary-backed tensors can be moved into ExBurn
The system SHALL accept tensors from binary-compatible Nx backends when copying or transferring them into `ExBurn.Backend`.

#### Scenario: Transfer Nx.BinaryBackend tensor to ExBurn
- **WHEN** a user transfers an `Nx.BinaryBackend` tensor to `ExBurn.Backend`
- **THEN** the resulting tensor is backed by ExBurn and preserves the original shape, type, and values

### Requirement: ExBurn tensors can be split into batches
The system SHALL implement batched tensor splitting for ExBurn-backed tensors so Nx batch workflows can consume them.

#### Scenario: Batch an ExBurn tensor evenly
- **WHEN** a user requests batches for an ExBurn-backed tensor whose leading axis divides evenly by the requested batch size
- **THEN** the system returns batches in order, each with the requested batch size and matching tensor values

#### Scenario: Batch an ExBurn tensor with leftover elements
- **WHEN** a user requests batches for an ExBurn-backed tensor whose leading axis does not divide evenly by the requested batch size
- **THEN** the system returns batches in order and applies Nx batch leftover semantics (repeat padding by default, or discard when requested)

### Requirement: Unsupported interop operations fail explicitly
The system SHALL raise a structured ExBurn error when an interop callback cannot be supported safely.

#### Scenario: Unsupported pointer interop is requested
- **WHEN** a user invokes an ExBurn backend pointer interop callback that is outside supported capabilities
- **THEN** the system raises an `ExBurn.Error` that identifies the unsupported operation
