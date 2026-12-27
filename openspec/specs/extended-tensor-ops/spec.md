# extended-tensor-ops Specification

## Purpose

Expose selected Burn 0.22.x tensor, activation, and loss operations through ExBurn's existing NIF and Elixir API style.

## Requirements

### Requirement: New elementwise math operations are available
The system SHALL expose Burn 0.22.x elementwise math operations selected by this change, including `hypot`.

#### Scenario: Hypot is computed
- **WHEN** a caller applies `hypot` to two compatible tensors
- **THEN** the system returns a tensor containing elementwise hypotenuse results with preserved shape semantics

### Requirement: New activation operations are available
The system SHALL expose Burn 0.22.x activation operations selected by this change (at minimum Mish, SiLU/Swish, LogSigmoid, HardTanh, RReLU, and Threshold where supported by Burn).

#### Scenario: Activation is applied
- **WHEN** a caller applies a supported new activation to a tensor with valid parameters
- **THEN** the system returns a tensor with the activation applied using Burn 0.22.1 semantics

#### Scenario: Invalid activation parameter is provided
- **WHEN** a caller applies a supported activation with invalid parameters
- **THEN** the system returns a clear validation error

### Requirement: New loss and distance operations are available
The system SHALL expose Burn 0.22.x loss/distance operations selected by this change through the same API style as existing ExBurn losses/ops.

#### Scenario: Supported loss is computed
- **WHEN** a caller computes a supported new loss or distance with compatible inputs
- **THEN** the system returns the computed tensor or scalar loss value according to the operation contract

#### Scenario: Incompatible loss inputs are provided
- **WHEN** a caller computes a supported new loss with incompatible shapes or values
- **THEN** the system returns a clear error describing the incompatibility

### Requirement: New operations follow ExBurn API conventions
The system SHALL expose each supported new operation through Rust NIF and Elixir-facing APIs consistent with existing ExBurn naming and error conventions.

#### Scenario: Caller uses Elixir API
- **WHEN** a caller invokes a supported new operation from Elixir
- **THEN** the call uses the documented ExBurn API shape and returns the same success/error envelope style as comparable existing operations
