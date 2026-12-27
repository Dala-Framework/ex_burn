# nx-linalg-support Specification

## Purpose

Define predictable Nx.LinAlg behavior when computations run on ExBurn.

## Requirements

### Requirement: Feasible Nx.LinAlg operations execute on ExBurn
The system SHALL execute Nx.LinAlg operations that can be expressed with supported ExBurn backend and defn compiler tensor operations.

#### Scenario: Norm computation succeeds
- **WHEN** a user computes an Nx.LinAlg norm on an ExBurn-backed tensor using a norm variant supported by available ExBurn tensor operations
- **THEN** the system returns a tensor result with the expected values

#### Scenario: Matrix product LinAlg path succeeds
- **WHEN** a user computes an Nx.LinAlg matrix operation that lowers to ExBurn-supported multiplication and reduction primitives
- **THEN** the system returns the expected result without requiring a non-ExBurn backend

### Requirement: Unsupported Nx.LinAlg operations fail explicitly
The system SHALL report an explicit ExBurn capability error when an Nx.LinAlg operation requires backend or compiler support that ExBurn does not provide.

#### Scenario: Unsupported decomposition is requested
- **WHEN** a user invokes an Nx.LinAlg decomposition or solver operation that requires unsupported ExBurn callbacks or kernels
- **THEN** the system raises an `ExBurn.Error` that identifies the unsupported operation or capability boundary

### Requirement: Nx.LinAlg integration is regression-tested
The system SHALL include automated tests covering at least one supported Nx.LinAlg workflow and one unsupported Nx.LinAlg capability boundary through ExBurn.

#### Scenario: LinAlg compatibility tests run
- **WHEN** the project test suite runs for the Nx integration change
- **THEN** the LinAlg support and unsupported-boundary tests execute and pass
