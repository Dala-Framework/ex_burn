# nx-compatibility Specification

## Purpose

Ensure ExBurn's Nx integration works with Nx 1.1.0 for defn compilation and serving workflows.

## Requirements

### Requirement: Defn compiler runs on supported Nx versions
The system SHALL execute `ExBurn.Defn.Compiler`-compiled defn functions correctly on supported Nx versions including Nx 1.1.0.

#### Scenario: Defn computation succeeds on Nx 1.1.0
- **WHEN** a user compiles and runs a supported defn computation using `ExBurn.Defn.Compiler` under Nx 1.1.0
- **THEN** the computation returns the expected result without Nx API compatibility errors

### Requirement: Serving runs on supported Nx versions
The system SHALL run `ExBurn.Serving` inference workflows correctly on supported Nx versions including Nx 1.1.0.

#### Scenario: Serving inference succeeds on Nx 1.1.0
- **WHEN** a user builds and runs an ExBurn serving with a supported model input under Nx 1.1.0
- **THEN** the serving returns the expected inference result without Nx.Serving compatibility errors

### Requirement: Compatibility regressions are covered by tests
The system SHALL include automated tests for Nx 1.1.0-relevant defn compiler and serving behavior touched by this change.

#### Scenario: Compatibility tests run
- **WHEN** the project test suite is executed against the supported Nx 1.1.0 dependency set
- **THEN** the new/updated compatibility tests execute and pass
