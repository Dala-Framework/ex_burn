# graph-capture Specification

## Purpose

Expose Burn graph-capture execution capabilities in ExBurn when the active runtime supports them.

## Requirements

### Requirement: Graph capture can be started and ended
The system SHALL provide an API to start and end graph capture for supported execution paths.

#### Scenario: Graph capture is recorded
- **WHEN** a caller starts graph capture, executes supported operations, and ends capture on a supported runtime
- **THEN** the system returns a captured graph handle or equivalent result that can be reused

### Requirement: Captured graph can be replayed
The system SHALL allow a captured graph to be replayed with compatible inputs on a supported runtime.

#### Scenario: Captured graph is replayed
- **WHEN** a caller replays a previously captured graph with compatible inputs
- **THEN** the system executes the captured operations and returns outputs equivalent to eager execution for those inputs

#### Scenario: Replay inputs are incompatible
- **WHEN** a caller replays a captured graph with incompatible input shapes or types
- **THEN** the system returns a clear validation error

### Requirement: Unsupported graph capture is reported clearly
The system SHALL report unsupported graph-capture requests clearly for runtimes/backends that do not support the feature.

#### Scenario: Capture requested on unsupported runtime
- **WHEN** a caller requests graph capture on an unsupported runtime/backend
- **THEN** the system returns a clear unsupported-capability error without corrupting runtime state
