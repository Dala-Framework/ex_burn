# operation-dispatch Specification

## Purpose

Define modular operation dispatch for ExBurn's Nx backend and defn compiler so supported tensor operations remain consistent and new operations can be added through explicit dispatch units.

## Requirements

### Requirement: Backend operations are dispatched through modular handlers
The system SHALL dispatch supported Nx backend operations through modular operation handlers rather than a single monolithic dispatch implementation.

#### Scenario: Supported backend operation is evaluated
- **WHEN** Nx invokes a backend operation that ExBurn supports
- **THEN** the system resolves the corresponding operation handler and returns the expected backend result

#### Scenario: Unsupported backend operation is evaluated
- **WHEN** Nx invokes a backend operation that ExBurn does not support
- **THEN** the system returns a structured unsupported-operation error that identifies the operation

### Requirement: Defn compiler operations are dispatched through modular handlers
The system SHALL dispatch supported defn compiler operations through modular operation handlers aligned with the supported tensor operation surface.

#### Scenario: Supported defn expression is compiled
- **WHEN** the defn compiler evaluates an expression operation that ExBurn supports
- **THEN** the system resolves the corresponding operation handler and produces the expected tensor result

#### Scenario: Unsupported defn expression is compiled
- **WHEN** the defn compiler evaluates an expression operation that ExBurn does not support
- **THEN** the system returns a structured unsupported-operation error that identifies the operation

### Requirement: Operation coverage is explicit
The system SHALL provide an explicit mapping of supported backend and defn compiler operations to their handlers.

#### Scenario: Operation support is inspected
- **WHEN** a maintainer inspects the operation dispatch configuration
- **THEN** the system exposes the supported operation set and the handler responsible for each operation
