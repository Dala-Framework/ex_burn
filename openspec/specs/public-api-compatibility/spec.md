# public-api-compatibility Specification

## Purpose

Preserve ExBurn's existing public API while internal modules are reorganized into a modular, pluggable architecture.

## Requirements

### Requirement: Existing public functions remain callable
The system SHALL keep existing public functions and signatures callable for the documented ExBurn API surface affected by this refactor.

#### Scenario: Existing caller uses a preserved API
- **WHEN** user code calls an existing public ExBurn function with previously valid arguments
- **THEN** the call succeeds with behavior equivalent to the pre-refactor API contract

### Requirement: Compatibility wrappers cover moved internals
The system SHALL provide compatibility wrappers for public modules or functions that are relocated during modularization.

#### Scenario: Caller uses a deprecated entry point
- **WHEN** user code calls a public function that has been moved to a new internal location
- **THEN** the compatibility wrapper delegates to the new implementation and preserves the original call contract

### Requirement: Deprecations are discoverable
The system SHALL mark compatibility wrappers as deprecated with guidance to the supported replacement.

#### Scenario: Deprecated wrapper is inspected
- **WHEN** a maintainer or user reads the deprecated wrapper documentation or compile-time deprecation metadata
- **THEN** the wrapper identifies itself as deprecated and points to the supported API or module
