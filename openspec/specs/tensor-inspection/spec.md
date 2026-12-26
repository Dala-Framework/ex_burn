# tensor-inspection Specification

## Purpose

Define inspect preview behavior for ExBurn-backed tensors so inspection stays readable for large tensors.

## Requirements

### Requirement: Large tensor inspection omits inline data preview
The system SHALL omit an inline data preview when inspecting an ExBurn-backed tensor whose element count exceeds the preview limit.

#### Scenario: Large tensor is inspected
- **WHEN** a user inspects an ExBurn-backed tensor with more elements than the preview limit
- **THEN** the inspection includes tensor metadata and does not include an inline `data:` preview

### Requirement: Small tensor inspection includes inline data preview
The system SHALL include an inline data preview when inspecting an ExBurn-backed tensor whose element count is within the preview limit.

#### Scenario: Small tensor is inspected
- **WHEN** a user inspects an ExBurn-backed tensor with element count within the preview limit
- **THEN** the inspection includes tensor metadata and an inline `data:` preview
