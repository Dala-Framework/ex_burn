# lora-adapters Specification

## Purpose

Allow ExBurn users to configure and use LoRA and QLoRA adapters for supported model layers.

## Requirements

### Requirement: LoRA adapters can be configured for supported layers
The system SHALL allow callers to configure LoRA adapter parameters (at minimum rank and alpha/scaling) for supported ExBurn model layers.

#### Scenario: LoRA configuration is created
- **WHEN** a caller provides valid LoRA configuration for a supported layer
- **THEN** the system accepts the configuration and exposes it as part of the model/training setup

#### Scenario: Invalid LoRA configuration is provided
- **WHEN** a caller provides invalid LoRA configuration (such as non-positive rank)
- **THEN** the system returns a clear validation error

### Requirement: LoRA adapters can be applied to supported models
The system SHALL apply configured LoRA adapters to supported model layers without changing the base model's non-adapted parameter shapes.

#### Scenario: LoRA is applied to a supported layer
- **WHEN** a caller applies a valid LoRA configuration to a supported model
- **THEN** the resulting model includes trainable adapter parameters for the configured layers

### Requirement: QLoRA can be enabled when supported
The system SHALL allow QLoRA to be enabled for supported quantized base layers when the active runtime/backend supports the required quantization path.

#### Scenario: QLoRA is enabled on a supported backend
- **WHEN** a caller enables QLoRA for a supported quantized layer on a supported backend
- **THEN** the system enables adapter training using the quantized base weights

#### Scenario: QLoRA is requested on an unsupported path
- **WHEN** a caller enables QLoRA on an unsupported backend or layer type
- **THEN** the system returns a clear unsupported-capability error

### Requirement: Adapter parameters participate in training
The system SHALL include LoRA/QLoRA adapter parameters in training updates according to the configured training setup.

#### Scenario: Training runs with LoRA enabled
- **WHEN** a caller trains a model with LoRA adapters enabled
- **THEN** adapter parameters are updated by training while frozen base parameters remain unchanged unless explicitly unfrozen
