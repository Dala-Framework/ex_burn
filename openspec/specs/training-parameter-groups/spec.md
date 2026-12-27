# training-parameter-groups Specification

## Purpose

Support parameter groups and multiple optimizers so different model parameters can be trained with different optimization settings.

## Requirements

### Requirement: Parameters can be assigned to training groups
The system SHALL allow callers to assign model parameters to named or indexed parameter groups for training.

#### Scenario: Parameter groups are configured
- **WHEN** a caller configures training with valid parameter group assignments
- **THEN** the system accepts the grouping and uses it during optimization steps

#### Scenario: Invalid parameter group assignment is provided
- **WHEN** a caller assigns a parameter to an unknown group or provides an invalid grouping
- **THEN** the system returns a clear validation error

### Requirement: Optimizer settings can differ per parameter group
The system SHALL allow different optimizer settings (at minimum learning rate/weight decay) to be configured per parameter group.

#### Scenario: Group-specific optimizer settings are applied
- **WHEN** a caller configures distinct optimizer settings for multiple parameter groups and runs training
- **THEN** each group's parameters are updated using that group's configured settings

### Requirement: Multiple optimizers can be used in one training run
The system SHALL support configuring more than one optimizer for a single training run when parameter groups are used.

#### Scenario: Multiple optimizers update their groups
- **WHEN** a caller configures multiple optimizers mapped to disjoint parameter groups and runs a training step
- **THEN** each optimizer updates only its assigned parameter group

#### Scenario: Optimizer group mapping is ambiguous
- **WHEN** a caller configures overlapping or incomplete optimizer-to-group mappings
- **THEN** the system returns a clear validation error before applying updates
