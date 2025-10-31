# Old Generic System - Archived

**Date Archived:** October 29, 2025

This folder contains the original generic synthetic data generation system before transitioning to the machine-specific approach.

## Contents

- `config/data_schema.py` - Original generic schema with uniform ranges for all machines
- `scripts/generate_synthetic_data.py` - Original CTGAN generator (generic)
- `scripts/validate_dataset.py` - Original validation suite
- `data/test_dataset.csv` - Test dataset with 100 generic samples
- `docs/README.md` - Original project README
- `docs/GETTING_STARTED.md` - Original user guide

## Why Archived

The generic approach treated all motors/pumps/fans with the same temperature ranges and vibration profiles. The new machine-specific system creates unique digital profiles for each specific machine model (e.g., Siemens 1LA7 vs ABB M3BP), providing more realistic and accurate synthetic data.

## To Use Old System

If you need to reference or run the old generic system:

```bash
# Copy files back to main directory
# Or run directly from this folder
python old_generic_system/scripts/generate_synthetic_data.py --samples 1000
```

## New System Location

The new machine-specific system is in the main project directory with:
- Machine profiles in `data/real_machines/profiles/`
- Updated scripts in `scripts/`
- Enhanced schema in `config/machine_specific_schema.py`
