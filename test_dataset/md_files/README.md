# Machine-Specific Predictive Maintenance System

## Overview
This folder contains the **machine-specific approach** to synthetic data generation for predictive maintenance. Unlike the generic system (archived in `old_generic_system/`), this approach creates digital twins of specific industrial equipment models with accurate manufacturer specifications.

## Project Structure
```
test dataset/
├── README.md                          # This file
├── PHASED_APPROACH.md                 # 12-week implementation plan (6 phases)
├── PHASE_1.1_COMPLETE.md              # Phase 1.1 completion summary
│
├── templates/
│   └── machine_profile_template.json  # Template for creating machine profiles
│
├── docs/
│   ├── MACHINE_CATALOG.md             # 20 target machines with specifications
│   └── data_sources.md                # Data collection tracking registry
│
├── data/
│   └── real_machines/
│       ├── profiles/                  # Machine-specific JSON profiles (to be created)
│       └── sample_data/               # Real machine sample data (to be collected)
│
├── config/                            # Configuration files (Phase 2)
├── scripts/                           # Python scripts (Phase 3+)
└── models/                            # Trained GAN models (Phase 4+)
```

## Key Differences from Generic System

### Generic System (Archived)
- **Approach**: One-size-fits-all ranges for entire machine categories
- **Example**: All motors use same temperature range (40-70°C)
- **Limitation**: Cannot capture machine-specific characteristics
- **Use Case**: Quick prototyping, general understanding

### Machine-Specific System (This Folder)
- **Approach**: Individual digital profiles for each machine model
- **Example**: Siemens 1LA7 5.5kW motor has specific bearing temps (45-65°C), WEG W22 200kW has different profile
- **Advantage**: Realistic synthetic data matching real equipment behavior
- **Use Case**: Production-ready predictive maintenance systems

## Target Machines
20 industrial machines across 10 categories:
1. **Electric Motors** (3): Siemens 1LA7 5.5kW, ABB M3BP 45kW, WEG W22 200kW
2. **Pumps** (3): Grundfos CR3, Flowserve ANSI, KSB Etanorm
3. **Fans** (2): Howden FD9, Twin City SISW
4. **Compressors** (2): Atlas Copco GA30, Ingersoll Rand R-Series
5. **Hydraulic Systems** (2): Bosch Rexroth A4VG, Parker PV
6. **CNC Machines** (2): Haas VF-2, DMG Mori NLX
7. **Conveyors** (2): Dorner 2200, FlexLink XBLC
8. **Industrial Robots** (2): FANUC M-20iA, ABB IRB 6700
9. **Transformers** (1): Siemens GEAFOL 1000 kVA
10. **Cooling Towers** (1): Baltimore Aircoil VXT

See `docs/MACHINE_CATALOG.md` for detailed specifications.

## Current Status
**Phase 1.1 COMPLETE** ✅
- Machine selection finalized (20 machines)
- Profile template created
- Folder structure established
- Data source registry initialized

**Phase 1.2 NEXT** 🔄
- Collect manufacturer datasheets
- Download open bearing datasets (CWRU, IMS, FEMTO, MFPT)
- Acquire bearing specifications (SKF, Timken, NSK)
- Access ISO 20816 vibration standards

## Implementation Phases

### Phase 1: Real Machine Data Collection (3 weeks)
- **1.1**: Machine selection and template creation ✅
- **1.2**: Data source collection (in progress)
- **1.3**: Create 20 complete JSON machine profiles

### Phase 2: Enhanced Schema Design (1 week)
- Add machine-specific fields (model, serial, age, load condition)
- Refine sensor features (bearing temps, winding temp, oil temp)
- Create machine registry

### Phase 3: Machine-Specific GAN (2-3 weeks)
- Hierarchical conditional CTGAN (machine type → specific model)
- Profile-aware sampling using JSON baselines
- Multi-level conditioning implementation

### Phase 4: Training & Validation (1-2 weeks)
- Generate seed data from physics-based calculations
- Train separate GANs per category (5 models recommended)
- Validate against real equipment behavior

### Phase 5: Production Pipeline (1 week)
- Automated data generation scripts
- Quality assurance checks
- Export utilities

### Phase 6: VLM/Edge AI Preparation (2-3 weeks)
- Format data for vision-language models
- Edge deployment optimization
- Real-time monitoring integration

## Technology Stack
- **GAN Framework**: CTGAN (Conditional Tabular GAN) from SDV library
- **Python**: 3.11.0
- **Key Libraries**: numpy, pandas, matplotlib, seaborn, scipy, tqdm
- **Standards**: ISO 10816/20816 (vibration), NEMA MG1 (motors), IEEE C57 (transformers)

## Machine Profile Template
Each machine profile includes:
- **Specifications**: Manufacturer, model, power rating, bearings, frame size
- **Baseline Operation**: Normal vibration, temperature, electrical, acoustic parameters
- **Load Profiles**: Behavior at 25%, 50%, 75%, 100% load
- **Fault Signatures**: Failure mode progressions with timelines
- **Maintenance Schedule**: Inspection intervals, lubrication cycles
- **Data Sources**: Documentation references

Example: `templates/machine_profile_template.json` (Siemens 1LA7 motor)

## Next Steps
1. **Review machine catalog** - Modify list if needed to match your facility equipment
2. **Choose approach**:
   - Option A: Continue with all 20 machines (12 weeks)
   - Option B: Pilot with 5 machines first (4-6 weeks)
   - Option C: Customize machine list with your actual equipment
3. **Begin Phase 1.2** - Start collecting manufacturer datasheets and specifications

## Contact & Support
All future work on the machine-specific approach will be done within this `test dataset/` folder. The old generic system remains available in `old_generic_system/` for reference.

---

**Last Updated**: Phase 1.1 Complete
**Current Phase**: 1.2 - Data Source Collection
**Target Completion**: 12 weeks from Phase 1.2 start
