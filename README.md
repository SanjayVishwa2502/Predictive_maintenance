# Predictive Maintenance - Machine-Specific Synthetic Data Generation# Predictive Maintenance - Synthetic Data Generation



## 🎯 OverviewThis project generates synthetic sensor data for rotating machinery predictive maintenance using CTGAN (Conditional Tabular GAN).

This project generates **machine-specific** synthetic sensor data for industrial equipment predictive maintenance using advanced GAN technology. Each machine model has its own digital twin with accurate manufacturer specifications.

## Features

## 📁 Project Structure- 13 distinct failure modes for rotating equipment (bearings, unbalance, misalignment, etc.)

```- Multi-modal sensor fusion data (vibration, thermal, acoustic, electrical, operational)

Predictive_maintenance/- Conditional generation for balanced datasets

├── test dataset/              # 🆕 ACTIVE: Machine-specific approach- 50,000+ synthetic samples with realistic distributions

│   ├── README.md             # Detailed documentation- Statistical validation and quality metrics

│   ├── PHASED_APPROACH.md    # 12-week implementation plan

│   ├── templates/            # Machine profile templates## Requirements

│   ├── docs/                 # Machine catalog & data sourcesSee `requirements.txt`

│   ├── data/                 # Real machine profiles & sample data

│   ├── config/               # Configuration files (Phase 2+)## Quick Start

│   ├── scripts/              # Python scripts (Phase 3+)

│   └── models/               # Trained GAN models (Phase 4+)### 1. Install dependencies

│```bash

├── old_generic_system/        # 📦 ARCHIVED: Generic approach (reference)pip install -r requirements.txt

│   ├── README_ARCHIVE.md     # Archive documentation```

│   ├── config/               # Generic data schema

│   ├── scripts/              # Generic generators### 2. Generate synthetic dataset

│   └── data/                 # Test datasets```bash

│python scripts/generate_synthetic_data.py --samples 50000 --output data/synthetic_dataset.csv

├── .venv/                     # Python virtual environment```

├── requirements.txt           # Python dependencies

└── README.md                  # This file### 3. Validate generated data

``````bash

python scripts/validate_dataset.py --input data/synthetic_dataset.csv

## 🔄 System Evolution```



### Old Approach (Archived) ❌## Data Schema

- **Generic ranges** for entire machine categories- **Vibration**: Time-domain (RMS, peak, crest factor, kurtosis) + Frequency-domain (1X, 2X, 3X, bearing frequencies)

- Same temperature/vibration for all motors regardless of size- **Thermal**: Bearing/motor temperatures, temperature rise

- Quick prototyping but unrealistic for production- **Acoustic**: Sound levels, ultrasonic measurements

- **Electrical**: Current, voltage, power factor, phase imbalance, THD

### New Approach (Active) ✅- **Operational**: Load, pressure, flow rate, runtime hours

- **Machine-specific digital twins** with real manufacturer specs

- 20 real industrial machines profiled individually## Failure Modes

- Realistic synthetic data matching actual equipment behavior1. Normal operation

2. Bearing outer race defect

## 🚀 Getting Started3. Bearing inner race defect

4. Ball/rolling element defect

### 1. Set up Python environment5. Bearing cage defect

```bash6. Unbalance

# Activate virtual environment7. Parallel misalignment

.venv\Scripts\activate8. Angular misalignment

9. Mechanical looseness

# Install dependencies10. Broken rotor bar

pip install -r requirements.txt11. Insufficient lubrication

```12. Cavitation (pumps)

13. Resonance

### 2. Explore the machine-specific system

```bash## Project Structure

cd "test dataset"```

# Read README.md for detailed informationPredictive_maintenance/

```├── config/

│   └── data_schema.py          # Sensor ranges and failure mode definitions

### 3. Current Status├── scripts/

**Phase 1.1 Complete** ✅│   ├── generate_synthetic_data.py   # Main generator

- 20 target machines selected and documented│   └── validate_dataset.py          # Validation tools

- Machine profile template created├── data/

- Folder structure established│   └── synthetic_dataset.csv        # Generated data (output)

├── models/

**Phase 1.2 Next** 🔄│   └── ctgan_model.pkl             # Trained CTGAN model (saved)

- Collecting manufacturer datasheets└── docs/

- Gathering bearing specifications    ├── overview.txt                # Project overview

- Downloading open datasets (CWRU, IMS, FEMTO)    └── architecture_choice.txt     # GAN architecture selection rationale

```

## 🎯 Target Equipment (20 Machines)

## Usage Notes

### Electric Motors (3)- Default ratio: 70% normal, 30% faults (distributed across 12 failure modes)

- Siemens 1LA7 5.5kW- Customize via `--normal_ratio` flag

- ABB M3BP 45kW  - Model training takes ~5-10 minutes for 50k samples

- WEG W22 200kW- Generated data is ready for VLM training pipelines


### Pumps (3)
- Grundfos CR3
- Flowserve ANSI
- KSB Etanorm

### Fans, Compressors, Hydraulics, CNCs, Conveyors, Robots, Transformers, Cooling Towers
See `test dataset/docs/MACHINE_CATALOG.md` for complete list with specifications.

## 📊 Technology Stack
- **GAN**: CTGAN (Conditional Tabular GAN) from SDV library
- **Python**: 3.11.0
- **Libraries**: numpy, pandas, matplotlib, seaborn, scipy, tqdm
- **Standards**: ISO 10816/20816, NEMA MG1, IEEE C57

## 📖 Documentation
- **Main Guide**: `test dataset/README.md` - Complete system documentation
- **Machine Catalog**: `test dataset/docs/MACHINE_CATALOG.md` - 20 machines with specs
- **Implementation Plan**: `test dataset/PHASED_APPROACH.md` - 12-week roadmap
- **Old System**: `old_generic_system/README_ARCHIVE.md` - Generic system reference

## ⚙️ Requirements
See `requirements.txt` for complete dependencies:
- ctgan==0.7.0
- sdv==1.2.0
- numpy>=1.24.0
- pandas>=2.0.0
- matplotlib>=3.7.0
- seaborn>=0.12.0
- scipy>=1.10.0
- tqdm>=4.65.0

## 🔧 Development Status
**Current Phase**: 1.2 - Data Source Collection  
**Next Milestone**: Create 20 complete machine profiles  
**Target Completion**: 12 weeks from Phase 1.2 start

---

**All active development is in the `test dataset/` folder.**
