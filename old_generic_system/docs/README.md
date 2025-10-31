# Predictive Maintenance - Synthetic Data Generation

This project generates synthetic sensor data for rotating machinery predictive maintenance using CTGAN (Conditional Tabular GAN).

## Features
- 13 distinct failure modes for rotating equipment (bearings, unbalance, misalignment, etc.)
- Multi-modal sensor fusion data (vibration, thermal, acoustic, electrical, operational)
- Conditional generation for balanced datasets
- 50,000+ synthetic samples with realistic distributions
- Statistical validation and quality metrics

## Requirements
See `requirements.txt`

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate synthetic dataset
```bash
python scripts/generate_synthetic_data.py --samples 50000 --output data/synthetic_dataset.csv
```

### 3. Validate generated data
```bash
python scripts/validate_dataset.py --input data/synthetic_dataset.csv
```

## Data Schema
- **Vibration**: Time-domain (RMS, peak, crest factor, kurtosis) + Frequency-domain (1X, 2X, 3X, bearing frequencies)
- **Thermal**: Bearing/motor temperatures, temperature rise
- **Acoustic**: Sound levels, ultrasonic measurements
- **Electrical**: Current, voltage, power factor, phase imbalance, THD
- **Operational**: Load, pressure, flow rate, runtime hours

## Failure Modes
1. Normal operation
2. Bearing outer race defect
3. Bearing inner race defect
4. Ball/rolling element defect
5. Bearing cage defect
6. Unbalance
7. Parallel misalignment
8. Angular misalignment
9. Mechanical looseness
10. Broken rotor bar
11. Insufficient lubrication
12. Cavitation (pumps)
13. Resonance

## Project Structure
```
Predictive_maintenance/
├── config/
│   └── data_schema.py          # Sensor ranges and failure mode definitions
├── scripts/
│   ├── generate_synthetic_data.py   # Main generator
│   └── validate_dataset.py          # Validation tools
├── data/
│   └── synthetic_dataset.csv        # Generated data (output)
├── models/
│   └── ctgan_model.pkl             # Trained CTGAN model (saved)
└── docs/
    ├── overview.txt                # Project overview
    └── architecture_choice.txt     # GAN architecture selection rationale
```

## Usage Notes
- Default ratio: 70% normal, 30% faults (distributed across 12 failure modes)
- Customize via `--normal_ratio` flag
- Model training takes ~5-10 minutes for 50k samples
- Generated data is ready for VLM training pipelines
