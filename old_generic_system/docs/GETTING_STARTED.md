# Predictive Maintenance - Getting Started

## Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

This will install:
- `sdv` and `ctgan` for synthetic data generation
- `numpy`, `pandas`, `scikit-learn` for data processing
- `matplotlib`, `seaborn` for visualization
- `scipy` for statistical tests

## Quick Start (Demo)

Run the quick demo to generate a small test dataset (1,000 samples):

```bash
python examples\quick_start.py
```

This will:
- Generate a seed dataset (50 samples per failure mode)
- Train a CTGAN model
- Generate 1,000 synthetic samples
- Run basic validation
- Save to `data/demo_dataset.csv`

**Expected time:** 2-3 minutes

## Full Dataset Generation

Generate the complete 50,000+ sample dataset:

```bash
python scripts\generate_synthetic_data.py --samples 50000 --output data\synthetic_dataset.csv
```

**Options:**
- `--samples`: Number of samples (default: 50000)
- `--normal-ratio`: Ratio of normal samples (default: 0.7 = 70%)
- `--epochs`: CTGAN training epochs (default: 300)
- `--seed-samples`: Samples per mode in seed dataset (default: 200)
- `--save-model`: Path to save trained model (default: models/ctgan_model.pkl)

**Expected time:** 10-15 minutes for 50,000 samples

### Using a Pre-trained Model

If you've already trained a model, skip training and just generate:

```bash
python scripts\generate_synthetic_data.py --samples 50000 --load-model models\ctgan_model.pkl --output data\new_dataset.csv
```

## Validation

Validate the generated dataset:

```bash
python scripts\validate_dataset.py --input data\synthetic_dataset.csv --plots --output-dir reports
```

This will:
- Check data quality (missing values, ranges, correlations)
- Validate failure mode distribution
- Check physical constraints
- Generate visualization plots (if `--plots` flag is used)

Validation reports and plots are saved to the `reports/` directory.

## Dataset Overview

The generated dataset contains **13 failure modes** for rotating machinery:

### Normal Operation
- Label: 0
- 70% of dataset (by default)

### Bearing Defects (Labels 1-4)
1. **Outer race defect** - High BPFO frequency, elevated temperature
2. **Inner race defect** - High BPFI frequency, higher temperature than outer race
3. **Ball/rolling element** - High BSF frequency
4. **Cage defect** - High FTF frequency

### Mechanical Faults (Labels 5-8)
5. **Unbalance** - Dominant 1X frequency peak
6. **Parallel misalignment** - High 2X and 3X frequencies
7. **Angular misalignment** - Very high 2X and 3X frequencies
8. **Mechanical looseness** - Multiple harmonics, especially 2X

### Motor/Electrical (Label 9)
9. **Broken rotor bar** - Increased current harmonics, phase imbalance

### Lubrication & Fluid (Labels 10-11)
10. **Insufficient lubrication** - High friction, elevated bearing temperature
11. **Cavitation (pumps)** - Broadband high-frequency noise, low pressure

### Operational (Label 12)
12. **Resonance** - Amplified vibration at natural frequency

## Sensor Features (47 total)

### Vibration (15 features)
- Time-domain: RMS, peak, crest factor, kurtosis, skewness
- Frequency-domain: 1X, 2X, 3X, 4X amplitudes
- Bearing frequencies: BPFO, BPFI, BSF, FTF

### Thermal (6 features)
- Bearing temperature, motor temperature, ambient
- Temperature rises, max hotspot

### Acoustic (4 features)
- RMS level, peak level, ultrasonic, frequency peak

### Electrical (7 features)
- Current, voltage, power factor, phase imbalance
- THD, active power, reactive power

### Operational (6 features)
- Load %, pressure, flow rate, efficiency, runtime hours, start/stop cycles

### Metadata (9 features)
- Timestamp, equipment ID, type, running speed, failure mode, label, severity

## Example Usage in Python

```python
import pandas as pd

# Load dataset
df = pd.read_csv('data/synthetic_dataset.csv')

# Filter by failure mode
bearing_faults = df[df['failure_mode'].str.contains('bearing')]

# Get normal operation samples
normal = df[df['failure_mode'] == 'normal']

# Get high-severity faults
critical = df[df['severity'] >= 7]

# Extract features for ML
feature_cols = [col for col in df.columns if col not in 
                ['timestamp', 'equipment_id', 'failure_mode', 'failure_label']]
X = df[feature_cols]
y = df['failure_label']
```

## Next Steps

1. ✅ Generate dataset
2. ✅ Validate data quality
3. 📊 Explore data distributions (see `reports/` visualizations)
4. 🤖 Train VLM or ML models on the dataset
5. 🔄 Iterate: Adjust generation parameters if needed

## Customization

To modify failure mode definitions or sensor ranges, edit:
```
config/data_schema.py
```

Then regenerate the dataset.

## Troubleshooting

**Issue:** Training is slow
- Reduce `--epochs` (default 300, try 100-150)
- Reduce `--seed-samples` (default 200, try 100)
- Enable GPU if available (edit `generate_synthetic_data.py`, set `cuda=True`)

**Issue:** Out of memory
- Generate smaller batches (reduce `--samples`)
- Reduce `--seed-samples`

**Issue:** Import errors
- Ensure all packages are installed: `pip install -r requirements.txt`
- Check Python version (3.8+ recommended)

## Questions?

Refer to:
- `docs/overview.txt` - Full project overview
- `docs/architecture_choice.txt` - GAN selection rationale
- `config/data_schema.py` - Complete data schema documentation
