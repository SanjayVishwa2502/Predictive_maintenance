# Dataset Integration Strategy for Machine-Specific GAN

## Overview
This document outlines how to integrate public industrial datasets with our machine-specific synthetic data generation approach. The survey document identifies 3 primary fleet-level datasets and several specialized datasets that can be used as seed data and validation benchmarks.

## Primary Datasets for Integration

### 1. NASA C-MAPSS Turbofan Engine Dataset ✅ **HIGHEST PRIORITY**
**Source**: NASA Prognostics Center of Excellence (PCoE)
**URL**: https://data.nasa.gov/dataset/CMAPSS-Jet-Engine-Simulated-Data

**Relevance to Our Project**:
- Fleet of 100-260 turbofan engines (exceeds our 20-machine target)
- Complete run-to-failure time-series data
- 21 sensors + 3 operational settings = 24 features
- Clean, complete data with no missing values
- Precise RUL (Remaining Useful Life) labels

**Four Sub-Datasets**:
| Dataset | Engines (Train/Test) | Operating Conditions | Fault Modes |
|---------|---------------------|---------------------|-------------|
| FD001 | 100 / 100 | 1 (Sea Level) | 1 (HPC Degradation) |
| FD002 | 260 / 259 | 6 (Varied) | 1 (HPC Degradation) |
| FD003 | 100 / 100 | 1 (Sea Level) | 2 (HPC + Fan) |
| FD004 | 248 / 249 | 6 (Varied) | 2 (HPC + Fan) |

**Sensor Mapping** (21 sensors):
```
T2   - Total temperature at fan inlet (°R)
T24  - Total temperature at LPC outlet (°R)
T30  - Total temperature at HPC outlet (°R)
T50  - Total temperature at LPT outlet (°R)
P2   - Pressure at fan inlet (psia)
P15  - Total pressure in bypass-duct (psia)
P30  - Total pressure at HPC outlet (psia)
Nf   - Physical fan speed (rpm)
Nc   - Physical core speed (rpm)
epr  - Engine pressure ratio (P50/P2)
Ps30 - Static pressure at HPC outlet (psia)
phi  - Ratio of fuel flow to Ps30 (pps/psi)
NRf  - Corrected fan speed (rpm)
NRc  - Corrected core speed (rpm)
BPR  - Bypass Ratio
farB - Burner fuel-air ratio
htBleed - Bleed Enthalpy
Nf_dmd - Demanded fan speed (rpm)
PCNfR_dmd - Demanded corrected fan speed (rpm)
W31  - HPT coolant bleed (lbm/s)
W32  - LPT coolant bleed (lbm/s)
```

**Integration Plan**:
- **Phase 1.2**: Download all 4 sub-datasets (FD001-FD004)
- **Phase 1.3**: Create turbofan engine machine profiles based on sensor characteristics
- **Phase 3**: Use as primary training data for turbomachinery category
- **Phase 4**: Use as validation benchmark for our synthetic data quality

---

### 2. SCANIA Component X Dataset ✅ **SECONDARY PRIORITY**
**Source**: SCANIA AB (Swedish commercial vehicle manufacturer)
**URL**: Via research paper - https://arxiv.org/abs/2401.15199

**Relevance to Our Project**:
- Fleet of 5,000+ trucks (far exceeds our target)
- Real-world operational time-series data
- Focus on single anonymized engine component
- 107 features (counters and histograms from sensors)
- Time-to-event (TTE) labels for survival analysis

**Data Structure**:
1. `train_operational_readouts.csv` - Time-series sensor data
2. `train_tte.csv` - Time-to-event (failure timing) data
3. `train_specifications.csv` - Truck specifications (model, engine type)

**Challenges**:
- All features anonymized (no physical meaning available)
- Requires pure statistical learning (no domain knowledge possible)

**Integration Plan**:
- **Phase 1.2**: Attempt to locate and download dataset
- **Phase 1.3**: Use as reference for heavy-duty vehicle profiles
- **Phase 4**: Use for testing model robustness on anonymized data

---

### 3. SCANIA APS Failure Dataset ⚠️ **LOW PRIORITY**
**Source**: UCI Machine Learning Repository
**URL**: https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks

**Relevance to Our Project**:
- 60,000 failure events from truck fleet
- 170 features (anonymized histograms)
- Focus on Air Pressure System (APS) failures

**Challenges**:
- Extreme class imbalance (59:1 ratio)
- 70%+ missing values in many features
- Static snapshots (not explicit time-series)
- All features anonymized

**Integration Plan**:
- **Phase 1.2**: Download for reference only
- **Use Case**: Benchmark for data quality handling techniques
- **Not recommended** for primary machine profile creation

---

## Specialized Manufacturing Datasets

### 4. AI4I 2020 Predictive Maintenance Dataset ✅ **VALIDATION DATASET**
**Source**: UCI Machine Learning Repository / Kaggle
**URL**: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

**Relevance to Our Project**:
- Synthetic milling machine data (10,000 samples)
- **Transparent failure modes** with explicit rules
- 6 operational features + 5 failure type labels

**Features**:
- Air Temperature [K]
- Process Temperature [K]
- Rotational Speed [rpm]
- Torque [Nm]
- Tool Wear [min]
- Product Type (L/M/H quality variants)

**Failure Modes** (with known causal rules):
1. **TWF** - Tool Wear Failure (tool wear > 200-240 min)
2. **HDF** - Heat Dissipation Failure (temp diff < 8.6K AND rpm < 1380)
3. **PWF** - Power Failure (power outside 3500-9000W range)
4. **OSF** - Overstrain Failure (tool_wear × torque > threshold)
5. **RNF** - Random Failures (0.1% probability)

**Integration Plan**:
- **Phase 1.2**: Download immediately (small dataset)
- **Phase 1.3**: Create detailed CNC milling machine profile (Haas VF-2, DMG Mori NLX)
- **Phase 3**: Use as "ground truth" for validating our GAN's ability to generate failure modes
- **Phase 6**: Use for XAI (Explainable AI) validation - test if our model can identify correct failure causes

---

### 5. SECOM Semiconductor Manufacturing Dataset
**Source**: UCI Machine Learning Repository
**URL**: https://archive.ics.uci.edu/dataset/179/secom

**Relevance**: Process anomaly detection (not machine-specific, but useful for quality control modeling)
- 1,567 wafers, 590 process features
- High dimensionality, missing data challenges
- Not directly applicable to our 20-machine approach

---

### 6. Bosch Production Line Performance Dataset
**Source**: Kaggle Competition
**URL**: https://www.kaggle.com/c/bosch-production-line-performance

**Relevance**: Part-level tracking through production line
- 1.1M+ parts tracked through stations
- 3,000+ features (numeric, categorical, timestamps)
- Not machine-specific (part-centric structure)
- Useful for understanding production line dynamics

---

## Integration Workflow for Phase 1.2-1.3

### Step 1: Download Priority Datasets (Week 1)
```bash
# Priority Order:
1. NASA C-MAPSS (all 4 sub-datasets) - ~10MB total
2. AI4I 2020 PdM - ~500KB
3. SCANIA APS - ~5MB
4. SECOM - ~2MB
5. SCANIA Component X (if available) - size unknown
```

### Step 2: Extract Machine Characteristics (Week 1-2)
From **NASA C-MAPSS**:
- Identify sensor baseline ranges from "normal operation" cycles
- Calculate statistical distributions (mean, std, min, max) for each sensor
- Map to physical turbofan components (fan, compressor, turbine)
- Define operating condition profiles (6 conditions in FD002/FD004)
- Extract degradation patterns (early, middle, late stage)

From **AI4I 2020**:
- Extract operational parameter ranges for milling machines
- Document explicit failure mode rules
- Calculate load-dependent temperature relationships
- Define tool wear progression rates

### Step 3: Create Machine Profiles (Week 2-3)
**Turbofan Engine Profile** (based on C-MAPSS):
```json
{
  "machine_id": "turbofan_cfm56_7b",
  "manufacturer": "CFM International",
  "category": "turbofan_engine",
  "baseline_normal_operation": {
    "temperature": {
      "T2_fan_inlet_R": {"min": 518.0, "typical": 520.0, "max": 523.0},
      "T24_lpc_outlet_R": {"min": 640.0, "typical": 642.0, "max": 645.0},
      "T30_hpc_outlet_R": {"min": 1580.0, "typical": 1590.0, "max": 1610.0}
    },
    "pressure": {
      "P2_fan_inlet_psia": {"min": 14.6, "typical": 14.7, "max": 14.8},
      "P30_hpc_outlet_psia": {"min": 550.0, "typical": 554.0, "max": 560.0}
    },
    "rotational_speed": {
      "Nf_fan_rpm": {"min": 2380, "typical": 2388, "max": 2400},
      "Nc_core_rpm": {"min": 9040, "typical": 9060, "max": 9100}
    }
  },
  "fault_signatures": {
    "HPC_degradation": {
      "description": "High Pressure Compressor degradation",
      "sensor_trends": {
        "T30_hpc_outlet_R": "gradual_increase",
        "P30_hpc_outlet_psia": "gradual_decrease",
        "epr_ratio": "decreasing"
      }
    }
  }
}
```

**CNC Milling Machine Profile** (based on AI4I 2020):
```json
{
  "machine_id": "haas_vf2_001",
  "manufacturer": "Haas Automation",
  "model": "VF-2",
  "baseline_normal_operation": {
    "temperature": {
      "ambient_K": {"min": 298, "typical": 300, "max": 302},
      "process_K": {"min": 308, "typical": 310, "max": 312}
    },
    "mechanical": {
      "rotational_speed_rpm": {"min": 1500, "typical": 2000, "max": 2500},
      "torque_Nm": {"min": 30, "typical": 40, "max": 50}
    },
    "tool_condition": {
      "tool_wear_min": {"fresh": 0, "normal": 60, "warning": 180, "critical": 220}
    }
  },
  "fault_signatures": {
    "TWF_tool_wear": {
      "trigger_rule": "tool_wear > 200 + random(0, 40)",
      "progression": "linear at 0.15-0.25 min per cycle"
    },
    "PWF_power_failure": {
      "trigger_rule": "torque_Nm * rotational_speed_rpm * 2π/60 NOT IN [3500, 9000] W",
      "conditions": "instantaneous when power out of range"
    }
  }
}
```

### Step 4: Validate Against Real Data (Week 3)
- Generate 1,000 synthetic samples using initial profiles
- Compare statistical distributions to real C-MAPSS data
- Adjust profile ranges to match real data characteristics
- Validate failure mode signatures against known patterns

---

## Data Schema Mapping

### Unified Schema (from survey document)
```python
unified_schema = {
    "machine_id": "int",          # Unique machine identifier
    "time_cycle": "int",          # Operational cycle/timestamp
    "op_setting_1": "float",      # Operating condition 1
    "op_setting_2": "float",      # Operating condition 2
    "op_setting_3": "float",      # Operating condition 3
    "sensor_T2": "float",         # Temperature sensor 1
    "sensor_T24": "float",        # Temperature sensor 2
    # ... (21 sensors total)
    "sensor_W32": "float",        # Flow sensor
    "RUL": "int",                 # Remaining Useful Life (target)
    "failure_label_30": "binary"  # Binary: failure within 30 cycles
}
```

### RUL Calculation (from survey)
```python
# For each machine in training data:
max_cycle = df[df['machine_id'] == machine]['time_cycle'].max()
df.loc[df['machine_id'] == machine, 'RUL'] = max_cycle - df['time_cycle']

# Binary classification label (failure imminent within window):
df['failure_label_30'] = (df['RUL'] <= 30).astype(int)
```

---

## Recommended Action Plan

### Immediate Actions (This Week):
1. ✅ **Download NASA C-MAPSS** - All 4 sub-datasets (FD001-FD004)
2. ✅ **Download AI4I 2020** - Small, clean, perfect for validation
3. ✅ **Explore CWRU Bearing Dataset** - For bearing frequency validation

### Phase 1.2 Completion (Next 2 Weeks):
1. Parse C-MAPSS data into unified schema
2. Calculate sensor statistics for 100-260 engines
3. Extract baseline ranges for "healthy" operation (first 50 cycles)
4. Document degradation patterns (last 50 cycles before failure)
5. Create detailed turbofan engine profiles

### Phase 1.3 Integration (Week 3-4):
1. Map C-MAPSS findings to our 20-machine catalog
2. Apply turbofan insights to: Atlas Copco compressor, Howden fan (similar thermodynamics)
3. Apply AI4I milling rules to: Haas VF-2, DMG Mori NLX CNC machines
4. Cross-validate profiles with manufacturer datasheets

---

## Key Insights from Survey

### What Makes C-MAPSS Ideal:
- **Complete trajectories**: Every engine has full health-to-failure history
- **Interpretable features**: All 21 sensors have documented physical meanings
- **No missing data**: Clean, ready for immediate use
- **Benchmark status**: Can compare our synthetic data quality to 1000+ published papers

### What Makes AI4I Valuable:
- **Known ground truth**: Failure rules are explicitly defined
- **XAI validation**: Can verify if our GAN learns correct causal relationships
- **Transparent physics**: Temperature, power, wear relationships are deterministic

### Integration Philosophy:
> "Use C-MAPSS for **quantity** (100-260 machines), AI4I for **quality** (transparent physics), and manufacturer datasheets for **specificity** (exact machine models)."

---

## Next Steps
1. **Download datasets** using provided URLs
2. **Parse C-MAPSS** into unified schema format
3. **Extract statistics** for baseline profile creation
4. **Update machine profiles** in `data/real_machines/profiles/`
5. **Proceed to Phase 2** schema design with real data ranges
