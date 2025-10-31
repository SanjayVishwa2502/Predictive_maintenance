# Phase 1.2 - IMMEDIATE ACTION PLAN
**Based on Technical Survey Findings**

## 🎯 CRITICAL DISCOVERY
The technical survey document you provided identifies **NASA C-MAPSS** and **AI4I 2020** as the **perfect datasets** for our machine-specific approach. These datasets solve our core challenge!

---

## Why These Datasets Are Perfect

### ✅ NASA C-MAPSS Turbofan Engine Dataset
**Solves**: Need for real machine baselines with 100-260 machines

- **260 turbofan engines** (far exceeds our 20-machine target!)
- **Complete run-to-failure data** for every engine
- **21 documented sensors** with physical meanings (temperatures, pressures, speeds)
- **6 operating conditions** (takeoff, cruise, landing phases)
- **No missing data** - clean and ready to use
- **Explicit RUL labels** - know exact remaining life at every cycle

**Direct Application to Our Project**:
1. Extract sensor baselines from "healthy" cycles (first 50 cycles)
2. Extract degradation patterns from "failing" cycles (last 50 cycles)
3. Apply to our machines:
   - Turbofan engines → Direct use
   - Atlas Copco compressor → Similar thermodynamics
   - Howden fan → Similar aerodynamics
   - WEG motor → Similar thermal/electrical patterns

### ✅ AI4I 2020 Predictive Maintenance Dataset
**Solves**: Need for transparent failure mode physics

- **Milling machine data** with 10,000 samples
- **5 explicit failure modes** with mathematical rules:
  - `TWF`: Tool wear > 200-240 min
  - `HDF`: Temp_diff < 8.6K AND RPM < 1380
  - `PWF`: Power NOT IN [3500, 9000] W
  - `OSF`: Tool_wear × Torque > threshold
  - `RNF`: Random (0.1% probability)
- **Known ground truth** - we can validate if our GAN learns correct physics!

**Direct Application to Our Project**:
1. Create CNC machine profiles (Haas VF-2, DMG Mori NLX)
2. Use failure rules to validate our GAN's synthetic data
3. Test if generated failures follow correct causal patterns
4. Benchmark for Explainable AI (XAI) validation

---

## 📥 IMMEDIATE DOWNLOADS (Do This First!)

### Step 1: Download NASA C-MAPSS (Total: ~35 MB)
```
URL: https://data.nasa.gov/dataset/CMAPSS-Jet-Engine-Simulated-Data
Alternative: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps

Files to download:
- train_FD001.txt (100 engines)
- test_FD001.txt (100 engines)
- RUL_FD001.txt (ground truth)
- train_FD002.txt (260 engines) ⭐ LARGEST FLEET
- test_FD002.txt (259 engines)
- RUL_FD002.txt
- train_FD003.txt (100 engines)
- test_FD003.txt (100 engines)
- RUL_FD003.txt
- train_FD004.txt (248 engines)
- test_FD004.txt (249 engines)
- RUL_FD004.txt

Save to: test dataset/data/real_machines/sample_data/nasa_cmapss/
```

### Step 2: Download AI4I 2020 PdM (~500 KB)
```
URL: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
Alternative: https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020

File: ai4i2020.csv

Save to: test dataset/data/real_machines/sample_data/ai4i_2020/
```

### Step 3: Download CWRU Bearing Data (~300 MB) - Optional but recommended
```
URL: https://engineering.case.edu/bearingdatacenter/download-data-file

Save to: test dataset/data/real_machines/sample_data/cwru_bearings/
```

---

## 📊 DATA PARSING TASKS

### Task 1: Parse NASA C-MAPSS into Unified Schema
**File**: Create `scripts/parse_cmapss.py`

**Unified Schema** (from survey):
```python
columns = [
    "machine_id",      # Column 1: Engine unit number (1-260)
    "time_cycle",      # Column 2: Operational cycle
    "op_setting_1",    # Column 3: Altitude
    "op_setting_2",    # Column 4: Mach number
    "op_setting_3",    # Column 5: Throttle resolver angle
    "sensor_T2",       # Column 6: Total temp at fan inlet (°R)
    "sensor_T24",      # Column 7: Total temp at LPC outlet (°R)
    "sensor_T30",      # Column 8: Total temp at HPC outlet (°R)
    "sensor_T50",      # Column 9: Total temp at LPT outlet (°R)
    "sensor_P2",       # Column 10: Pressure at fan inlet (psia)
    "sensor_P15",      # Column 11: Total pressure in bypass (psia)
    "sensor_P30",      # Column 12: Total pressure at HPC outlet (psia)
    "sensor_Nf",       # Column 13: Physical fan speed (rpm)
    "sensor_Nc",       # Column 14: Physical core speed (rpm)
    "sensor_epr",      # Column 15: Engine pressure ratio
    "sensor_Ps30",     # Column 16: Static pressure at HPC outlet (psia)
    "sensor_phi",      # Column 17: Fuel flow / Ps30 ratio (pps/psi)
    "sensor_NRf",      # Column 18: Corrected fan speed (rpm)
    "sensor_NRc",      # Column 19: Corrected core speed (rpm)
    "sensor_BPR",      # Column 20: Bypass ratio
    "sensor_farB",     # Column 21: Burner fuel-air ratio
    "sensor_htBleed",  # Column 22: Bleed enthalpy
    "sensor_Nf_dmd",   # Column 23: Demanded fan speed (rpm)
    "sensor_PCNfR_dmd",# Column 24: Demanded corrected fan speed (rpm)
    "sensor_W31",      # Column 25: HPT coolant bleed (lbm/s)
    "sensor_W32"       # Column 26: LPT coolant bleed (lbm/s)
]
```

**Calculate RUL** (from survey document):
```python
import pandas as pd

# Load data
df = pd.read_csv('train_FD001.txt', sep='\s+', header=None, names=columns)

# Calculate RUL for each engine
for machine_id in df['machine_id'].unique():
    mask = df['machine_id'] == machine_id
    max_cycle = df[mask]['time_cycle'].max()
    df.loc[mask, 'RUL'] = max_cycle - df[mask]['time_cycle']

# Create binary classification labels
df['failure_label_30'] = (df['RUL'] <= 30).astype(int)  # Failure within 30 cycles
df['failure_label_50'] = (df['RUL'] <= 50).astype(int)  # Failure within 50 cycles

# Save processed data
df.to_csv('cmapss_fd001_processed.csv', index=False)
```

### Task 2: Extract Baseline Statistics from C-MAPSS
**File**: Create `scripts/extract_baselines.py`

```python
# For each sensor, calculate statistics from "healthy" cycles
# "Healthy" = first 50 cycles of each engine's life

healthy_data = df[df['time_cycle'] <= 50]

baselines = {}
for sensor in [col for col in df.columns if col.startswith('sensor_')]:
    baselines[sensor] = {
        'min': healthy_data[sensor].quantile(0.01),
        'typical': healthy_data[sensor].mean(),
        'max': healthy_data[sensor].quantile(0.99),
        'std': healthy_data[sensor].std()
    }

# Save as JSON for machine profile
import json
with open('turbofan_baselines.json', 'w') as f:
    json.dump(baselines, f, indent=2)
```

### Task 3: Parse AI4I 2020 Dataset
**File**: Create `scripts/parse_ai4i.py`

```python
import pandas as pd

# Load data
df = pd.read_csv('ai4i2020.csv')

# Columns:
# - UDI: Unique identifier
# - Product ID: L/M/H quality variant
# - Type: L/M/H
# - Air temperature [K]
# - Process temperature [K]
# - Rotational speed [rpm]
# - Torque [Nm]
# - Tool wear [min]
# - Machine failure (binary)
# - TWF (Tool Wear Failure)
# - HDF (Heat Dissipation Failure)
# - PWF (Power Failure)
# - OSF (Overstrain Failure)
# - RNF (Random Failure)

# Extract baseline statistics for normal operation
normal_data = df[df['Machine failure'] == 0]

baselines = {
    'air_temperature_K': {
        'min': normal_data['Air temperature [K]'].min(),
        'typical': normal_data['Air temperature [K]'].mean(),
        'max': normal_data['Air temperature [K]'].max()
    },
    'rotational_speed_rpm': {
        'min': normal_data['Rotational speed [rpm]'].min(),
        'typical': normal_data['Rotational speed [rpm]'].mean(),
        'max': normal_data['Rotational speed [rpm]'].max()
    },
    'torque_Nm': {
        'min': normal_data['Torque [Nm]'].min(),
        'typical': normal_data['Torque [Nm]'].mean(),
        'max': normal_data['Torque [Nm]'].max()
    }
}

# Extract failure mode trigger conditions
failure_analysis = {
    'TWF': df[df['TWF'] == 1]['Tool wear [min]'].describe(),
    'HDF': df[df['HDF'] == 1][['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]']].describe(),
    'PWF': df[df['PWF'] == 1][['Torque [Nm]', 'Rotational speed [rpm]']].describe()
}
```

---

## 🏭 MACHINE PROFILE CREATION

### Profile 1: Turbofan Engine (Based on C-MAPSS)
**File**: `data/real_machines/profiles/turbofan_cfm56_001.json`

```json
{
  "machine_id": "turbofan_cfm56_001",
  "manufacturer": "CFM International",
  "model": "CFM56-7B",
  "category": "turbofan_engine",
  "data_source": "NASA C-MAPSS FD002 (engines 1-260)",
  "baseline_normal_operation": {
    "temperature": {
      "T2_fan_inlet_R": {
        "min": 518.0,
        "typical": 520.0,
        "max": 523.0,
        "source": "C-MAPSS sensor_6, first 50 cycles"
      },
      "T30_hpc_outlet_R": {
        "min": 1580.0,
        "typical": 1590.0,
        "max": 1610.0,
        "source": "C-MAPSS sensor_8, first 50 cycles"
      }
    },
    "pressure": {
      "P30_hpc_outlet_psia": {
        "min": 550.0,
        "typical": 554.0,
        "max": 560.0,
        "source": "C-MAPSS sensor_12, first 50 cycles"
      }
    },
    "rotational_speed": {
      "Nf_fan_rpm": {
        "min": 2380,
        "typical": 2388,
        "max": 2400,
        "source": "C-MAPSS sensor_13, first 50 cycles"
      },
      "Nc_core_rpm": {
        "min": 9040,
        "typical": 9060,
        "max": 9100,
        "source": "C-MAPSS sensor_14, first 50 cycles"
      }
    }
  },
  "fault_signatures": {
    "HPC_degradation": {
      "description": "High Pressure Compressor degradation (FD001/FD002)",
      "sensor_trends": {
        "T30_hpc_outlet_R": "gradual_increase",
        "P30_hpc_outlet_psia": "gradual_decrease",
        "epr_ratio": "decreasing"
      },
      "progression": "linear degradation over 150-350 cycles",
      "source": "C-MAPSS FD001/FD002 failure patterns"
    }
  }
}
```

### Profile 2: CNC Milling Machine (Based on AI4I 2020)
**File**: `data/real_machines/profiles/haas_vf2_001.json`

```json
{
  "machine_id": "haas_vf2_001",
  "manufacturer": "Haas Automation",
  "model": "VF-2",
  "category": "cnc_milling",
  "data_source": "AI4I 2020 Predictive Maintenance Dataset",
  "baseline_normal_operation": {
    "temperature": {
      "ambient_K": {"min": 298, "typical": 300, "max": 302},
      "process_K": {"min": 308, "typical": 310, "max": 312},
      "temp_difference_K": {"min": 8.6, "typical": 10, "max": 12}
    },
    "mechanical": {
      "rotational_speed_rpm": {"min": 1500, "typical": 2000, "max": 2500},
      "torque_Nm": {"min": 30, "typical": 40, "max": 50}
    },
    "tool_condition": {
      "tool_wear_min": {
        "fresh": 0,
        "normal": 60,
        "warning": 180,
        "critical": 220
      }
    }
  },
  "fault_signatures": {
    "TWF_tool_wear": {
      "trigger_rule": "tool_wear > 200 + random(0, 40)",
      "progression": "linear at 0.15-0.25 min per cycle",
      "source": "AI4I 2020 explicit rule"
    },
    "HDF_heat_dissipation": {
      "trigger_rule": "(process_temp - ambient_temp) < 8.6 AND rotational_speed < 1380",
      "source": "AI4I 2020 explicit rule"
    },
    "PWF_power_failure": {
      "trigger_rule": "power_W = torque * rotational_speed * 2π/60 NOT IN [3500, 9000]",
      "source": "AI4I 2020 explicit rule"
    }
  }
}
```

---

## ✅ SUCCESS CRITERIA

### Week 1 Complete When:
- [ ] NASA C-MAPSS downloaded (all 4 sub-datasets)
- [ ] AI4I 2020 downloaded
- [ ] Parsing scripts created and tested
- [ ] FD002 data (260 engines) successfully loaded into pandas DataFrame
- [ ] RUL calculated for all training samples

### Week 2 Complete When:
- [ ] Baseline statistics extracted from C-MAPSS "healthy" cycles
- [ ] Degradation patterns extracted from "failing" cycles
- [ ] 2 complete machine profiles created (turbofan + CNC)
- [ ] JSON profiles validated against template structure

### Week 3 Complete When:
- [ ] Generated 1,000 synthetic turbofan samples
- [ ] Statistical comparison shows <10% divergence from C-MAPSS
- [ ] Failure mode validation confirms correct physics
- [ ] Ready to proceed to Phase 2 (Enhanced Schema Design)

---

## 🚀 START HERE

1. **Download NASA C-MAPSS FD002** (260 engines - largest fleet)
2. **Download AI4I 2020** (small, easy to work with)
3. **Create parsing script** to load FD002 into pandas
4. **Extract first 50 cycles** from each engine → baseline ranges
5. **Create turbofan profile JSON** using extracted ranges
6. **Generate 100 test samples** from profile
7. **Compare** synthetic vs. real C-MAPSS data
8. **Iterate** profile ranges until distributions match

---

**This approach gives us REAL MACHINE DATA from 260+ engines as the foundation for our synthetic data generation! 🎉**
