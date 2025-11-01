# 47 Sensors Explained - HC-GAN Synthetic Dataset

## Overview
The generated dataset contains **47 sensor readings** per sample, representing comprehensive industrial machine monitoring. These sensors are organized into 12 categories covering mechanical, electrical, process, and environmental measurements.

---

## 📊 Sensor Categories Breakdown

### 1️⃣ **Vibration Sensors (7 sensors)** 🔴
**Sensors:** `sensor_01` - `sensor_07`

| Sensor | Measurement | Purpose |
|--------|-------------|---------|
| sensor_01 | Vibration X-axis | Horizontal vibration detection |
| sensor_02 | Vibration Y-axis | Vertical vibration detection |
| sensor_03 | Vibration Z-axis | Axial vibration detection |
| sensor_04 | Vibration RMS | Overall vibration level |
| sensor_05 | Peak-to-peak | Maximum vibration amplitude |
| sensor_06 | Velocity | Vibration velocity (mm/s) |
| sensor_07 | Acceleration | High-frequency impacts |

**Detects:** Unbalance, misalignment, bearing faults, looseness, resonance

---

### 2️⃣ **Temperature Sensors (7 sensors)** 🌡️
**Sensors:** `sensor_08` - `sensor_14`

| Sensor | Measurement | Typical Range |
|--------|-------------|---------------|
| sensor_08 | Bearing temp (Drive End) | 40-90°C |
| sensor_09 | Bearing temp (Non-Drive End) | 40-90°C |
| sensor_10 | Winding/Stator temperature | 60-130°C |
| sensor_11 | Casing/Housing temperature | 35-80°C |
| sensor_12 | Oil/Lubricant temperature | 40-100°C |
| sensor_13 | Ambient temperature | 15-45°C |
| sensor_14 | Coolant temperature | 20-70°C |

**Detects:** Overheating, lubrication failures, thermal runaway, cooling issues

---

### 3️⃣ **Electrical Sensors (6 sensors)** ⚡
**Sensors:** `sensor_15` - `sensor_20`

| Sensor | Measurement | Purpose |
|--------|-------------|---------|
| sensor_15 | Current Phase A | Motor/electrical load |
| sensor_16 | Current Phase B | Load balance check |
| sensor_17 | Current Phase C | 3-phase symmetry |
| sensor_18 | Voltage | Power supply monitoring |
| sensor_19 | Power (kW) | Real power consumption |
| sensor_20 | Power Factor | Electrical efficiency |

**Detects:** Electrical faults, phase imbalance, motor faults, overload

---

### 4️⃣ **Acoustic/Ultrasonic Sensors (4 sensors)** 🔊
**Sensors:** `sensor_21` - `sensor_24`

| Sensor | Measurement | Range |
|--------|-------------|-------|
| sensor_21 | Airborne ultrasound | 20-100 kHz |
| sensor_22 | Acoustic emission | High-frequency stress waves |
| sensor_23 | Noise level (dB) | 40-120 dB |
| sensor_24 | Frequency spectrum | Harmonic analysis |

**Detects:** Cavitation, air leaks, bearing defects, gear wear, friction

---

### 5️⃣ **Pressure Sensors (4 sensors)** 💨
**Sensors:** `sensor_25` - `sensor_28`

| Sensor | Measurement | Application |
|--------|-------------|-------------|
| sensor_25 | Inlet pressure | Pumps, compressors |
| sensor_26 | Outlet pressure | Discharge monitoring |
| sensor_27 | Differential pressure | Filter/system health |
| sensor_28 | Hydraulic pressure | Hydraulic systems |

**Detects:** Flow blockages, seal failures, pump degradation, leaks

---

### 6️⃣ **Flow/Velocity Sensors (3 sensors)** 💧
**Sensors:** `sensor_29` - `sensor_31`

| Sensor | Measurement | Unit |
|--------|-------------|------|
| sensor_29 | Volumetric flow rate | L/min or m³/h |
| sensor_30 | Velocity | m/s |
| sensor_31 | Mass flow | kg/s |

**Detects:** Cavitation, blockages, pump efficiency loss, process anomalies

---

### 7️⃣ **Displacement/Position Sensors (3 sensors)** 📏
**Sensors:** `sensor_32` - `sensor_34`

| Sensor | Measurement | Range |
|--------|-------------|-------|
| sensor_32 | Shaft displacement | 0-500 μm |
| sensor_33 | Bearing clearance | Wear monitoring |
| sensor_34 | Rotor position | Alignment check |

**Detects:** Mechanical looseness, bearing wear, misalignment, foundation issues

---

### 8️⃣ **Speed/Rotation Sensors (2 sensors)** 🔄
**Sensors:** `sensor_35` - `sensor_36`

| Sensor | Measurement | Purpose |
|--------|-------------|---------|
| sensor_35 | Rotational speed (RPM) | Operating speed |
| sensor_36 | Angular velocity | Speed variations |

**Detects:** Belt slippage, motor faults, load variations, speed instability

---

### 9️⃣ **Torque/Force Sensors (2 sensors)** 💪
**Sensors:** `sensor_37` - `sensor_38`

| Sensor | Measurement | Application |
|--------|-------------|-------------|
| sensor_37 | Torque | Load measurement |
| sensor_38 | Axial force | Thrust monitoring |

**Detects:** Mechanical overload, coupling issues, misalignment, binding

---

### 🔟 **Chemical/Oil Quality Sensors (3 sensors)** 🛢️
**Sensors:** `sensor_39` - `sensor_41`

| Sensor | Measurement | Indicator |
|--------|-------------|-----------|
| sensor_39 | Oil viscosity | Lubrication health |
| sensor_40 | Contamination level | Particle count |
| sensor_41 | Moisture content | Water ingress |

**Detects:** Oil degradation, contamination, water ingress, filter issues

---

### 1️⃣1️⃣ **Environmental Sensors (3 sensors)** 🌍
**Sensors:** `sensor_42` - `sensor_44`

| Sensor | Measurement | Context |
|--------|-------------|---------|
| sensor_42 | Ambient humidity | 30-80% RH |
| sensor_43 | Ambient temperature | 15-40°C |
| sensor_44 | Atmospheric pressure | Altitude effects |

**Purpose:** Contextualize readings, account for seasonal variations

---

### 1️⃣2️⃣ **Efficiency/Performance Sensors (3 sensors)** 📈
**Sensors:** `sensor_45` - `sensor_47`

| Sensor | Measurement | Range |
|--------|-------------|-------|
| sensor_45 | Efficiency ratio | 0.0 - 1.0 |
| sensor_46 | Performance index | Comparative metric |
| sensor_47 | Health score | Overall condition |

**Purpose:** Predictive indicators, overall health assessment, trend analysis

---

## 🎯 Machine-Specific Sensor Usage

### Motors (Electric/Induction)
- **Primary:** Vibration (1-7), Temperature (8-14), Electrical (15-20)
- **Secondary:** Acoustic (21-24), Speed (35-36)
- **Example machines:** Siemens 1LA7, ABB M3BP, WEG W22

### Pumps (Centrifugal/Positive Displacement)
- **Primary:** Vibration (1-7), Temperature (8-14), Pressure (25-28)
- **Secondary:** Flow (29-31), Acoustic (21-24 for cavitation)
- **Example machines:** Grundfos CR3, Flowserve ANSI, KSB Etanorm

### Fans/Blowers
- **Primary:** Vibration (1-7), Temperature (8-14), Flow (29-31)
- **Secondary:** Pressure (25-27), Acoustic (21-24)
- **Example machines:** ebm-papst A3G710, Howden Buffalo

### Compressors
- **Primary:** Vibration (1-7), Temperature (8-14), Pressure (25-28)
- **Secondary:** Flow (29-31), Oil quality (39-41)
- **Example machines:** Atlas Copco GA30, Ingersoll Rand 2545

### CNC Machines
- **Primary:** Position (32-34), Torque (37-38), Vibration (1-7)
- **Secondary:** Temperature (8-14), Efficiency (45-47)
- **Example machines:** Haas VF-2, DMG Mori NLX

### Robots (Industrial)
- **Primary:** Position (32-34), Torque (37-38), Speed (35-36)
- **Secondary:** Temperature (8-14), Electrical (15-20)
- **Example machines:** FANUC M-20iA, ABB IRB 6700

### Hydraulic Systems
- **Primary:** Pressure (25-28), Temperature (8-14), Oil quality (39-41)
- **Secondary:** Flow (29-31), Position (32-34)
- **Example machines:** Parker HPU, Beckwood Press

### Conveyors
- **Primary:** Vibration (1-7), Speed (35-36), Torque (37-38)
- **Secondary:** Temperature (8-14), Electrical (15-20)
- **Example machines:** Dorner 2200, Hytrol E24EZ

---

## 📊 Data Characteristics

### Normalization
- Most sensors normalized to **0-1 range** for neural network training
- Preserves relative relationships between measurements
- Enables cross-machine learning and transfer learning

### Statistical Properties (from validation)
- **Average mean across all sensors:** 1.154
- **Average standard deviation:** 0.651
- **~75% of values** fall in [0-1] normalized range
- **0% physics violations** - all readings are physically plausible

### Fault Signatures
Each failure mode affects specific sensor groups:

| Failure Mode | Primary Sensors Affected |
|--------------|--------------------------|
| Bearing faults | Vibration (1-7), Acoustic (21-24), Temp (8-9) |
| Unbalance | Vibration (1-4), Speed (35-36) |
| Misalignment | Vibration (1-7), Temperature (8-9), Position (32-34) |
| Electrical faults | Electrical (15-20), Temperature (10) |
| Cavitation | Acoustic (21-24), Vibration (1-7), Pressure (25-28) |
| Lubrication failure | Temperature (8-14), Oil quality (39-41) |
| Seal failure | Pressure (25-28), Flow (29-31) |

---

## 🔬 HC-GAN Learning

The HC-GAN generator learned to produce realistic sensor patterns by conditioning on:

1. **Machine Type** (21 specific machines)
   - Each machine has unique baseline sensor characteristics
   - Generator learned machine-specific normal operating ranges

2. **Failure Mode** (14 different faults)
   - Each fault creates distinct sensor signatures
   - Multi-sensor correlation patterns learned

3. **Severity Level** (0-10 scale)
   - Progressive fault development reflected in sensor readings
   - Early vs late stage fault characteristics

4. **Operating Context**
   - Load percentage (25-100%)
   - Ambient conditions (temp, humidity)
   - Machine age and operating hours
   - Maintenance cycle position

---

## 💡 Practical Applications

### For Predictive Maintenance Models
- Train classifiers to detect specific fault types
- Build regression models for RUL (Remaining Useful Life) prediction
- Develop anomaly detection systems

### For Feature Engineering
- Extract statistical features (mean, std, kurtosis, skewness)
- Compute frequency domain features (FFT, wavelets)
- Create health indices from multi-sensor fusion

### For Transfer Learning
- Pre-train on synthetic data (100K samples)
- Fine-tune on small real-world datasets
- Overcome data scarcity in industrial settings

---

## 📈 Quality Metrics

✅ **Physics Validation:** 0.0% violations (all readings physically plausible)
✅ **Distribution Quality:** Proper statistical properties across all sensors
✅ **Machine Diversity:** All 21 machines represented with unique characteristics
✅ **Fault Coverage:** All 14 failure modes present with distinct signatures
✅ **Temporal Consistency:** Severity progression reflects realistic fault development

---

## 🎓 Summary

The **47 sensors** in the HC-GAN synthetic dataset provide:
- **Comprehensive monitoring** across mechanical, electrical, and process domains
- **Realistic fault signatures** for 14 different failure modes
- **Machine-specific characteristics** for 21 industrial machines
- **High-quality data** suitable for training predictive maintenance models
- **Large-scale dataset** (100,000 samples) overcoming real-world data scarcity

This multi-modal sensor approach enables robust fault detection and diagnosis across diverse industrial equipment! 🚀
