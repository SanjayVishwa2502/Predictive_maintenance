# Sensor Column Name Mapping Reference

This document provides the mapping between generic sensor names and descriptive names in the HC-GAN synthetic dataset.

## Files
- **Original file:** `hcgan_synthetic_10k.csv` (generic sensor_01 to sensor_47)
- **Named file:** `hcgan_synthetic_10k_named.csv` (descriptive sensor names)

## Complete Sensor Name Mapping

### Vibration Sensors (1-7)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_01 | vibration_x_axis | Horizontal vibration (X-axis) |
| sensor_02 | vibration_y_axis | Vertical vibration (Y-axis) |
| sensor_03 | vibration_z_axis | Axial vibration (Z-axis) |
| sensor_04 | vibration_rms | Root Mean Square vibration level |
| sensor_05 | vibration_peak_to_peak | Maximum vibration amplitude |
| sensor_06 | vibration_velocity | Vibration velocity (mm/s) |
| sensor_07 | vibration_acceleration | High-frequency acceleration (g) |

### Temperature Sensors (8-14)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_08 | temperature_bearing_de | Drive End bearing temperature |
| sensor_09 | temperature_bearing_nde | Non-Drive End bearing temperature |
| sensor_10 | temperature_winding | Motor winding/stator temperature |
| sensor_11 | temperature_casing | Casing/housing temperature |
| sensor_12 | temperature_oil | Lubricant/oil temperature |
| sensor_13 | temperature_ambient | Ambient air temperature |
| sensor_14 | temperature_coolant | Coolant/cooling system temperature |

### Electrical Sensors (15-20)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_15 | current_phase_a | Phase A current |
| sensor_16 | current_phase_b | Phase B current |
| sensor_17 | current_phase_c | Phase C current |
| sensor_18 | voltage | Voltage measurement |
| sensor_19 | power_kw | Real power (kilowatts) |
| sensor_20 | power_factor | Electrical power factor |

### Acoustic Sensors (21-24)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_21 | acoustic_ultrasound | Airborne ultrasound (20-100 kHz) |
| sensor_22 | acoustic_emission | Acoustic emission (stress waves) |
| sensor_23 | acoustic_noise_db | Noise level (decibels) |
| sensor_24 | acoustic_frequency_spectrum | Frequency domain analysis |

### Pressure Sensors (25-28)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_25 | pressure_inlet | Inlet/suction pressure |
| sensor_26 | pressure_outlet | Outlet/discharge pressure |
| sensor_27 | pressure_differential | Differential pressure |
| sensor_28 | pressure_hydraulic | Hydraulic system pressure |

### Flow Sensors (29-31)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_29 | flow_rate | Volumetric flow rate |
| sensor_30 | flow_velocity | Flow velocity |
| sensor_31 | flow_mass | Mass flow rate |

### Displacement/Position Sensors (32-34)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_32 | displacement_shaft | Shaft displacement |
| sensor_33 | displacement_bearing_clearance | Bearing clearance/gap |
| sensor_34 | displacement_rotor_position | Rotor position |

### Speed/Rotation Sensors (35-36)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_35 | speed_rpm | Rotational speed (RPM) |
| sensor_36 | speed_angular_velocity | Angular velocity |

### Torque/Force Sensors (37-38)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_37 | torque | Torque measurement |
| sensor_38 | force_axial | Axial force/thrust |

### Oil Quality Sensors (39-41)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_39 | oil_viscosity | Oil viscosity |
| sensor_40 | oil_contamination | Contamination/particle count |
| sensor_41 | oil_moisture | Moisture/water content |

### Environmental Sensors (42-44)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_42 | environment_humidity | Ambient humidity (%) |
| sensor_43 | environment_temperature | Ambient temperature |
| sensor_44 | environment_pressure | Atmospheric pressure |

### Performance Sensors (45-47)
| Original | New Name | Description |
|----------|----------|-------------|
| sensor_45 | performance_efficiency | Efficiency ratio (0-1) |
| sensor_46 | performance_index | Performance index |
| sensor_47 | performance_health_score | Overall health score |

## Usage

### Loading the Named Dataset in Python

```python
import pandas as pd

# Load the dataset with descriptive names
df = pd.read_csv('data/synthetic_dataset/hcgan_synthetic_10k_named.csv')

# Access sensors by descriptive names
vibration_x = df['vibration_x_axis']
bearing_temp = df['temperature_bearing_de']
rpm = df['speed_rpm']

# Filter by specific conditions
high_vibration = df[df['vibration_rms'] > 5.0]
hot_bearings = df[df['temperature_bearing_de'] > 80]
```

### Quick Name Lookup

**Need vibration?** → `vibration_*` (x_axis, y_axis, z_axis, rms, peak_to_peak, velocity, acceleration)

**Need temperature?** → `temperature_*` (bearing_de, bearing_nde, winding, casing, oil, ambient, coolant)

**Need electrical?** → `current_phase_*`, `voltage`, `power_kw`, `power_factor`

**Need acoustic?** → `acoustic_*` (ultrasound, emission, noise_db, frequency_spectrum)

**Need pressure?** → `pressure_*` (inlet, outlet, differential, hydraulic)

**Need flow?** → `flow_*` (rate, velocity, mass)

**Need position?** → `displacement_*` (shaft, bearing_clearance, rotor_position)

**Need speed?** → `speed_*` (rpm, angular_velocity)

**Need force/torque?** → `torque`, `force_axial`

**Need oil quality?** → `oil_*` (viscosity, contamination, moisture)

**Need environment?** → `environment_*` (humidity, temperature, pressure)

**Need performance?** → `performance_*` (efficiency, index, health_score)

## Benefits of Named Columns

✅ **Self-documenting** - Code is immediately understandable
✅ **Easier debugging** - Clear what each column represents
✅ **Better collaboration** - Team members know what data means
✅ **Reduced errors** - Less chance of using wrong sensor
✅ **IDE support** - Better autocomplete and suggestions
✅ **Analysis clarity** - Plots and reports are self-explanatory

## Example Analysis with Named Columns

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('hcgan_synthetic_10k_named.csv')

# Analyze bearing temperature vs vibration for bearing faults
bearing_faults = df[df['failure_mode'].str.contains('bearing')]

plt.figure(figsize=(10, 6))
plt.scatter(
    bearing_faults['vibration_rms'], 
    bearing_faults['temperature_bearing_de'],
    c=bearing_faults['severity'],
    cmap='YlOrRd',
    alpha=0.6
)
plt.xlabel('Vibration RMS (mm/s)')
plt.ylabel('Drive End Bearing Temperature (°C)')
plt.title('Bearing Fault Analysis: Temperature vs Vibration')
plt.colorbar(label='Fault Severity')
plt.show()
```

---

**Generated:** November 1, 2025  
**Dataset:** HC-GAN Synthetic Predictive Maintenance Dataset  
**Total Sensors:** 47  
**Total Samples:** 100,000
