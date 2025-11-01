# Dataset Generation Guide

## Overview
The HC-GAN dataset generator automatically creates synthetic predictive maintenance data with **descriptive sensor names** from the start.

## Quick Start

### Generate Dataset
```bash
python generate_dataset.py
```

This creates:
- `data/synthetic_dataset/hcgan_synthetic_named.csv` - Main dataset with descriptive sensor names
- `data/synthetic_dataset/hcgan_synthetic_named_metadata.json` - Generation metadata

### Default Configuration
- **Samples**: 100,000
- **Normal/Fault Ratio**: 70% normal / 30% fault
- **Machines**: All 21 machines from profiles
- **Failure Modes**: 14 types (including 'normal')
- **Sensor Names**: 47 descriptive names (e.g., `vibration_x_axis`, `temperature_bearing_de`)

## Output Format

### Column Structure (61 total)

#### Metadata Columns (14)
1. `machine_id` - Unique machine identifier
2. `category` - Machine category (motor, pump, compressor, etc.)
3. `failure_mode` - Type of failure or 'normal'
4. `severity` - Failure severity (0.0 for normal, 1.0-10.0 for faults)
5. `load_percent` - Operating load (25-100%)
6. `ambient_temp` - Ambient temperature (°C)
7. `humidity` - Relative humidity (%)
8. `operating_hours` - Total operating hours
9. `age_years` - Machine age in years
10. `maintenance_hours` - Hours since last maintenance
11. `startup_time` - Minutes since startup
12. `vibration_history` - Historical vibration trend
13. `temp_history` - Historical temperature trend
14. `load_changes` - Load changes per hour

#### Sensor Columns (47) - Descriptive Names

**Vibration Sensors (7)**
- `vibration_x_axis` - X-axis vibration
- `vibration_y_axis` - Y-axis vibration
- `vibration_z_axis` - Z-axis vibration
- `vibration_rms` - RMS vibration
- `vibration_peak_to_peak` - Peak-to-peak amplitude
- `vibration_velocity` - Velocity measurement
- `vibration_acceleration` - Acceleration measurement

**Temperature Sensors (7)**
- `temperature_bearing_de` - Drive end bearing temp
- `temperature_bearing_nde` - Non-drive end bearing temp
- `temperature_winding` - Motor winding temp
- `temperature_casing` - Casing/housing temp
- `temperature_oil` - Lubricating oil temp
- `temperature_ambient` - Ambient/surrounding temp
- `temperature_coolant` - Coolant temperature

**Electrical Sensors (6)**
- `current_phase_a` - Phase A current
- `current_phase_b` - Phase B current
- `current_phase_c` - Phase C current
- `voltage` - Supply voltage
- `power_kw` - Power consumption
- `power_factor` - Power factor

**Acoustic Sensors (4)**
- `acoustic_ultrasound` - Ultrasonic emissions
- `acoustic_emission` - Acoustic emission events
- `acoustic_noise_db` - Sound pressure level
- `acoustic_frequency_spectrum` - Frequency domain

**Pressure Sensors (4)**
- `pressure_inlet` - Inlet pressure
- `pressure_outlet` - Outlet pressure
- `pressure_differential` - Differential pressure
- `pressure_hydraulic` - Hydraulic system pressure

**Flow Sensors (3)**
- `flow_rate` - Volumetric flow rate
- `flow_velocity` - Flow velocity
- `flow_mass` - Mass flow rate

**Position Sensors (3)**
- `displacement_shaft` - Shaft displacement
- `displacement_bearing_clearance` - Bearing clearance
- `displacement_rotor_position` - Rotor position

**Speed Sensors (2)**
- `speed_rpm` - Rotational speed
- `speed_angular_velocity` - Angular velocity

**Torque Sensors (2)**
- `torque` - Applied torque
- `force_axial` - Axial force

**Oil Quality Sensors (3)**
- `oil_viscosity` - Oil viscosity
- `oil_contamination` - Contamination level
- `oil_moisture` - Moisture content

**Environment Sensors (3)**
- `environment_humidity` - Ambient humidity
- `environment_temperature` - Ambient temperature
- `environment_pressure` - Atmospheric pressure

**Performance Sensors (3)**
- `performance_efficiency` - Operating efficiency
- `performance_index` - Overall performance index
- `performance_health_score` - Health score (0-1)

## Usage Examples

### Python
```python
import pandas as pd

# Load dataset with descriptive names
df = pd.read_csv('data/synthetic_dataset/hcgan_synthetic_named.csv')

# Access sensors by meaningful names
vibration = df['vibration_rms']
bearing_temp = df['temperature_bearing_de']
current = df['current_phase_a']

# Filter by conditions
normal_samples = df[df['failure_mode'] == 'normal']
bearing_faults = df[df['failure_mode'].str.contains('bearing')]
high_vibration = df[df['vibration_rms'] > 0.8]

# Group by machine
for machine_id, group in df.groupby('machine_id'):
    print(f"{machine_id}: {len(group)} samples")
```

### Analysis
```python
# Statistical summary
print(df.describe())

# Failure mode distribution
print(df['failure_mode'].value_counts())

# Correlation analysis
sensor_cols = [c for c in df.columns if '_' in c and c not in 
               ['machine_id', 'failure_mode', 'load_percent', 'ambient_temp', 
                'humidity', 'operating_hours', 'age_years', 'maintenance_hours']]
print(df[sensor_cols].corr())
```

## Customization

### Modify Generation Parameters

Edit `generate_dataset.py` main function:

```python
# Generate more samples
df = generator.generate_samples(
    num_samples=500000,  # Change this
    normal_ratio=0.8,    # Change this (0.8 = 80% normal)
    output_path=output_path,
    checkpoint_path=checkpoint_path
)
```

### Change Output Filename

```python
output_path = base_dir / 'data/synthetic_dataset/my_custom_dataset.csv'
```

## Validation

After generation, validate the dataset:

```bash
python run_validation_suite.py
```

This checks:
- Statistical distributions
- Profile characteristics
- Physics constraints
- Conditioning effectiveness
- Downstream task suitability

## Benefits of Descriptive Names

✅ **Self-Documenting**: Column names explain what they contain
✅ **Easier Analysis**: No need to reference mapping files
✅ **Better Code**: `df['vibration_rms']` vs `df['sensor_04']`
✅ **Reduced Errors**: Less chance of using wrong sensor index
✅ **Improved Collaboration**: Team members understand data immediately

## Notes

- All sensor values are normalized (typically 0-1 range for most sensors)
- Context features use physical units (temperature in °C, load in %, etc.)
- Generator uses trained HC-GAN checkpoint (500 epochs)
- Conditioning ensures realistic relationships between sensors and failures
- Profile-based generation ensures machine-specific characteristics

## Troubleshooting

### Checkpoint Not Found
If `checkpoint_epoch_500.pth` doesn't exist, the script falls back to `latest_model.pth`.

### CUDA Out of Memory
Generate in smaller batches if GPU memory is limited:
```python
# Generate in batches
batches = []
for i in range(10):
    batch = generator.generate_samples(num_samples=10000, normal_ratio=0.7)
    batches.append(batch)
df = pd.concat(batches, ignore_index=True)
```

### Sensor Value Range Issues
Check validation report for any physics violations or unrealistic values.

## Related Documentation

- `SENSOR_EXPLANATION.md` - Detailed sensor descriptions
- `SENSOR_NAME_MAPPING.md` - Complete name mapping reference
- `PHASE_3.4_COMPLETE.md` - Training completion report
- `QUICK_START_PHASE_3.5.md` - Training and generation guide
