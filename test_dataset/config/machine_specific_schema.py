"""
Machine-Specific Data Schema for Predictive Maintenance
Enhanced schema supporting 21 real machine profiles with machine-specific baselines

Key Enhancements:
- Machine identification and metadata
- Operating context (load, environment, maintenance state)
- Profile-aware validation against machine-specific baselines
- Backward compatible with Phase 1 generic schema
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import numpy as np
from datetime import datetime


@dataclass
class MachineMetadata:
    """Machine identification and profile linkage"""
    
    # Machine Identity
    machine_model: str = "unknown"  # e.g., "motor_siemens_1la7_001"
    machine_serial: Optional[str] = None  # Serial number if available
    machine_category: str = "motor"  # motor, pump, fan, compressor, etc.
    manufacturer: str = "Unknown"
    model_number: str = "Unknown"
    
    # Machine Context
    machine_age_years: float = 0.0
    installation_date: Optional[datetime] = None
    plant_location: Optional[str] = None
    duty_cycle: str = "continuous"  # continuous, intermittent, cyclical
    
    # Profile Reference
    profile_path: str = ""  # Path to machine profile JSON
    profile_version: str = "1.0"


@dataclass
class OperatingContext:
    """Real-time operating conditions at measurement time"""
    
    # Load Condition
    load_condition: float = 75.0  # % of rated load (0-110%)
    load_type: str = "steady"  # steady, varying, transient
    
    # Environmental Conditions
    ambient_temp: float = 25.0  # °C
    ambient_humidity: float = 50.0  # % relative humidity
    ambient_pressure: float = 101.3  # kPa
    
    # Operating State
    time_since_startup_min: float = 120.0  # Minutes since last start
    thermal_state: str = "warm"  # cold, warm, hot
    operating_mode: str = "normal"  # normal, startup, shutdown, standby
    
    # Maintenance Context
    days_since_last_maintenance: int = 45
    days_until_next_maintenance: int = 45
    maintenance_type_last: str = "preventive"  # preventive, corrective, none
    
    # Operational History
    runtime_hours: float = 15000.0  # Total operating hours
    start_stop_cycles: int = 2500  # Total start/stop cycles since installation


@dataclass
class SensorRanges:
    """
    Generic sensor ranges - retained from Phase 1 schema for backward compatibility
    Profile-specific validation will override these with machine-specific baselines
    """
    
    # Vibration Features (ISO 10816/20816)
    VIBRATION_RMS_NORMAL = (0.5, 3.0)  # mm/s
    VIBRATION_RMS_WARNING = (3.0, 7.1)
    VIBRATION_RMS_DANGER = (7.1, 20.0)
    
    VIBRATION_PEAK_NORMAL = (2.0, 10.0)  # mm/s
    VIBRATION_PEAK_WARNING = (10.0, 25.0)
    VIBRATION_PEAK_DANGER = (25.0, 60.0)
    
    CREST_FACTOR_NORMAL = (2.5, 4.0)
    CREST_FACTOR_WARNING = (4.0, 6.0)
    CREST_FACTOR_DANGER = (6.0, 12.0)
    
    KURTOSIS_NORMAL = (2.5, 3.5)
    KURTOSIS_WARNING = (3.5, 5.0)
    KURTOSIS_DANGER = (5.0, 15.0)
    
    # Frequency Domain (FFT)
    RUNNING_SPEED = (1500, 3600)  # RPM
    
    FREQ_1X_NORMAL = (0.5, 2.0)  # mm/s at 1X
    FREQ_1X_ABNORMAL = (2.0, 15.0)
    
    FREQ_2X_NORMAL = (0.2, 0.8)
    FREQ_2X_ABNORMAL = (0.8, 8.0)
    
    FREQ_3X_NORMAL = (0.1, 0.5)
    FREQ_3X_ABNORMAL = (0.5, 5.0)
    
    # Bearing Frequencies (Hz)
    BPFO_NORMAL = (0.1, 0.5)
    BPFO_ABNORMAL = (0.5, 10.0)
    
    BPFI_NORMAL = (0.1, 0.5)
    BPFI_ABNORMAL = (0.5, 10.0)
    
    BSF_NORMAL = (0.05, 0.3)
    BSF_ABNORMAL = (0.3, 5.0)
    
    FTF_NORMAL = (0.02, 0.15)
    FTF_ABNORMAL = (0.15, 3.0)
    
    # Thermal Features
    BEARING_TEMP_NORMAL = (35, 60)  # °C - WILL BE OVERRIDDEN BY PROFILE
    BEARING_TEMP_WARNING = (60, 80)
    BEARING_TEMP_DANGER = (80, 120)
    
    MOTOR_TEMP_NORMAL = (40, 70)  # °C - WILL BE OVERRIDDEN BY PROFILE
    MOTOR_TEMP_WARNING = (70, 90)
    MOTOR_TEMP_DANGER = (90, 130)
    
    AMBIENT_TEMP = (20, 35)
    
    TEMP_RISE_NORMAL = (15, 35)
    TEMP_RISE_WARNING = (35, 55)
    TEMP_RISE_DANGER = (55, 95)
    
    # Acoustic Features
    ACOUSTIC_RMS_NORMAL = (40, 70)  # dB
    ACOUSTIC_RMS_WARNING = (70, 85)
    ACOUSTIC_RMS_DANGER = (85, 110)
    
    ULTRASONIC_NORMAL = (10, 30)
    ULTRASONIC_ABNORMAL = (30, 80)
    
    # Electrical Signature Analysis (ESA)
    CURRENT_NORMAL = (10, 50)  # A - WILL BE OVERRIDDEN BY PROFILE
    CURRENT_OVERLOAD = (50, 80)
    
    VOLTAGE_NORMAL = (380, 420)  # V
    VOLTAGE_DEVIATION = (350, 450)
    
    POWER_FACTOR_NORMAL = (0.80, 0.95)
    POWER_FACTOR_LOW = (0.60, 0.80)
    
    PHASE_IMBALANCE_NORMAL = (0, 2)  # %
    PHASE_IMBALANCE_WARNING = (2, 5)
    PHASE_IMBALANCE_DANGER = (5, 15)
    
    THD_NORMAL = (1, 5)  # %
    THD_WARNING = (5, 10)
    THD_DANGER = (10, 30)
    
    # PLC/Process Data
    LOAD_NORMAL = (40, 80)  # %
    LOAD_LIGHT = (10, 40)
    LOAD_HEAVY = (80, 110)
    
    PRESSURE_NORMAL = (5, 8)  # bar
    PRESSURE_LOW = (2, 5)
    PRESSURE_HIGH = (8, 12)
    
    FLOW_RATE_NORMAL = (80, 100)  # %
    FLOW_RATE_LOW = (40, 80)
    FLOW_RATE_HIGH = (100, 120)
    
    RUNTIME_HOURS = (0, 50000)
    START_STOP_CYCLES = (0, 10000)


@dataclass
class MachineSpecificDataPoint:
    """
    Complete data point with machine-specific context
    Combines sensor readings with machine metadata and operating context
    """
    
    # ===== MACHINE IDENTIFICATION =====
    machine_metadata: MachineMetadata = field(default_factory=MachineMetadata)
    
    # ===== OPERATING CONTEXT =====
    operating_context: OperatingContext = field(default_factory=OperatingContext)
    
    # ===== TIMESTAMP =====
    timestamp: datetime = field(default_factory=datetime.now)
    
    # ===== VIBRATION FEATURES (47 fields retained from Phase 1) =====
    
    # Time Domain Vibration
    vibration_rms: float = 1.2  # mm/s RMS
    vibration_peak: float = 5.0  # mm/s peak
    vibration_peak_to_peak: float = 10.0  # mm/s
    crest_factor: float = 3.2  # peak/RMS
    kurtosis: float = 3.0  # shape factor
    skewness: float = 0.0  # symmetry
    
    # Frequency Domain - Running Speed Harmonics
    running_speed_rpm: float = 1500.0  # RPM
    freq_1x_amplitude: float = 1.0  # mm/s at 1X
    freq_2x_amplitude: float = 0.5  # mm/s at 2X
    freq_3x_amplitude: float = 0.3  # mm/s at 3X
    freq_4x_amplitude: float = 0.2
    
    # Bearing Defect Frequencies
    bpfo_amplitude: float = 0.3  # Ball Pass Frequency Outer
    bpfi_amplitude: float = 0.3  # Ball Pass Frequency Inner
    bsf_amplitude: float = 0.15  # Ball Spin Frequency
    ftf_amplitude: float = 0.08  # Fundamental Train Frequency
    
    # High Frequency (Bearing Condition)
    hf_acceleration_g: float = 5.0  # g RMS (10kHz-20kHz)
    hf_envelope_g: float = 2.0  # g RMS envelope
    
    # ===== THERMAL FEATURES =====
    bearing_de_temp: float = 55.0  # °C Drive End
    bearing_nde_temp: float = 50.0  # °C Non-Drive End
    winding_temp: float = 72.0  # °C Motor winding
    casing_temp: float = 45.0  # °C Equipment casing
    oil_temp: float = 60.0  # °C Lubrication oil (if applicable)
    ambient_temp_measured: float = 25.0  # °C Ambient at equipment
    
    # Temperature Rise (above ambient)
    bearing_de_temp_rise: float = 30.0  # °C
    bearing_nde_temp_rise: float = 25.0  # °C
    winding_temp_rise: float = 47.0  # °C
    
    # ===== ACOUSTIC FEATURES =====
    acoustic_level_db: float = 65.0  # dB(A)
    ultrasonic_level_db: float = 20.0  # dB (ultrasonic range)
    
    # ===== ELECTRICAL FEATURES =====
    current_a: float = 11.6  # Amperes
    voltage_v: float = 400.0  # Volts
    power_kw: float = 7.5  # Kilowatts
    power_factor: float = 0.85  # Ratio
    phase_imbalance: float = 1.5  # %
    thd_current: float = 3.5  # % Total Harmonic Distortion
    
    # ===== PROCESS/PLC DATA =====
    load_percent: float = 75.0  # % of rated load
    pressure_bar: float = 6.0  # bar (for pumps/compressors)
    flow_rate_percent: float = 90.0  # % of design flow
    efficiency_percent: float = 88.0  # % efficiency
    
    # ===== FAILURE MODE LABEL =====
    failure_mode: str = "normal"  # normal, bearing_outer_race, unbalance, etc.
    failure_severity: int = 0  # 0-10 scale
    rul_hours: float = 999999.0  # Remaining Useful Life in hours


class FailureModeDefinitions:
    """
    Failure mode definitions retained from Phase 1
    Will be enhanced with machine-specific signatures in Phase 2.2
    """
    
    FAILURE_MODES = {
        'normal': {'label': 0, 'severity': 0, 'description': 'Normal healthy operation'},
        'bearing_outer_race': {'label': 1, 'severity': 7, 'description': 'Bearing outer race defect'},
        'bearing_inner_race': {'label': 2, 'severity': 8, 'description': 'Bearing inner race defect'},
        'bearing_ball': {'label': 3, 'severity': 7, 'description': 'Ball/rolling element defect'},
        'bearing_cage': {'label': 4, 'severity': 6, 'description': 'Bearing cage defect'},
        'unbalance': {'label': 5, 'severity': 5, 'description': 'Mass unbalance'},
        'misalignment_parallel': {'label': 6, 'severity': 6, 'description': 'Parallel misalignment'},
        'misalignment_angular': {'label': 7, 'severity': 6, 'description': 'Angular misalignment'},
        'looseness_mechanical': {'label': 8, 'severity': 5, 'description': 'Mechanical looseness'},
        'resonance': {'label': 9, 'severity': 7, 'description': 'Resonance condition'},
        'lubrication_failure': {'label': 10, 'severity': 8, 'description': 'Lubrication inadequate'},
        'cavitation': {'label': 11, 'severity': 7, 'description': 'Cavitation (pumps)'},
        'impeller_damage': {'label': 12, 'severity': 8, 'description': 'Impeller damage'},
        'winding_degradation': {'label': 13, 'severity': 9, 'description': 'Motor winding fault'},
    }
    
    @staticmethod
    def get_failure_label(failure_mode: str) -> int:
        """Get numeric label for failure mode"""
        return FailureModeDefinitions.FAILURE_MODES.get(failure_mode, {}).get('label', -1)
    
    @staticmethod
    def get_failure_severity(failure_mode: str) -> int:
        """Get severity rating for failure mode"""
        return FailureModeDefinitions.FAILURE_MODES.get(failure_mode, {}).get('severity', 0)


class MachineCategories:
    """Define machine categories for profile organization"""
    
    CATEGORIES = {
        'motor': ['motor_siemens_1la7_001', 'motor_abb_m3bp_002', 'motor_weg_w22_003'],
        'pump': ['pump_grundfos_cr3_004', 'pump_flowserve_ansi_005', 'pump_ksb_etanorm_006'],
        'fan': ['fan_ebm_papst_a3g710_007', 'fan_howden_buffalo_008'],
        'compressor': ['compressor_atlas_copco_ga30_001', 'compressor_ingersoll_rand_2545_009'],
        'cnc': ['cnc_haas_vf2_001', 'cnc_dmg_mori_nlx_010'],
        'hydraulic': ['hydraulic_beckwood_press_011', 'hydraulic_parker_hpu_012'],
        'conveyor': ['conveyor_dorner_2200_013', 'conveyor_hytrol_e24ez_014'],
        'robot': ['robot_fanuc_m20ia_015', 'robot_abb_irb6700_016'],
        'transformer': ['transformer_square_d_017'],
        'cooling_tower': ['cooling_tower_bac_vti_018'],
        'turbofan': ['turbofan_cfm56_7b_001'],
    }
    
    @staticmethod
    def get_category(machine_model: str) -> str:
        """Get category for a machine model"""
        for category, models in MachineCategories.CATEGORIES.items():
            if machine_model in models:
                return category
        return 'unknown'
    
    @staticmethod
    def get_all_machines() -> List[str]:
        """Get list of all 21 machine models"""
        all_machines = []
        for models in MachineCategories.CATEGORIES.values():
            all_machines.extend(models)
        return sorted(all_machines)


# ===== SCHEMA VERSION INFO =====
SCHEMA_VERSION = "2.0-machine-specific"
SCHEMA_COMPATIBILITY = "backward-compatible with Phase 1 schema"
TOTAL_FEATURES = 47 + 10  # 47 sensor features + 10 new contextual features
SUPPORTED_MACHINES = 21


if __name__ == "__main__":
    # Test schema creation
    print(f"Machine-Specific Schema v{SCHEMA_VERSION}")
    print(f"Total Features: {TOTAL_FEATURES}")
    print(f"Supported Machines: {SUPPORTED_MACHINES}")
    print(f"\nMachine Categories:")
    for category, models in MachineCategories.CATEGORIES.items():
        print(f"  {category}: {len(models)} machines")
    
    # Create sample data point
    sample = MachineSpecificDataPoint()
    sample.machine_metadata.machine_model = "motor_siemens_1la7_001"
    sample.machine_metadata.machine_category = "motor"
    sample.operating_context.load_condition = 75.0
    sample.vibration_rms = 1.2
    sample.bearing_de_temp = 55.0
    
    print(f"\nSample data point created for: {sample.machine_metadata.machine_model}")
    print(f"  Load: {sample.operating_context.load_condition}%")
    print(f"  Vibration RMS: {sample.vibration_rms} mm/s")
    print(f"  Bearing DE Temp: {sample.bearing_de_temp}°C")
