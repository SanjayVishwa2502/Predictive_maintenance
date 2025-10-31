"""
Data Schema Definition for Rotating Machinery Predictive Maintenance
Defines all sensor data fields, ranges, and failure mode mappings
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

@dataclass
class SensorRanges:
    """Define realistic ranges for each sensor type based on industrial standards"""
    
    # Vibration Features (Accelerometer)
    VIBRATION_RMS_NORMAL = (0.5, 3.0)  # mm/s (ISO 10816 acceptable range)
    VIBRATION_RMS_WARNING = (3.0, 7.1)  # mm/s
    VIBRATION_RMS_DANGER = (7.1, 20.0)  # mm/s
    
    VIBRATION_PEAK_NORMAL = (2.0, 10.0)  # mm/s
    VIBRATION_PEAK_WARNING = (10.0, 25.0)
    VIBRATION_PEAK_DANGER = (25.0, 60.0)
    
    CREST_FACTOR_NORMAL = (2.5, 4.0)  # Peak/RMS ratio
    CREST_FACTOR_WARNING = (4.0, 6.0)
    CREST_FACTOR_DANGER = (6.0, 12.0)  # High indicates impacting
    
    KURTOSIS_NORMAL = (2.5, 3.5)  # Normal distribution ~3
    KURTOSIS_WARNING = (3.5, 5.0)
    KURTOSIS_DANGER = (5.0, 15.0)  # High indicates impulsive behavior
    
    # Frequency Domain Features (FFT Analysis)
    # Frequencies as multiples of running speed (1X, 2X, 3X, etc.)
    RUNNING_SPEED = (1500, 3600)  # RPM range
    
    # Amplitude at specific frequencies (mm/s)
    FREQ_1X_NORMAL = (0.5, 2.0)  # 1X running speed
    FREQ_1X_ABNORMAL = (2.0, 15.0)
    
    FREQ_2X_NORMAL = (0.2, 0.8)  # 2X running speed
    FREQ_2X_ABNORMAL = (0.8, 8.0)
    
    FREQ_3X_NORMAL = (0.1, 0.5)
    FREQ_3X_ABNORMAL = (0.5, 5.0)
    
    # Bearing frequencies (Hz) - calculated based on geometry
    BPFO_NORMAL = (0.1, 0.5)  # Ball Pass Frequency Outer
    BPFO_ABNORMAL = (0.5, 10.0)
    
    BPFI_NORMAL = (0.1, 0.5)  # Ball Pass Frequency Inner
    BPFI_ABNORMAL = (0.5, 10.0)
    
    BSF_NORMAL = (0.05, 0.3)  # Ball Spin Frequency
    BSF_ABNORMAL = (0.3, 5.0)
    
    FTF_NORMAL = (0.02, 0.15)  # Fundamental Train Frequency (cage)
    FTF_ABNORMAL = (0.15, 3.0)
    
    # Thermal Features (Infrared)
    BEARING_TEMP_NORMAL = (35, 60)  # °C
    BEARING_TEMP_WARNING = (60, 80)
    BEARING_TEMP_DANGER = (80, 120)
    
    MOTOR_TEMP_NORMAL = (40, 70)  # °C
    MOTOR_TEMP_WARNING = (70, 90)
    MOTOR_TEMP_DANGER = (90, 130)
    
    AMBIENT_TEMP = (20, 35)  # °C
    
    # Temperature rise (difference from ambient)
    TEMP_RISE_NORMAL = (15, 35)
    TEMP_RISE_WARNING = (35, 55)
    TEMP_RISE_DANGER = (55, 95)
    
    # Acoustic Features (Microphone/Ultrasonic)
    ACOUSTIC_RMS_NORMAL = (40, 70)  # dB
    ACOUSTIC_RMS_WARNING = (70, 85)
    ACOUSTIC_RMS_DANGER = (85, 110)
    
    ULTRASONIC_NORMAL = (10, 30)  # dB (ultrasonic range for leak detection)
    ULTRASONIC_ABNORMAL = (30, 80)
    
    # Electrical Signature Analysis (ESA)
    CURRENT_NORMAL = (10, 50)  # Amperes (depends on motor size)
    CURRENT_OVERLOAD = (50, 80)
    
    VOLTAGE_NORMAL = (380, 420)  # Volts (for 400V system)
    VOLTAGE_DEVIATION = (350, 450)
    
    POWER_FACTOR_NORMAL = (0.80, 0.95)
    POWER_FACTOR_LOW = (0.60, 0.80)
    
    PHASE_IMBALANCE_NORMAL = (0, 2)  # % imbalance
    PHASE_IMBALANCE_WARNING = (2, 5)
    PHASE_IMBALANCE_DANGER = (5, 15)
    
    THD_NORMAL = (1, 5)  # Total Harmonic Distortion %
    THD_WARNING = (5, 10)
    THD_DANGER = (10, 30)
    
    # PLC Operational Data
    LOAD_NORMAL = (40, 80)  # % of rated load
    LOAD_LIGHT = (10, 40)
    LOAD_HEAVY = (80, 110)
    
    PRESSURE_NORMAL = (5, 8)  # bar (for pumps)
    PRESSURE_LOW = (2, 5)
    PRESSURE_HIGH = (8, 12)
    
    FLOW_RATE_NORMAL = (80, 100)  # % of design flow
    FLOW_RATE_LOW = (40, 80)
    FLOW_RATE_HIGH = (100, 120)
    
    RUNTIME_HOURS = (0, 50000)  # Operating hours
    START_STOP_CYCLES = (0, 10000)  # Number of cycles


class FailureModeDefinitions:
    """
    Define the characteristic signatures for each failure mode
    Maps each failure mode to expected sensor anomalies
    """
    
    FAILURE_MODES = {
        'normal': {
            'label': 0,
            'description': 'Normal healthy operation',
            'severity': 0,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_NORMAL,
                'crest_factor': SensorRanges.CREST_FACTOR_NORMAL,
                'kurtosis': SensorRanges.KURTOSIS_NORMAL,
                'freq_1x': SensorRanges.FREQ_1X_NORMAL,
                'freq_2x': SensorRanges.FREQ_2X_NORMAL,
                'freq_3x': SensorRanges.FREQ_3X_NORMAL,
                'bpfo': SensorRanges.BPFO_NORMAL,
                'bpfi': SensorRanges.BPFI_NORMAL,
                'bearing_temp': SensorRanges.BEARING_TEMP_NORMAL,
                'motor_temp': SensorRanges.MOTOR_TEMP_NORMAL,
                'acoustic_level': SensorRanges.ACOUSTIC_RMS_NORMAL,
                'current': SensorRanges.CURRENT_NORMAL,
                'load': SensorRanges.LOAD_NORMAL,
            }
        },
        
        'bearing_outer_race': {
            'label': 1,
            'description': 'Bearing outer race defect',
            'severity': 7,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'crest_factor': SensorRanges.CREST_FACTOR_DANGER,  # High impacting
                'kurtosis': SensorRanges.KURTOSIS_DANGER,  # Impulsive
                'freq_1x': SensorRanges.FREQ_1X_NORMAL,
                'freq_2x': SensorRanges.FREQ_2X_NORMAL,
                'bpfo': SensorRanges.BPFO_ABNORMAL,  # Primary indicator
                'bpfi': SensorRanges.BPFI_NORMAL,
                'bearing_temp': SensorRanges.BEARING_TEMP_WARNING,  # Localized heat
                'motor_temp': SensorRanges.MOTOR_TEMP_NORMAL,
                'acoustic_level': SensorRanges.ACOUSTIC_RMS_WARNING,
                'current': SensorRanges.CURRENT_NORMAL,
            }
        },
        
        'bearing_inner_race': {
            'label': 2,
            'description': 'Bearing inner race defect',
            'severity': 8,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'crest_factor': SensorRanges.CREST_FACTOR_DANGER,
                'kurtosis': SensorRanges.KURTOSIS_DANGER,
                'freq_1x': SensorRanges.FREQ_1X_NORMAL,
                'bpfo': SensorRanges.BPFO_NORMAL,
                'bpfi': SensorRanges.BPFI_ABNORMAL,  # Primary indicator
                'bearing_temp': SensorRanges.BEARING_TEMP_DANGER,  # Higher than outer
                'motor_temp': SensorRanges.MOTOR_TEMP_WARNING,
                'acoustic_level': SensorRanges.ACOUSTIC_RMS_WARNING,
            }
        },
        
        'bearing_ball': {
            'label': 3,
            'description': 'Ball/rolling element defect',
            'severity': 7,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'crest_factor': SensorRanges.CREST_FACTOR_WARNING,
                'kurtosis': SensorRanges.KURTOSIS_WARNING,
                'bsf': SensorRanges.BSF_ABNORMAL,  # Primary indicator
                'bpfo': (0.2, 1.0),  # Some outer race excitation
                'bpfi': (0.2, 1.0),  # Some inner race excitation
                'bearing_temp': SensorRanges.BEARING_TEMP_WARNING,
                'acoustic_level': SensorRanges.ACOUSTIC_RMS_NORMAL,
            }
        },
        
        'bearing_cage': {
            'label': 4,
            'description': 'Bearing cage defect',
            'severity': 6,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'crest_factor': SensorRanges.CREST_FACTOR_WARNING,
                'ftf': SensorRanges.FTF_ABNORMAL,  # Primary indicator
                'bearing_temp': SensorRanges.BEARING_TEMP_WARNING,
                'acoustic_level': SensorRanges.ACOUSTIC_RMS_WARNING,
            }
        },
        
        'unbalance': {
            'label': 5,
            'description': 'Mass unbalance',
            'severity': 5,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'crest_factor': SensorRanges.CREST_FACTOR_NORMAL,  # Sinusoidal
                'kurtosis': (2.0, 3.0),  # Low, smooth vibration
                'freq_1x': SensorRanges.FREQ_1X_ABNORMAL,  # Dominant 1X
                'freq_2x': SensorRanges.FREQ_2X_NORMAL,
                'freq_3x': SensorRanges.FREQ_3X_NORMAL,
                'bearing_temp': SensorRanges.BEARING_TEMP_NORMAL,
                'motor_temp': SensorRanges.MOTOR_TEMP_NORMAL,
                'acoustic_level': SensorRanges.ACOUSTIC_RMS_NORMAL,
            }
        },
        
        'misalignment_parallel': {
            'label': 6,
            'description': 'Parallel misalignment',
            'severity': 6,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'freq_1x': SensorRanges.FREQ_1X_ABNORMAL,
                'freq_2x': SensorRanges.FREQ_2X_ABNORMAL,  # High 2X
                'freq_3x': SensorRanges.FREQ_3X_ABNORMAL,
                'bearing_temp': SensorRanges.BEARING_TEMP_WARNING,
                'motor_temp': SensorRanges.MOTOR_TEMP_WARNING,
                'acoustic_level': SensorRanges.ACOUSTIC_RMS_NORMAL,
            }
        },
        
        'misalignment_angular': {
            'label': 7,
            'description': 'Angular misalignment',
            'severity': 6,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'freq_1x': SensorRanges.FREQ_1X_ABNORMAL,
                'freq_2x': SensorRanges.FREQ_2X_ABNORMAL,  # Very high 2X
                'freq_3x': SensorRanges.FREQ_3X_ABNORMAL,  # High 3X
                'bearing_temp': SensorRanges.BEARING_TEMP_WARNING,
                'motor_temp': SensorRanges.MOTOR_TEMP_WARNING,
            }
        },
        
        'mechanical_looseness': {
            'label': 8,
            'description': 'Mechanical looseness',
            'severity': 5,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'crest_factor': SensorRanges.CREST_FACTOR_WARNING,
                'freq_1x': SensorRanges.FREQ_1X_NORMAL,
                'freq_2x': SensorRanges.FREQ_2X_ABNORMAL,  # Very high 2X
                'freq_3x': SensorRanges.FREQ_3X_ABNORMAL,
                # Multiple harmonics present
                'bearing_temp': SensorRanges.BEARING_TEMP_NORMAL,
            }
        },
        
        'broken_rotor_bar': {
            'label': 9,
            'description': 'Broken rotor bar (motors)',
            'severity': 8,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'freq_1x': SensorRanges.FREQ_1X_NORMAL,
                'current': SensorRanges.CURRENT_NORMAL,
                'phase_imbalance': SensorRanges.PHASE_IMBALANCE_WARNING,
                'thd': SensorRanges.THD_WARNING,  # Increased harmonics
                'motor_temp': SensorRanges.MOTOR_TEMP_WARNING,
                # Sidebands in current spectrum
            }
        },
        
        'lubrication_insufficient': {
            'label': 10,
            'description': 'Insufficient lubrication',
            'severity': 7,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                'crest_factor': SensorRanges.CREST_FACTOR_WARNING,
                'bearing_temp': SensorRanges.BEARING_TEMP_DANGER,  # High friction
                'acoustic_level': SensorRanges.ACOUSTIC_RMS_WARNING,
                'ultrasonic': SensorRanges.ULTRASONIC_ABNORMAL,  # Friction noise
            }
        },
        
        'cavitation': {
            'label': 11,
            'description': 'Cavitation (pumps)',
            'severity': 7,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_WARNING,
                # Broadband high-frequency vibration
                'acoustic_level': SensorRanges.ACOUSTIC_RMS_DANGER,
                'ultrasonic': SensorRanges.ULTRASONIC_ABNORMAL,
                'pressure': SensorRanges.PRESSURE_LOW,
                'flow_rate': SensorRanges.FLOW_RATE_LOW,
                'motor_temp': SensorRanges.MOTOR_TEMP_WARNING,
            }
        },
        
        'resonance': {
            'label': 12,
            'description': 'Resonance condition',
            'severity': 6,
            'sensors': {
                'vibration_rms': SensorRanges.VIBRATION_RMS_DANGER,  # Amplified
                'vibration_peak': SensorRanges.VIBRATION_PEAK_DANGER,
                'crest_factor': SensorRanges.CREST_FACTOR_NORMAL,
                'freq_1x': SensorRanges.FREQ_1X_ABNORMAL,  # At natural frequency
                'bearing_temp': SensorRanges.BEARING_TEMP_WARNING,
            }
        },
    }
    
    @classmethod
    def get_failure_labels(cls) -> Dict[int, str]:
        """Return mapping of label integers to failure mode names"""
        return {v['label']: k for k, v in cls.FAILURE_MODES.items()}
    
    @classmethod
    def get_failure_count(cls) -> int:
        """Return total number of failure modes including normal"""
        return len(cls.FAILURE_MODES)


class DataFieldDefinitions:
    """Complete list of all data fields in the dataset"""
    
    # Metadata fields
    METADATA_FIELDS = [
        'timestamp',
        'equipment_id',
        'equipment_type',
        'running_speed_rpm',
        'runtime_hours',
        'start_stop_cycles',
        'failure_mode',
        'failure_label',
        'severity',
    ]
    
    # Vibration time-domain features
    VIBRATION_TIME_FIELDS = [
        'vibration_rms',  # Root Mean Square velocity
        'vibration_peak',  # Peak velocity
        'vibration_peak_to_peak',
        'crest_factor',  # Peak/RMS ratio
        'kurtosis',  # Measure of impulsiveness
        'skewness',  # Measure of asymmetry
    ]
    
    # Vibration frequency-domain features
    VIBRATION_FREQ_FIELDS = [
        'freq_1x_amplitude',  # 1X running speed
        'freq_2x_amplitude',  # 2X running speed
        'freq_3x_amplitude',  # 3X running speed
        'freq_4x_amplitude',
        'bpfo_amplitude',  # Ball Pass Frequency Outer
        'bpfi_amplitude',  # Ball Pass Frequency Inner
        'bsf_amplitude',   # Ball Spin Frequency
        'ftf_amplitude',   # Fundamental Train Frequency
        'high_freq_energy',  # High frequency band energy
    ]
    
    # Thermal features
    THERMAL_FIELDS = [
        'bearing_temp',
        'motor_temp',
        'ambient_temp',
        'temp_rise_bearing',  # Bearing temp - ambient
        'temp_rise_motor',    # Motor temp - ambient
        'max_hotspot_temp',
    ]
    
    # Acoustic features
    ACOUSTIC_FIELDS = [
        'acoustic_rms',
        'acoustic_peak',
        'ultrasonic_level',
        'acoustic_frequency_peak',  # Dominant frequency in spectrum
    ]
    
    # Electrical features (ESA)
    ELECTRICAL_FIELDS = [
        'current_rms',
        'voltage_rms',
        'power_factor',
        'phase_imbalance',  # % imbalance between phases
        'thd_current',  # Total Harmonic Distortion
        'active_power',
        'reactive_power',
    ]
    
    # Operational/PLC features
    OPERATIONAL_FIELDS = [
        'load_percentage',
        'pressure',  # For pumps/compressors
        'flow_rate',  # For pumps
        'efficiency',  # Calculated efficiency
    ]
    
    @classmethod
    def get_all_fields(cls) -> List[str]:
        """Return all field names in order"""
        return (cls.METADATA_FIELDS + 
                cls.VIBRATION_TIME_FIELDS + 
                cls.VIBRATION_FREQ_FIELDS + 
                cls.THERMAL_FIELDS + 
                cls.ACOUSTIC_FIELDS + 
                cls.ELECTRICAL_FIELDS + 
                cls.OPERATIONAL_FIELDS)
    
    @classmethod
    def get_sensor_fields(cls) -> List[str]:
        """Return only sensor fields (exclude metadata)"""
        return (cls.VIBRATION_TIME_FIELDS + 
                cls.VIBRATION_FREQ_FIELDS + 
                cls.THERMAL_FIELDS + 
                cls.ACOUSTIC_FIELDS + 
                cls.ELECTRICAL_FIELDS + 
                cls.OPERATIONAL_FIELDS)
