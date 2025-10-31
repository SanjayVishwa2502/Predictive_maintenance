"""
Machine Registry for Profile Management

Central registry mapping machine model IDs to profile files and metadata.
Provides quick lookup and categorization of all 21 supported machines.
"""

from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class MachineRegistryEntry:
    """Registry entry for a machine"""
    model_id: str
    category: str
    manufacturer: str
    model_number: str
    profile_filename: str
    description: str
    power_rating_kw: Optional[float] = None
    primary_measurement: str = "vibration"  # Primary monitoring parameter


class MachineRegistry:
    """Central registry of all supported machines"""
    
    # Complete registry of all 21 machines
    MACHINES = {
        # ===== TURBOFAN =====
        'turbofan_cfm56_7b_001': MachineRegistryEntry(
            model_id='turbofan_cfm56_7b_001',
            category='turbofan',
            manufacturer='CFM International',
            model_number='CFM56-7B',
            profile_filename='turbofan_cfm56_7b_001.json',
            description='High-bypass turbofan engine for Boeing 737',
            power_rating_kw=None,  # Rated in thrust
            primary_measurement='thermal'
        ),
        
        # ===== MOTORS =====
        'motor_siemens_1la7_001': MachineRegistryEntry(
            model_id='motor_siemens_1la7_001',
            category='motor',
            manufacturer='Siemens',
            model_number='1LA7 113-4AA60',
            profile_filename='motor_siemens_1la7_001.json',
            description='5.5 kW / 7.5 HP induction motor, 1500 RPM',
            power_rating_kw=5.5,
            primary_measurement='vibration'
        ),
        
        'motor_abb_m3bp_002': MachineRegistryEntry(
            model_id='motor_abb_m3bp_002',
            category='motor',
            manufacturer='ABB',
            model_number='M3BP 200 SMB 4',
            profile_filename='motor_abb_m3bp_002.json',
            description='45 kW / 60 HP induction motor, 1500 RPM',
            power_rating_kw=45.0,
            primary_measurement='vibration'
        ),
        
        'motor_weg_w22_003': MachineRegistryEntry(
            model_id='motor_weg_w22_003',
            category='motor',
            manufacturer='WEG',
            model_number='W22 00418ET3E284T',
            profile_filename='motor_weg_w22_003.json',
            description='200 kW / 268 HP induction motor, 1800 RPM',
            power_rating_kw=200.0,
            primary_measurement='vibration'
        ),
        
        # ===== PUMPS =====
        'pump_grundfos_cr3_004': MachineRegistryEntry(
            model_id='pump_grundfos_cr3_004',
            category='pump',
            manufacturer='Grundfos',
            model_number='CR 3-8',
            profile_filename='pump_grundfos_cr3_004.json',
            description='Vertical multistage centrifugal pump, 19 stages',
            power_rating_kw=2.2,
            primary_measurement='vibration'
        ),
        
        'pump_flowserve_ansi_005': MachineRegistryEntry(
            model_id='pump_flowserve_ansi_005',
            category='pump',
            manufacturer='Flowserve',
            model_number='ANSI B73.1 3x2-10',
            profile_filename='pump_flowserve_ansi_005.json',
            description='End-suction centrifugal pump, ANSI standard',
            power_rating_kw=18.5,
            primary_measurement='vibration'
        ),
        
        'pump_ksb_etanorm_006': MachineRegistryEntry(
            model_id='pump_ksb_etanorm_006',
            category='pump',
            manufacturer='KSB',
            model_number='Etanorm 200-400',
            profile_filename='pump_ksb_etanorm_006.json',
            description='Split-case centrifugal pump, 1000 m³/h',
            power_rating_kw=110.0,
            primary_measurement='vibration'
        ),
        
        # ===== FANS =====
        'fan_ebm_papst_a3g710_007': MachineRegistryEntry(
            model_id='fan_ebm_papst_a3g710_007',
            category='fan',
            manufacturer='ebm-papst',
            model_number='A3G710-AV38-52',
            profile_filename='fan_ebm_papst_a3g710_007.json',
            description='Axial fan, 25,000 m³/h, EC motor',
            power_rating_kw=2.2,
            primary_measurement='vibration'
        ),
        
        'fan_howden_buffalo_008': MachineRegistryEntry(
            model_id='fan_howden_buffalo_008',
            category='fan',
            manufacturer='Howden',
            model_number='Buffalo Pressure Blower',
            profile_filename='fan_howden_buffalo_008.json',
            description='Centrifugal fan, 150,000 m³/h, belt drive',
            power_rating_kw=55.0,
            primary_measurement='vibration'
        ),
        
        # ===== COMPRESSORS =====
        'compressor_atlas_copco_ga30_001': MachineRegistryEntry(
            model_id='compressor_atlas_copco_ga30_001',
            category='compressor',
            manufacturer='Atlas Copco',
            model_number='GA 30',
            profile_filename='compressor_atlas_copco_ga30_001.json',
            description='Rotary screw compressor, 30 kW',
            power_rating_kw=30.0,
            primary_measurement='vibration'
        ),
        
        'compressor_ingersoll_rand_2545_009': MachineRegistryEntry(
            model_id='compressor_ingersoll_rand_2545_009',
            category='compressor',
            manufacturer='Ingersoll Rand',
            model_number='2545',
            profile_filename='compressor_ingersoll_rand_2545_009.json',
            description='Reciprocating compressor, 2-stage, 80 gallon',
            power_rating_kw=3.7,
            primary_measurement='vibration'
        ),
        
        # ===== CNC MACHINES =====
        'cnc_haas_vf2_001': MachineRegistryEntry(
            model_id='cnc_haas_vf2_001',
            category='cnc',
            manufacturer='Haas',
            model_number='VF-2',
            profile_filename='cnc_haas_vf2_001.json',
            description='Vertical machining center with AI4I failure modes',
            power_rating_kw=11.2,
            primary_measurement='power'
        ),
        
        'cnc_dmg_mori_nlx_010': MachineRegistryEntry(
            model_id='cnc_dmg_mori_nlx_010',
            category='cnc',
            manufacturer='DMG Mori',
            model_number='NLX 2500',
            profile_filename='cnc_dmg_mori_nlx_010.json',
            description='CNC lathe with AI4I failure modes adapted',
            power_rating_kw=15.0,
            primary_measurement='power'
        ),
        
        # ===== HYDRAULIC SYSTEMS =====
        'hydraulic_beckwood_press_011': MachineRegistryEntry(
            model_id='hydraulic_beckwood_press_011',
            category='hydraulic',
            manufacturer='Beckwood',
            model_number='BP-250',
            profile_filename='hydraulic_beckwood_press_011.json',
            description='Hydraulic press, 50 ton capacity',
            power_rating_kw=7.5,
            primary_measurement='pressure'
        ),
        
        'hydraulic_parker_hpu_012': MachineRegistryEntry(
            model_id='hydraulic_parker_hpu_012',
            category='hydraulic',
            manufacturer='Parker',
            model_number='HPU-7500',
            profile_filename='hydraulic_parker_hpu_012.json',
            description='Hydraulic power unit, 95 lpm flow',
            power_rating_kw=11.0,
            primary_measurement='pressure'
        ),
        
        # ===== CONVEYORS =====
        'conveyor_dorner_2200_013': MachineRegistryEntry(
            model_id='conveyor_dorner_2200_013',
            category='conveyor',
            manufacturer='Dorner',
            model_number='2200 Series',
            profile_filename='conveyor_dorner_2200_013.json',
            description='Belt conveyor, 24" width, 0.37 kW motor',
            power_rating_kw=0.37,
            primary_measurement='vibration'
        ),
        
        'conveyor_hytrol_e24ez_014': MachineRegistryEntry(
            model_id='conveyor_hytrol_e24ez_014',
            category='conveyor',
            manufacturer='Hytrol',
            model_number='E24EZ',
            profile_filename='conveyor_hytrol_e24ez_014.json',
            description='Roller conveyor, 24V DC motorized rollers',
            power_rating_kw=0.15,
            primary_measurement='vibration'
        ),
        
        # ===== ROBOTS =====
        'robot_fanuc_m20ia_015': MachineRegistryEntry(
            model_id='robot_fanuc_m20ia_015',
            category='robot',
            manufacturer='FANUC',
            model_number='M-20iA',
            profile_filename='robot_fanuc_m20ia_015.json',
            description='6-axis robot, 20 kg payload, harmonic drives',
            power_rating_kw=3.5,
            primary_measurement='vibration'
        ),
        
        'robot_abb_irb6700_016': MachineRegistryEntry(
            model_id='robot_abb_irb6700_016',
            category='robot',
            manufacturer='ABB',
            model_number='IRB 6700-200/2.60',
            profile_filename='robot_abb_irb6700_016.json',
            description='Heavy robot, 200 kg payload, 2600 mm reach',
            power_rating_kw=25.0,
            primary_measurement='vibration'
        ),
        
        # ===== TRANSFORMER =====
        'transformer_square_d_017': MachineRegistryEntry(
            model_id='transformer_square_d_017',
            category='transformer',
            manufacturer='Square D',
            model_number='EE500T3H',
            profile_filename='transformer_square_d_017.json',
            description='Dry-type transformer, 500 kVA, 480V-208Y/120V',
            power_rating_kw=None,
            primary_measurement='thermal'
        ),
        
        # ===== COOLING TOWER =====
        'cooling_tower_bac_vti_018': MachineRegistryEntry(
            model_id='cooling_tower_bac_vti_018',
            category='cooling_tower',
            manufacturer='BAC',
            model_number='VTI 461',
            profile_filename='cooling_tower_bac_vti_018.json',
            description='Induced draft cooling tower, 500 ton capacity',
            power_rating_kw=7.5,
            primary_measurement='vibration'
        ),
    }
    
    @classmethod
    def get_entry(cls, model_id: str) -> Optional[MachineRegistryEntry]:
        """Get registry entry for a machine"""
        return cls.MACHINES.get(model_id)
    
    @classmethod
    def get_category(cls, model_id: str) -> str:
        """Get category for a machine"""
        entry = cls.get_entry(model_id)
        return entry.category if entry else 'unknown'
    
    @classmethod
    def get_profile_filename(cls, model_id: str) -> Optional[str]:
        """Get profile filename for a machine"""
        entry = cls.get_entry(model_id)
        return entry.profile_filename if entry else None
    
    @classmethod
    def list_by_category(cls, category: str) -> List[str]:
        """List all machine IDs in a category"""
        return [
            model_id for model_id, entry in cls.MACHINES.items()
            if entry.category == category
        ]
    
    @classmethod
    def list_all_categories(cls) -> List[str]:
        """List all unique categories"""
        categories = set(entry.category for entry in cls.MACHINES.values())
        return sorted(categories)
    
    @classmethod
    def list_all_machines(cls) -> List[str]:
        """List all machine model IDs"""
        return sorted(cls.MACHINES.keys())
    
    @classmethod
    def get_machines_by_power_range(cls, 
                                   min_kw: float, 
                                   max_kw: float) -> List[str]:
        """Get machines within power rating range"""
        return [
            model_id for model_id, entry in cls.MACHINES.items()
            if entry.power_rating_kw is not None
            and min_kw <= entry.power_rating_kw <= max_kw
        ]
    
    @classmethod
    def get_profile_path(cls, model_id: str, base_dir: Optional[Path] = None) -> Optional[Path]:
        """
        Get full path to profile JSON file
        
        Args:
            model_id: Machine model ID
            base_dir: Base directory (defaults to 'data/real_machines/profiles/')
        
        Returns:
            Path to profile file or None if machine not found
        """
        entry = cls.get_entry(model_id)
        if not entry:
            return None
        
        if base_dir is None:
            # Default path relative to this file
            base_dir = Path(__file__).parent.parent / "data" / "real_machines" / "profiles"
        
        return base_dir / entry.profile_filename
    
    @classmethod
    def validate_registry(cls, profiles_dir: Optional[Path] = None) -> Dict[str, bool]:
        """
        Validate that all profile files exist
        
        Args:
            profiles_dir: Directory containing profile files
        
        Returns:
            Dictionary mapping model_id -> file_exists (bool)
        """
        if profiles_dir is None:
            profiles_dir = Path(__file__).parent.parent / "data" / "real_machines" / "profiles"
        
        validation = {}
        for model_id, entry in cls.MACHINES.items():
            profile_path = profiles_dir / entry.profile_filename
            validation[model_id] = profile_path.exists()
        
        return validation


if __name__ == "__main__":
    # Test the registry
    print("=" * 70)
    print("Machine Registry Test")
    print("=" * 70)
    
    # List all categories
    print("\nCategories:")
    for category in MachineRegistry.list_all_categories():
        machines = MachineRegistry.list_by_category(category)
        print(f"  {category}: {len(machines)} machines")
        for machine in machines:
            entry = MachineRegistry.get_entry(machine)
            print(f"    - {machine}")
            print(f"      {entry.manufacturer} {entry.model_number}")
            if entry.power_rating_kw:
                print(f"      Power: {entry.power_rating_kw} kW")
    
    # Test power range query
    print("\n\nMachines with power 5-50 kW:")
    for machine in MachineRegistry.get_machines_by_power_range(5, 50):
        entry = MachineRegistry.get_entry(machine)
        print(f"  {machine}: {entry.power_rating_kw} kW")
    
    # Validate registry
    print("\n\nRegistry Validation:")
    validation = MachineRegistry.validate_registry()
    valid_count = sum(validation.values())
    total_count = len(validation)
    print(f"  Valid profiles: {valid_count}/{total_count}")
    
    missing = [m for m, exists in validation.items() if not exists]
    if missing:
        print(f"  Missing profiles:")
        for m in missing:
            print(f"    - {m}")
