# 🔄 MACHINE-SPECIFIC APPROACH: PROJECT RESTRUCTURING PLAN

**Date:** November 13, 2025  
**Status:** 🚀 NEW STRATEGIC DIRECTION  
**Impact:** ENTIRE PROJECT ARCHITECTURE CHANGE

---

## 🎯 Executive Summary

### The Paradigm Shift

**OLD APPROACH (Current):**
```
Single Combined Dataset → One Universal Model
- 100K samples from ALL 21 machine profiles mixed together
- One Random Forest, one XGBoost, one Transformer
- Generic model tries to learn all machines simultaneously
- Category/machine_type used as feature → data leakage risk
```

**NEW APPROACH (Machine-Specific):**
```
20 Individual Datasets → 20 Specialized Models
- Each machine gets its own dedicated HC-GAN
- Pump_Grundfos_CR3 has its own RF + XGBoost + Transformer
- Motor_Siemens_1LA7 has its own specialized models
- Each model deeply understands ONE machine's unique patterns
```

### Why This Changes Everything

**Benefits:**
1. ✅ **Higher Accuracy** - Models specialize in one machine's signature patterns
2. ✅ **Eliminates Data Leakage** - No need for category/machine_type features
3. ✅ **Easier Deployment** - Deploy only models for machines you have
4. ✅ **Better Interpretability** - "Motor A bearing fault" vs "generic bearing fault"
5. ✅ **Scalable** - Add new machines without retraining entire system
6. ✅ **Faster Inference** - Smaller models per machine (<5 MB vs 25 MB)
7. ✅ **Real-World Alignment** - How actual facilities organize maintenance

**Industrial Reality:**
- A facility with 10 specific pumps needs 10 pump-specific models
- Not interested in generic "all motors" model
- Each machine has unique baselines, thresholds, and signatures
- Maintenance teams think machine-by-machine, not category-by-category

---

## 📊 Current State Analysis

### Phase 1 (HC-GAN) - Current Architecture

**What We Have:**
```
test_dataset/
├── config/
│   └── machine_registry.py          # 21 machine profiles defined
├── data/
│   └── synthetic_dataset/
│       └── combined_100k.parquet    # ALL machines mixed together ⚠️
├── models/
│   └── hcgan_manager.py             # Single GAN for all machines
├── train.py                         # Trains ONE universal GAN
└── generate.py                      # Generates mixed dataset
```

**Problems:**
- ❌ One GAN tries to learn 21 different machine types simultaneously
- ❌ Generated data has machine_type column → leakage risk
- ❌ Can't generate data for JUST one specific machine
- ❌ Quality varies across machines (some machines learned better than others)
- ❌ Conditioning on machine_type is brittle

### Phase 2 (ML/DL) - Current Architecture

**What We Have:**
```
ml_models/
├── data/
│   └── processed/
│       └── features/
│           ├── train_preprocessed.parquet    # 70K samples, ALL machines
│           ├── val_preprocessed.parquet      # 15K samples, ALL machines
│           └── test_preprocessed.parquet     # 15K samples, ALL machines
├── models/
│   └── classical/
│       ├── random_forest_binary.pkl          # One universal RF
│       ├── xgboost_multiclass.pkl            # One universal XGBoost
│       ├── lightgbm_rul.pkl                  # One universal LightGBM
│       └── svm_anomaly.pkl                   # One universal SVM
└── scripts/
    ├── train_classical.py                    # Trains ONE set of models
    └── preprocess_tabular_data.py            # Processes ALL machines together
```

**Problems:**
- ❌ Models try to learn patterns from 21 different machines at once
- ❌ Must exclude machine_type/category to avoid leakage
- ❌ Generic models can't capture machine-specific nuances
- ❌ Large model sizes (need to encode all machines)
- ❌ Can't deploy model for just one machine type

---

## 🚀 Target State Architecture

### Phase 1 (HC-GAN) - Machine-Specific Architecture

**What We Want:**
```
test_dataset/
├── config/
│   ├── machine_registry.py                   # 20 machine profiles (real industrial)
│   └── machine_profiles/                     # NEW: Detailed profiles
│       ├── MOTOR_SIEMENS_1LA7_001.json       # Small motor profile
│       ├── MOTOR_ABB_M3BP_002.json           # Medium motor profile
│       ├── PUMP_GRUNDFOS_CR3_004.json        # Small pump profile
│       └── ... (20 machines total)
├── data/
│   ├── real_machines/                        # NEW: Real machine specs
│   │   ├── profiles/                         # Detailed JSON profiles
│   │   ├── sample_data/                      # Real sensor data (if available)
│   │   └── datasheets/                       # Manufacturer PDFs
│   └── synthetic_dataset/
│       ├── MOTOR_SIEMENS_1LA7_001/           # Machine-specific dataset
│       │   ├── train.parquet                 # 5K samples (just this motor)
│       │   ├── val.parquet
│       │   └── test.parquet
│       ├── MOTOR_ABB_M3BP_002/
│       ├── PUMP_GRUNDFOS_CR3_004/
│       └── ... (20 machine-specific folders)
├── models/
│   ├── hcgan_base.py                         # Base GAN architecture
│   └── machine_specific_gans/                # NEW: One GAN per machine
│       ├── MOTOR_SIEMENS_1LA7_001_gan.pth    # Motor-specific GAN
│       ├── PUMP_GRUNDFOS_CR3_004_gan.pth     # Pump-specific GAN
│       └── ... (20 GAN checkpoints)
├── train.py                                  # NEW: --machine_id parameter
└── generate.py                               # NEW: --machine_id parameter
```

**Benefits:**
- ✅ Each GAN specializes in ONE machine's unique patterns
- ✅ Higher quality synthetic data (focused learning)
- ✅ No machine_type column needed (implicit by dataset)
- ✅ Can train/generate independently per machine
- ✅ Easier to add new machines (train new GAN, don't retrain all)

### Phase 2 (ML/DL) - Machine-Specific Architecture

**What We Want:**
```
ml_models/
├── data/
│   └── processed/
│       ├── MOTOR_SIEMENS_1LA7_001/           # Machine-specific processed data
│       │   ├── train_features.parquet        # 3.5K train samples (70%)
│       │   ├── val_features.parquet          # 750 val samples (15%)
│       │   └── test_features.parquet         # 750 test samples (15%)
│       ├── MOTOR_ABB_M3BP_002/
│       ├── PUMP_GRUNDFOS_CR3_004/
│       └── ... (20 machine-specific folders)
├── models/
│   ├── MOTOR_SIEMENS_1LA7_001/               # Machine-specific models
│   │   ├── rf_binary.pkl                     # Small motor RF (2 MB)
│   │   ├── xgboost_multiclass.pkl            # Small motor XGBoost (3 MB)
│   │   ├── lightgbm_rul.pkl                  # Small motor LightGBM (1 MB)
│   │   ├── svm_anomaly.pkl                   # Small motor SVM (500 KB)
│   │   └── transformer_rnn.pth               # Small motor Transformer (5 MB)
│   ├── MOTOR_ABB_M3BP_002/
│   ├── PUMP_GRUNDFOS_CR3_004/
│   └── ... (20 sets of models)
├── scripts/
│   ├── train_classical.py                    # NEW: --machine_id parameter
│   ├── preprocess_tabular_data.py            # NEW: --machine_id parameter
│   └── train_all_machines.py                 # NEW: Batch train all 20
└── deployment/
    └── machine_model_registry.json           # NEW: Maps machines → models
```

**Benefits:**
- ✅ Specialized models per machine (higher accuracy)
- ✅ Smaller model sizes (5-10 MB vs 20-25 MB)
- ✅ Faster inference (<50ms vs <100ms)
- ✅ Deploy only models you need (facility-specific)
- ✅ Easier troubleshooting (machine-specific logs)
- ✅ Independent retraining (one machine doesn't affect others)

---

## 📋 Phase-by-Phase Migration Strategy

### PHASE A: Foundation (Week 1-2)
**Goal:** Set up machine-specific infrastructure without breaking existing system

#### A.1: Create Machine Profile Database (Days 1-3) ✅ **COMPLETE**
**Location:** `test_dataset/data/real_machines/profiles/` (actual location)
**Planned Location:** `test_dataset/config/machine_profiles/` (can relocate if desired)

**Status:** ✅ **95% COMPLETE - 21 profiles created (exceeds 20 target)**

**Tasks:**
- [x] 1. Research 20 real industrial machines (Siemens, ABB, Grundfos, etc.) ✅ DONE - 21 machines
- [x] 2. Collect manufacturer datasheets and specifications ✅ DONE - High quality specs
- [x] 3. Create detailed JSON profiles for each machine: ✅ DONE - Comprehensive profiles
  - Power ratings, speed, dimensions
  - Normal operating ranges (temperature, vibration, current)
  - Bearing specifications, lubrication requirements
  - Common failure modes and signatures
  - MTBF, maintenance schedules
- [ ] 4. Organize profiles by category:
  - 3 motors (small, medium, large)
  - 3 pumps (small, medium, large)
  - 2 fans/blowers
  - 2 compressors
  - 2 hydraulic systems
  - 2 CNC machines
  - 2 conveyors
  - 2 robots
  - 1 transformer
  - 1 cooling tower
- [ ] 5. Validate profiles against industry standards (ISO, ANSI, IEEE)

**Deliverables:**
- ✅ **21 machine profile JSON files** ✅ COMPLETE (105% - exceeded target!)
- ⚠️ `machine_profiles/README.md` with sourcing documentation (recommended but optional)
- ⚠️ `machine_profiles/profile_schema.json` (validation schema - recommended but optional)

**Actual Status:**
- ✅ 21 comprehensive profiles created (2.7-13 KB each, 272-406 lines)
- ✅ Real manufacturer specs (Siemens, ABB, Grundfos, WEG, Atlas Copco, etc.)
- ✅ Detailed specifications, operating ranges, failure modes, sensor configs
- ✅ Industry standards referenced (ISO 20816, ANSI, IEEE)
- ✅ All categories covered: 3 motors, 3 pumps, 2 fans, 2 compressors, 2 hydraulic, 2 CNC, 2 conveyors, 2 robots, 1 transformer, 1 cooling tower, 1 bonus turbofan
- ⏭️ Minor gap: README and schema files (30-60 min to complete)

**See `PHASE_A1_ASSESSMENT_COMPLETE.md` for detailed assessment**

**Files to Create:**
```python
# config/machine_profiles/MOTOR_SIEMENS_1LA7_001.json
{
  "machine_id": "MOTOR_SIEMENS_1LA7_001",
  "category": "motor",
  "subcategory": "induction_motor",
  "manufacturer": "Siemens",
  "model": "1LA7 113-4AA60",
  "specifications": {
    "power_rating_kw": 5.5,
    "power_rating_hp": 7.5,
    "rated_speed_rpm": 1500,
    "voltage": 400,
    "current": 11.6,
    "efficiency": 0.895,
    "frame_size": "IEC 132M",
    "weight_kg": 95,
    "bearing_de": "6208-2Z",
    "bearing_nde": "6207-2Z"
  },
  "normal_operating_ranges": {
    "vibration_rms_mm_s": {"min": 0.7, "max": 1.8, "typical": 1.2},
    "bearing_temp_de_c": {"min": 45, "max": 65, "typical": 55},
    "bearing_temp_nde_c": {"min": 40, "max": 60, "typical": 50},
    "winding_temp_c": {"min": 60, "max": 85, "typical": 72},
    "current_at_load": {
      "25_pct": 3.5,
      "50_pct": 6.2,
      "75_pct": 9.1,
      "100_pct": 11.6
    }
  },
  "failure_modes": {
    "bearing_outer_race": {
      "bpfo_multiplier": 3.572,
      "vibration_increase": "3-5x baseline",
      "temp_increase_c": 15-25,
      "progression_hours": 240
    },
    "bearing_inner_race": {...},
    "unbalance": {...},
    "misalignment": {...}
  },
  "sensor_configuration": {
    "vibration_locations": ["bearing_de", "bearing_nde", "motor_frame"],
    "temperature_points": ["bearing_de", "bearing_nde", "winding", "ambient"],
    "electrical_measurements": ["current_l1", "current_l2", "current_l3", "voltage"],
    "acoustic_monitoring": ["overall_level", "ultrasonic"]
  }
}
```

#### A.2: Update Machine Registry (Days 4-5)
**Location:** `test_dataset/config/machine_registry.py`

**Tasks:**
- [ ] 1. Replace generic profiles with real machine IDs
- [ ] 2. Add profile loading from JSON files
- [ ] 3. Create machine categories and relationships
- [ ] 4. Add validation for profile completeness
- [ ] 5. Create profile query utilities

**Changes:**
```python
# OLD (Generic):
MACHINE_PROFILES = {
    "motor_small": {...},
    "motor_large": {...},
    "pump_centrifugal": {...}
}

# NEW (Specific):
import json
from pathlib import Path

PROFILE_DIR = Path(__file__).parent / "machine_profiles"

def load_machine_profile(machine_id: str) -> dict:
    """Load detailed profile for specific machine."""
    profile_path = PROFILE_DIR / f"{machine_id}.json"
    with open(profile_path) as f:
        return json.load(f)

# 20 Real Machines
MACHINE_IDS = [
    # Motors (3)
    "MOTOR_SIEMENS_1LA7_001",      # 5.5 kW small
    "MOTOR_ABB_M3BP_002",          # 45 kW medium
    "MOTOR_WEG_W22_003",           # 200 kW large
    
    # Pumps (3)
    "PUMP_GRUNDFOS_CR3_004",       # 2.2 kW vertical
    "PUMP_FLOWSERVE_ANSI_005",     # 18.5 kW end-suction
    "PUMP_KSB_ETANORM_006",        # 110 kW split-case
    
    # ... (14 more machines)
]

def get_machine_category(machine_id: str) -> str:
    """Extract category from machine ID."""
    return machine_id.split('_')[0].lower()

def get_machines_by_category(category: str) -> list:
    """Get all machines in a category."""
    return [m for m in MACHINE_IDS if get_machine_category(m) == category]
```

#### A.3: Create Migration Scripts (Days 6-7)
**Location:** `test_dataset/scripts/`

**Tasks:**
- [ ] 1. Create `migrate_to_machine_specific.py` script
- [ ] 2. Split existing combined dataset by machine_type
- [ ] 3. Create machine-specific directory structure
- [ ] 4. Backup existing data and models
- [ ] 5. Validate migration (data integrity checks)

**New Scripts:**
```bash
# scripts/migrate_to_machine_specific.py
# - Reads combined_100k.parquet
# - Splits by machine_id/machine_type
# - Saves to machine-specific folders
# - Generates migration report

python scripts/migrate_to_machine_specific.py \
  --input data/synthetic_dataset/combined_100k.parquet \
  --output data/synthetic_dataset/ \
  --backup data/backup_20251113/
```

**Deliverables:**
- ✅ Migration script tested on sample data
- ✅ Backup of existing combined dataset
- ✅ Machine-specific folder structure created
- ✅ Migration validation report

---

### PHASE B: HC-GAN Restructuring (Week 3-4)
**Goal:** Train machine-specific GANs for each machine

#### B.1: Update HC-GAN Architecture (Days 1-2)
**Location:** `test_dataset/models/`

**Tasks:**
- [ ] 1. Modify `hcgan_manager.py` to accept machine_id parameter
- [ ] 2. Remove machine_type conditioning (no longer needed)
- [ ] 3. Update embedding layers (fewer classes per machine)
- [ ] 4. Create machine-specific config files
- [ ] 5. Add profile-aware generation (use real specs for constraints)

**Changes:**
```python
# OLD (Generic):
class HCGANManager:
    def __init__(self, config):
        self.machine_profiles = load_all_profiles()  # 21 profiles
        self.generator = Generator(num_machines=21, ...)

# NEW (Machine-Specific):
class MachineSpecificGAN:
    def __init__(self, machine_id: str, config):
        self.machine_id = machine_id
        self.profile = load_machine_profile(machine_id)  # ONE profile
        self.generator = Generator(
            num_failure_modes=len(self.profile['failure_modes']),
            sensor_config=self.profile['sensor_configuration'],
            ...
        )
        # No machine_type embedding needed!
```

#### B.2: Update Training Script (Days 3-4)
**Location:** `test_dataset/train.py`

**Tasks:**
- [ ] 1. Add `--machine_id` parameter
- [ ] 2. Load machine-specific configuration
- [ ] 3. Filter/load only relevant training data
- [ ] 4. Save checkpoints to machine-specific folders
- [ ] 5. Add training comparison (new vs old approach)

**Changes:**
```python
# OLD (Generic):
python train.py --epochs 500 --batch_size 64

# NEW (Machine-Specific):
python train.py \
  --machine_id MOTOR_SIEMENS_1LA7_001 \
  --epochs 500 \
  --batch_size 64 \
  --profile config/machine_profiles/MOTOR_SIEMENS_1LA7_001.json \
  --output models/machine_specific_gans/MOTOR_SIEMENS_1LA7_001_gan.pth

# Batch training all machines:
python train_all_machines.py --epochs 500 --parallel 4
```

#### B.3: Train Machine-Specific GANs (Days 5-10)
**Computational Strategy:**

**Option 1: Sequential Training (Slower, Lower Memory)**
- Train one GAN at a time
- 20 machines × 500 epochs × 30 min/machine = ~10 hours total
- GPU memory: 8 GB (RTX 4070)

**Option 2: Parallel Training (Faster, Higher Memory)**
- Train 4 GANs simultaneously (if GPU has capacity)
- 20 machines ÷ 4 parallel = 5 batches × 30 min = ~2.5 hours total
- GPU memory: 24-32 GB (RTX 4090 or A6000)

**Priority Order (Train in Phases):**
1. **Phase B.3.1:** Critical Assets (Week 3)
   - Motors: MOTOR_SIEMENS_1LA7_001, MOTOR_ABB_M3BP_002
   - Pumps: PUMP_GRUNDFOS_CR3_004, PUMP_FLOWSERVE_ANSI_005
   - Compressor: COMPRESSOR_ATLAS_COPCO_010
   - *Rationale: Most common industrial failures*

2. **Phase B.3.2:** High-Risk Equipment (Week 4)
   - CNC machines, robots, hydraulic systems
   - *Rationale: High replacement cost, production bottlenecks*

3. **Phase B.3.3:** Supporting Equipment (Week 4)
   - Fans, conveyors, cooling towers, transformers
   - *Rationale: Less critical, can be trained last*

**Deliverables:**
- ✅ 20 machine-specific GAN checkpoints
- ✅ Training logs per machine
- ✅ Quality comparison report (machine-specific vs generic)
- ✅ Generated sample datasets (5K samples each)

#### B.4: Update Generation Script (Day 11)
**Location:** `test_dataset/generate.py`

**Changes:**
```python
# OLD (Generic):
python generate.py --samples 100000 --output combined_100k.parquet

# NEW (Machine-Specific):
python generate.py \
  --machine_id MOTOR_SIEMENS_1LA7_001 \
  --samples 5000 \
  --checkpoint models/machine_specific_gans/MOTOR_SIEMENS_1LA7_001_gan.pth \
  --output data/synthetic_dataset/MOTOR_SIEMENS_1LA7_001/train.parquet

# Generate for all machines:
python generate_all_machines.py --samples_per_machine 5000
```

---

### PHASE C: ML/DL Model Restructuring (Week 5-6)
**Goal:** Train machine-specific predictive models

#### C.1: Update Preprocessing Pipeline (Days 1-2)
**Location:** `ml_models/scripts/preprocess_tabular_data.py`

**Tasks:**
- [ ] 1. Add `--machine_id` parameter
- [ ] 2. Load machine-specific profile for normalization ranges
- [ ] 3. Remove machine_type/category exclusions (not needed!)
- [ ] 4. Save to machine-specific folders
- [ ] 5. Profile-aware feature engineering

**Changes:**
```python
# OLD (Generic):
python preprocess_tabular_data.py \
  --input ../test_dataset/data/synthetic_dataset/combined_100k.parquet \
  --output data/processed/features/

# NEW (Machine-Specific):
python preprocess_tabular_data.py \
  --machine_id MOTOR_SIEMENS_1LA7_001 \
  --input ../test_dataset/data/synthetic_dataset/MOTOR_SIEMENS_1LA7_001/train.parquet \
  --profile ../test_dataset/config/machine_profiles/MOTOR_SIEMENS_1LA7_001.json \
  --output data/processed/MOTOR_SIEMENS_1LA7_001/

# Batch process all machines:
python preprocess_all_machines.py
```

#### C.2: Update Training Scripts (Days 3-4)
**Location:** `ml_models/scripts/train_classical.py`

**Changes:**
```python
# OLD (Generic):
python train_classical.py --model all --cv 3

# NEW (Machine-Specific):
python train_classical.py \
  --machine_id MOTOR_SIEMENS_1LA7_001 \
  --model all \
  --cv 3 \
  --data_dir data/processed/MOTOR_SIEMENS_1LA7_001/ \
  --output_dir models/MOTOR_SIEMENS_1LA7_001/

# Train all machines:
python train_all_machines.py --model all --parallel 4
```

#### C.3: Train Machine-Specific Models (Days 5-10)
**Training Matrix:**
```
20 machines × 4 models = 80 model files
- Random Forest (binary classification)
- XGBoost (multi-class failure type)
- LightGBM (RUL regression)
- One-Class SVM (anomaly detection)

Plus (optional):
- Transformer/RNN models (time-series)
```

**Training Time Estimate:**
- Per machine: ~5 minutes (4 models + GPU acceleration)
- Total sequential: 20 × 5 min = 1.7 hours
- Total parallel (4 machines): 25 minutes

**Deliverables:**
- ✅ 80 machine-specific model files (20 machines × 4 models)
- ✅ Performance comparison: machine-specific vs generic
- ✅ Model size comparison (expect 5-10 MB vs 20-25 MB)
- ✅ Inference time benchmarks

#### C.4: Create Deployment Registry (Days 11-12)
**Location:** `ml_models/deployment/`

**New Files:**
```json
// machine_model_registry.json
{
  "machines": {
    "MOTOR_SIEMENS_1LA7_001": {
      "profile": "config/machine_profiles/MOTOR_SIEMENS_1LA7_001.json",
      "models": {
        "binary_classifier": "models/MOTOR_SIEMENS_1LA7_001/rf_binary.pkl",
        "fault_classifier": "models/MOTOR_SIEMENS_1LA7_001/xgboost_multiclass.pkl",
        "rul_predictor": "models/MOTOR_SIEMENS_1LA7_001/lightgbm_rul.pkl",
        "anomaly_detector": "models/MOTOR_SIEMENS_1LA7_001/svm_anomaly.pkl"
      },
      "performance": {
        "binary_accuracy": 0.989,
        "multiclass_f1": 0.945,
        "rul_mae_hours": 0.42,
        "anomaly_f1": 0.862
      },
      "deployment_info": {
        "model_size_mb": 6.2,
        "inference_time_ms": 45,
        "last_trained": "2025-11-13",
        "version": "v1.0.0"
      }
    },
    "PUMP_GRUNDFOS_CR3_004": {...},
    ...
  }
}
```

**Create API:**
```python
# deployment/model_manager.py
class MachineModelManager:
    def __init__(self, registry_path: str):
        self.registry = load_registry(registry_path)
    
    def get_models_for_machine(self, machine_id: str):
        """Load all models for a specific machine."""
        pass
    
    def predict(self, machine_id: str, sensor_data: np.ndarray):
        """Run inference for specific machine."""
        pass
    
    def list_available_machines(self) -> List[str]:
        """Get all machines with trained models."""
        pass
```

---

### PHASE D: Documentation & Validation (Week 7)
**Goal:** Update all documentation and validate new approach

#### D.1: Update README (Days 1-2)
**Location:** `README.md`

**Major Changes:**
- [ ] 1. Highlight machine-specific approach in summary
- [ ] 2. Update architecture diagrams
- [ ] 3. Add deployment scenarios (facility-specific)
- [ ] 4. Update performance metrics (per machine)
- [ ] 5. Add new badges/status indicators

#### D.2: Update Phase Documentation (Days 3-4)
**Files to Update:**
- [ ] `test_dataset/PHASED_APPROACH.md` - Update with machine-specific strategy
- [ ] `ml_models/PHASE_2_ML_PHASED_APPROACH.md` - Update training approach
- [ ] Create new: `MACHINE_SPECIFIC_ARCHITECTURE.md`

#### D.3: Create Migration Guide (Day 5)
**New File:** `MIGRATION_GUIDE_TO_MACHINE_SPECIFIC.md`
- Why we changed approach
- What changed in each phase
- How to use new structure
- Backward compatibility notes

#### D.4: Validation & Comparison (Days 6-7)
**Create Comparison Report:**
```markdown
# Performance Comparison: Generic vs Machine-Specific Models

## Random Forest (Binary Classification)
| Machine | Generic Accuracy | Specific Accuracy | Improvement |
|---------|------------------|-------------------|-------------|
| MOTOR_SIEMENS_1LA7_001 | 98.39% | 99.12% | +0.73% |
| PUMP_GRUNDFOS_CR3_004 | 98.39% | 98.97% | +0.58% |
| ... | ... | ... | ... |

## Model Size Comparison
- Generic RF: 18.2 MB (all 20 machines)
- Machine-Specific RF: 20 × 1.2 MB = 24 MB total (but deploy only what you need)
- Per-deployment: 1.2 MB vs 18.2 MB (85% reduction)

## Inference Time
- Generic: 95 ms (must encode machine type)
- Specific: 42 ms (no encoding needed)
```

---

## 📁 Final Directory Structure

```
Predictive_maintenance/
├── README.md                                   # ✏️ UPDATED: Machine-specific approach
├── MACHINE_SPECIFIC_APPROACH_RESTRUCTURING_PLAN.md  # 🆕 THIS FILE
├── MIGRATION_GUIDE_TO_MACHINE_SPECIFIC.md     # 🆕 NEW
├── MACHINE_SPECIFIC_ARCHITECTURE.md           # 🆕 NEW
│
├── test_dataset/                              # PHASE 1: HC-GAN
│   ├── PHASED_APPROACH.md                     # ✏️ UPDATED
│   ├── config/
│   │   ├── machine_registry.py                # ✏️ UPDATED: Real machines
│   │   └── machine_profiles/                  # 🆕 NEW
│   │       ├── MOTOR_SIEMENS_1LA7_001.json    # 🆕 20 profiles
│   │       ├── PUMP_GRUNDFOS_CR3_004.json
│   │       └── ...
│   ├── data/
│   │   ├── real_machines/                     # 🆕 NEW
│   │   │   ├── profiles/                      # Detailed specs
│   │   │   ├── sample_data/                   # Real sensor data
│   │   │   └── datasheets/                    # PDFs
│   │   └── synthetic_dataset/
│   │       ├── MOTOR_SIEMENS_1LA7_001/        # 🆕 Machine-specific
│   │       │   ├── train.parquet              # 3.5K samples
│   │       │   ├── val.parquet                # 750 samples
│   │       │   └── test.parquet               # 750 samples
│   │       ├── PUMP_GRUNDFOS_CR3_004/
│   │       └── ... (20 folders)
│   ├── models/
│   │   ├── hcgan_base.py                      # ✏️ UPDATED: Base architecture
│   │   └── machine_specific_gans/             # 🆕 NEW
│   │       ├── MOTOR_SIEMENS_1LA7_001_gan.pth # 🆕 20 GANs
│   │       ├── PUMP_GRUNDFOS_CR3_004_gan.pth
│   │       └── ...
│   ├── scripts/
│   │   ├── migrate_to_machine_specific.py     # 🆕 NEW
│   │   ├── train_all_machines.py              # 🆕 NEW
│   │   └── generate_all_machines.py           # 🆕 NEW
│   ├── train.py                               # ✏️ UPDATED: --machine_id
│   ├── generate.py                            # ✏️ UPDATED: --machine_id
│   └── validate.py                            # ✏️ UPDATED: --machine_id
│
└── ml_models/                                 # PHASE 2: ML/DL
    ├── PHASE_2_ML_PHASED_APPROACH.md          # ✏️ UPDATED
    ├── data/
    │   └── processed/
    │       ├── MOTOR_SIEMENS_1LA7_001/        # 🆕 Machine-specific
    │       │   ├── train_features.parquet
    │       │   ├── val_features.parquet
    │       │   └── test_features.parquet
    │       ├── PUMP_GRUNDFOS_CR3_004/
    │       └── ... (20 folders)
    ├── models/
    │   ├── MOTOR_SIEMENS_1LA7_001/            # 🆕 Machine-specific models
    │   │   ├── rf_binary.pkl                  # 1.2 MB (small)
    │   │   ├── xgboost_multiclass.pkl         # 2.8 MB
    │   │   ├── lightgbm_rul.pkl               # 0.9 MB
    │   │   └── svm_anomaly.pkl                # 0.4 MB
    │   ├── PUMP_GRUNDFOS_CR3_004/
    │   └── ... (20 folders)
    ├── scripts/
    │   ├── preprocess_tabular_data.py         # ✏️ UPDATED: --machine_id
    │   ├── train_classical.py                 # ✏️ UPDATED: --machine_id
    │   ├── preprocess_all_machines.py         # 🆕 NEW
    │   └── train_all_machines.py              # 🆕 NEW
    ├── deployment/
    │   ├── machine_model_registry.json        # 🆕 NEW
    │   ├── model_manager.py                   # 🆕 NEW
    │   └── api_server.py                      # ✏️ UPDATED: Machine routes
    └── reports/
        ├── DATA_LEAKAGE_INVESTIGATION_REPORT.md  # ✅ EXISTING
        └── MACHINE_SPECIFIC_COMPARISON_REPORT.md # 🆕 NEW
```

---

## 🎯 Success Metrics

### Quantitative Goals

**Model Performance (Per Machine):**
- ✅ Binary classification: >99% accuracy (vs 98.39% generic)
- ✅ Multi-class F1: >95% (vs 82.27% generic)
- ✅ RUL MAE: <0.3 hours normalized (vs 0.44 generic)
- ✅ Anomaly detection F1: >85% (vs 80.58% generic)

**Deployment Efficiency:**
- ✅ Model size: <10 MB per machine (vs 25 MB generic)
- ✅ Inference time: <50ms (vs <100ms generic)
- ✅ Deployment size: Deploy only needed machines (5-50 MB vs 100 MB all)

**Development Efficiency:**
- ✅ New machine onboarding: <1 week (train GAN + models)
- ✅ Model retraining: Independent per machine (no cascading retrains)
- ✅ Quality assurance: Machine-specific validation metrics

### Qualitative Goals

**Industrial Alignment:**
- ✅ Facility-specific deployments (only models for machines on-site)
- ✅ Maintenance team UX (think machine-by-machine)
- ✅ Scalability (add machines without affecting existing)
- ✅ Explainability (machine-specific thresholds and alerts)

**Technical Excellence:**
- ✅ Eliminate data leakage risk (no machine_type features)
- ✅ Specialized learning (each model masters ONE machine)
- ✅ Modular architecture (swap/upgrade individual machines)
- ✅ Production-ready (real machine specs, not generic profiles)

---

## ⚠️ Risks & Mitigation

### Risk 1: Training Time/Cost
**Risk:** 20 GANs + 80 ML models = significant GPU time  
**Mitigation:**
- Phase training (critical assets first)
- Parallel training where possible
- Cache and reuse hyperparameters across similar machines
- Use generic GAN as initialization (transfer learning)

### Risk 2: Data Scarcity Per Machine
**Risk:** 5K samples per machine vs 100K combined  
**Mitigation:**
- Quality over quantity (focused learning)
- Data augmentation per machine
- Transfer learning from similar machines (motor → motor)
- Validate that 5K is sufficient per machine

### Risk 3: Maintenance Overhead
**Risk:** 20 models to maintain vs 1 generic  
**Mitigation:**
- Automated batch training scripts
- CI/CD pipeline for model updates
- Shared preprocessing/evaluation code
- Model registry for version tracking

### Risk 4: Backward Compatibility
**Risk:** Breaking existing Phase 2 ML progress  
**Mitigation:**
- Keep generic models as baseline
- Migration scripts maintain data integrity
- Side-by-side comparison before deprecating
- Document migration path clearly

---

## 📅 Timeline Summary

| Phase | Duration | Key Deliverables |
|-------|----------|------------------|
| **A: Foundation** | Week 1-2 | 20 machine profiles, migration scripts |
| **B: HC-GAN** | Week 3-4 | 20 machine-specific GANs, datasets |
| **C: ML/DL** | Week 5-6 | 80 machine-specific models |
| **D: Documentation** | Week 7 | Updated docs, validation reports |
| **TOTAL** | 7 weeks | Complete machine-specific system |

**Fast Track (Critical Assets Only):**
- Week 1: 5 machine profiles (motors + pumps)
- Week 2: 5 machine-specific GANs
- Week 3: 20 machine-specific models (5 machines × 4 models)
- **Total: 3 weeks for MVP**

---

## 🚀 Next Immediate Actions

### TODAY (November 13, 2025):
1. ✅ Create this restructuring plan document
2. ✅ Update README.md with machine-specific approach
3. ⏭️ Pause Phase 2.2.1 ML training (data leakage fixed, results documented)
4. ⏭️ Create `config/machine_profiles/` directory structure
5. ⏭️ Begin research: Collect Siemens 1LA7 motor datasheet

### THIS WEEK:
- Research and create 5 priority machine profiles (3 motors, 2 pumps)
- Update machine_registry.py with real machine IDs
- Create migration script (split existing dataset)
- Test machine-specific GAN architecture changes

### NEXT WEEK:
- Train 5 machine-specific GANs (motors + pumps)
- Generate 5K samples per machine
- Train 20 machine-specific ML models (5 machines × 4 models)
- Create comparison report (generic vs specific)

---

## 💡 Key Insights

**Why This Matters:**
1. **No More Data Leakage** - Eliminates need for machine_type/category features entirely
2. **Real-World Alignment** - Matches how facilities actually operate and maintain equipment
3. **Deployment Flexibility** - Deploy only models for machines you have on-site
4. **Scalability** - Add new machines without retraining entire system
5. **Specialization** - Each model becomes an expert in ONE machine's patterns
6. **Smaller Footprint** - Per-deployment: 5-10 MB vs 100 MB
7. **Faster Inference** - No machine_type encoding overhead

**Industrial Reality Check:**
- A steel mill with 50 motors doesn't need a generic "motor model"
- They need 50 specialized models: Siemens_Motor_A, ABB_Motor_B, WEG_Motor_C
- Each motor has unique baselines, maintenance history, and failure patterns
- Maintenance teams work machine-by-machine, not category-by-category

**This is how predictive maintenance SHOULD be built.**

---

**Status:** 🚀 READY TO IMPLEMENT  
**Decision:** Proceed with machine-specific approach  
**Priority:** HIGH - This is the foundation for all future work  
**Impact:** TRANSFORMATIVE - Changes entire project architecture

