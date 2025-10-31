# GAN Architecture Selection for Phase 3: Machine-Specific Data Generation

## Problem Context

We have:
- **21 different machine models** (motors, pumps, fans, compressors, CNC, hydraulic, conveyors, robots, transformer, cooling tower, turbofan)
- **11 categories** (motor, pump, fan, compressor, cnc, hydraulic, conveyor, robot, transformer, cooling_tower, turbofan)
- **57 features** (47 sensor readings + 10 contextual fields)
- **14 failure modes** (normal + 13 fault types)
- **2,100 validation samples** with profile-based baselines

**Goal:** Generate realistic synthetic sensor data conditioned on:
1. **Machine model** (specific machine like "motor_siemens_1la7_001")
2. **Failure mode** (normal, bearing_outer_race, unbalance, etc.)
3. **Operating context** (load%, ambient temp, etc.)

---

## Option 1: AC-GAN (Auxiliary Classifier GAN)

### Architecture
```
Generator: G(z, c) → x
Discriminator: D(x) → (real/fake, class)
```

**How it works:**
- Generator takes noise `z` + class label `c` → generates sample `x`
- Discriminator outputs TWO things:
  1. Real/fake probability
  2. Class prediction (auxiliary classifier)
- Loss = GAN loss + classification loss

### Pros for Our Use Case ✅
1. **Built-in classification head** - Can classify both machine model AND failure mode
2. **Good for discrete classes** - Our 21 machines + 14 failure modes are discrete
3. **Simpler architecture** - Single discriminator with auxiliary classifier
4. **Proven for multi-class** - Works well when you have 10-100 classes
5. **CTGAN compatibility** - Can extend CTGAN with auxiliary classifier

### Cons for Our Use Case ⚠️
1. **Fixed classes only** - Cannot easily condition on continuous values (load%, temperature)
2. **Limited hierarchical structure** - Doesn't naturally model category → machine hierarchy
3. **Class imbalance issues** - If some machines have few samples
4. **Scalability** - 21 machines × 14 failure modes = 294 possible combinations
5. **No machine similarity** - Treats motor_siemens_5kW and motor_siemens_200kW as completely different

### Best For:
- When you have discrete, flat class structure
- When classes are balanced
- When you don't need hierarchical relationships
- When continuous conditioning is not critical

---

## Option 2: cGAN with Hierarchical Conditioning (HC-GAN approach)

### Architecture
```
Generator: G(z, c_category, c_machine, c_failure, c_context) → x
Discriminator: D(x, c_category, c_machine, c_failure, c_context) → real/fake
```

**How it works:**
- Generator takes noise `z` + **multiple condition vectors**:
  1. `c_category` - one-hot: [motor, pump, fan, ...]
  2. `c_machine` - one-hot: [motor_siemens_001, motor_abb_002, ...]
  3. `c_failure` - one-hot: [normal, bearing_fault, ...]
  4. `c_context` - continuous: [load%, ambient_temp, humidity, ...]
- Discriminator sees both data AND all conditions
- Loss = GAN loss conditioned on all labels

### Pros for Our Use Case ✅✅✅
1. **Hierarchical structure** - Naturally models category → machine → fault progression
2. **Continuous conditioning** - Can condition on load%, temperature, humidity, age
3. **Transfer learning** - Similar machines (e.g., all motors) share features
4. **Flexible conditioning** - Can generate for unseen combinations
5. **Better interpolation** - Can smoothly vary between conditions
6. **CTGAN compatible** - CTGAN already uses conditional generation
7. **Handles imbalance** - Conditioning helps with rare classes

### Cons for Our Use Case ⚠️
1. **More complex** - Multiple conditioning vectors to manage
2. **Requires careful design** - Need to decide what to condition on
3. **More hyperparameters** - Embedding sizes for each condition type
4. **Training complexity** - More moving parts

### Best For: ← **RECOMMENDED FOR OUR USE CASE**
- Hierarchical class structure (category → machine)
- Mixed discrete + continuous conditioning
- Transfer learning between similar machines
- Flexible generation with varied operating conditions

---

## Option 3: CTGAN (Conditional Tabular GAN) - Current Baseline

### Architecture (what we have)
```
Generator: G(z, condition_vector) → x
Discriminator: D(x, condition_vector) → real/fake
Mode-specific normalization for continuous/categorical features
```

**Current CTGAN in SDV:**
- Already handles mixed data types (categorical + continuous)
- Built-in mode-specific normalization
- Conditional sampling support
- Proven for tabular data

### Enhancement Options:
**A. CTGAN + Hierarchical Conditions** ⭐ **RECOMMENDED**
- Keep CTGAN's mode-specific normalization
- Add hierarchical conditioning:
  - Level 1: Category (motor, pump, fan...)
  - Level 2: Specific machine (motor_siemens_001...)
  - Level 3: Failure mode + operating context
- Best of both worlds: CTGAN's tabular handling + hierarchical structure

**B. CTGAN + Auxiliary Classifier** ⭐ **GOOD ALTERNATIVE**
- Keep CTGAN architecture
- Add auxiliary classifier to discriminator
- Classify: machine model, failure mode
- Simpler than full hierarchical

**C. Multiple CTGANs per Category** ⭐ **PRAGMATIC APPROACH**
- Train separate CTGAN for each category:
  - Motor_CTGAN (3 machines)
  - Pump_CTGAN (3 machines)
  - Fan_CTGAN (2 machines)
  - Compressor_CTGAN (2 machines)
  - Multi_CTGAN (11 other machines)
- Simpler to implement and debug
- Natural parallelization
- Easier to tune per category

---

## Recommendation Matrix

| Approach | Complexity | Performance | Flexibility | Implementation Effort |
|----------|------------|-------------|-------------|----------------------|
| **Pure AC-GAN** | Medium | Good | Low | Medium |
| **HC-GAN (Hierarchical cGAN)** | High | Excellent | High | High |
| **CTGAN + Hierarchical** | High | Excellent | High | High |
| **CTGAN + Aux Classifier** | Medium | Very Good | Medium | Medium |
| **Category-Specific CTGANs** | Low | Very Good | Medium | **Low** ⭐ |

---

## My Recommendation: **Option 3C - Category-Specific CTGANs**

### Why This is Best for Your Project:

#### ✅ Advantages
1. **Pragmatic & Proven:**
   - CTGAN is already validated for tabular data
   - We know it works from Phase 1
   - Less risk of implementation issues

2. **Natural Segmentation:**
   - Motors behave differently than pumps
   - Separate GANs capture category-specific physics
   - Each GAN specializes in its domain

3. **Easier Development:**
   - Can implement one at a time
   - Debug and tune independently
   - Parallelize training across categories

4. **Better Performance:**
   - Each GAN learns category-specific patterns
   - Motor GAN doesn't waste capacity on pump features
   - Cleaner separation of concerns

5. **Scalability:**
   - Easy to add new machines to existing category
   - Easy to add new categories
   - Can update one GAN without retraining all

6. **Resource Efficient:**
   - Smaller models per category
   - Faster training per model
   - Can train in parallel if you have GPUs

#### Implementation Plan:
```python
# 5 Category-Specific GANs:
1. Motor_GAN: 
   - 3 machines (Siemens 5.5kW, ABB 45kW, WEG 200kW)
   - Conditions: machine_model, failure_mode, load%, age
   
2. Pump_GAN:
   - 3 machines (Grundfos, Flowserve, KSB)
   - Conditions: machine_model, failure_mode, flow_rate, pressure
   
3. Fan_GAN:
   - 2 machines (ebm-papst, Howden)
   - Conditions: machine_model, failure_mode, speed, pressure
   
4. Compressor_GAN:
   - 2 machines (Atlas Copco, Ingersoll Rand)
   - Conditions: machine_model, failure_mode, pressure, load%
   
5. Multi_GAN:
   - 11 machines (CNC, hydraulic, conveyors, robots, transformer, cooling tower, turbofan)
   - Conditions: machine_model, machine_category, failure_mode, context
```

---

## Alternative: If You Want More Sophistication

**CTGAN + Hierarchical Conditioning** for a unified model:

```python
# Single GAN with multi-level conditioning
Generator inputs:
  - noise_vector: [100]
  - category_embedding: [16]  # motor=0, pump=1, fan=2...
  - machine_embedding: [32]   # specific machine ID
  - failure_embedding: [16]   # failure mode
  - context_vector: [10]      # load%, temp, humidity, age...
  
Total input: 100 + 16 + 32 + 16 + 10 = 174 dimensions
```

**Benefits:**
- One model to maintain
- Can learn cross-category patterns
- More elegant architecture

**Drawbacks:**
- More complex to implement
- Harder to debug
- Longer training time
- More hyperparameters

---

## My Final Recommendation: 🎯

### **Start with Category-Specific CTGANs (Option 3C)**

**Reason:** 
- Fastest path to production
- Lowest risk
- Proven architecture (CTGAN)
- Easy to debug and tune
- Can always upgrade to unified model later

**If you want more sophistication later:**
- Can merge successful category GANs into unified hierarchical model
- Can add auxiliary classifiers to improve performance
- Can experiment with AC-GAN or HC-GAN approaches

### Next Steps (Phase 3.1):

1. **Design Motor_GAN first** (prototype)
   - Use 3 motor profiles
   - Test conditioning on machine_model + failure_mode + load%
   - Validate outputs against motor profiles
   
2. **If Motor_GAN works well:**
   - Replicate architecture for Pump_GAN, Fan_GAN, Compressor_GAN
   - Implement Multi_GAN for remaining 11 machines
   
3. **If you need unified model:**
   - Merge insights from category GANs
   - Implement CTGAN + Hierarchical Conditioning

---

## Decision Point

**Question for you:** 

Do you want to:

**A. Go pragmatic** → Category-Specific CTGANs (5 models, faster, proven) ⭐ **RECOMMENDED**

**B. Go sophisticated** → Single CTGAN with Hierarchical Conditioning (1 model, more complex, more elegant)

**C. Go academic** → Pure AC-GAN or HC-GAN (research approach, more novel, higher risk)

Let me know your choice and I'll start implementing Phase 3.1 accordingly! 🚀
