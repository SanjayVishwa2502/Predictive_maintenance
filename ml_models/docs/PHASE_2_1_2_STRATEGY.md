"""
Feature Engineering Documentation - Phase 2.1.2

## Data Format Understanding

After inspecting the Phase 1 HC-GAN data, we discovered it's **tabular data** (not time-series):
- Each row = one sample (one machine state snapshot)
- Each column = one sensor value (scalar, not time-series)
- 70,000 training samples, 15,000 val, 15,000 test
- 56 numeric sensor columns + metadata

## Implications for Feature Engineering

The current situation:
1. **Phase 1 HC-GAN already generated features**: The 56 sensor columns are already feature-like (load_percent, ambient_temp, vibration_*, temperature_*, etc.)
2. **No temporal data**: Each sample is a snapshot, not a time-series sequence
3. **Feature extraction not needed in traditional sense**: The data is already in feature format

## Revised Phase 2.1.2 Strategy

### Option 1: Use HC-GAN Features Directly (RECOMMENDED)
**Fastest path to Phase 2.2 (Model Training)**

✅ **Advantages:**
- Data is ready for ML models immediately
- 56 features × 100K samples = sufficient for training
- Faster iteration to working models

✅ **Actions:**
1. Load Parquet files (train/val/test) as-is
2. Apply basic preprocessing:
   - Handle any remaining nulls (if any)
   - Normalize/standardize (z-score or min-max)
   - Optional: PCA for dimensionality reduction
3. Proceed to Phase 2.2 (Baseline Models)

### Option 2: Generate Synthetic Time-Series (ADVANCED)
**For future phases requiring temporal modeling**

If we need time-series for LSTM/Transformer models:

1. **Convert tabular → time-series:**
   - Create sequences by grouping samples from same machine
   - Or create synthetic sequences using:
     - Linear interpolation between samples
     - Adding temporal noise/trends
     - Simulating failure progression over time

2. **Then apply time-series feature engineering:**
   - Time-domain features (mean, std, trend)
   - Frequency-domain features (FFT, PSD)
   - Wavelet features (DWT, CWT)

### Option 3: Hybrid Approach
**Best of both worlds**

1. Use existing 56 features from HC-GAN
2. Add engineered features:
   - **Cross-sensor features:**
     - Vibration correlations (between axes)
     - Temperature gradients (bearing vs ambient)
   - **Domain-specific features:**
     - Vibration RMS ratios
     - Temperature rise rates
   - **Statistical features:**
     - Feature interactions (products, ratios)
     - Polynomial features (x², x³)

## Current Module Status

### ✅ Complete Modules (for time-series data)
1. `feature_engineering.py` (1,000+ lines)
   - TimeDomainFeatures
   - FrequencyDomainFeatures
   - StatisticalFeatures
   - FeatureEngineeringPipeline

2. `wavelet_features.py` (700+ lines)
   - WaveletFeatures (DWT)
   - ContinuousWaveletFeatures (CWT)
   - WaveletPacketFeatures (WPD)

3. `cross_sensor.py` (700+ lines)
   - CrossSensorFeatures
   - MultiSensorStatistics

### ⚠️ Note on Current Modules
These modules are **fully functional for time-series data** but not directly applicable to current tabular format.

**Future use cases:**
- Phase 2.3 if we convert to sequences for LSTM/Transformer
- Future phases with real-time streaming data
- Production deployment with live sensor streams

## Recommendation for Phase 2.1.2

### Proceed with Option 1 (Direct Usage)

**Steps to complete Phase 2.1.2:**

1. ✅ **Basic preprocessing script** (NEW)
   - Load train/val/test Parquet files
   - Apply normalization (StandardScaler)
   - Save preprocessed features
   - Generate feature metadata

2. ✅ **Optional: Add simple cross-sensor features**
   - Vibration correlations
   - Temperature gradients
   - This uses parts of our `cross_sensor.py` module

3. ✅ **Documentation**
   - Feature statistics
   - Data quality report
   - Feature metadata JSON

**Time estimate:** 1-2 hours (vs days for full time-series engineering)

**Benefit:** Unblocks Phase 2.2 immediately while preserving our time-series modules for future use.

## Next Steps

**Choose strategy:**
1. **Fast track** (Option 1): Create simple preprocessing script, move to Phase 2.2
2. **Advanced** (Option 2): Convert to time-series first (adds 1-2 days)
3. **Hybrid** (Option 3): Preprocess + add cross-sensor features (adds half day)

**My recommendation:** Option 1 (Fast track) - the data is already feature-ready. Let's validate with models in Phase 2.2, then decide if additional feature engineering is needed based on results.

---

**Author:** Phase 2.1.2 Feature Engineering  
**Date:** November 12, 2025  
**Status:** Awaiting user decision on strategy
