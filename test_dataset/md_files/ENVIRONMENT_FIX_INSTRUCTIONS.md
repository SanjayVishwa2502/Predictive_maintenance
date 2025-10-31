# 🔧 Environment Fix Instructions

## Problem Identified
The current `.venv` is corrupted due to Python 3.14 incompatibility:
- NumPy 2.3.3 incompatible with Python 3.14
- All package metadata corrupted
- Pip broken
- Cannot install PyTorch (no Python 3.14 wheels available)

## Solution: Recreate venv with Python 3.11

### Step 1: Deactivate and Remove Old venv
```powershell
# Deactivate current venv
deactivate

# Navigate to project root
cd C:\Predictive_maintenance

# Remove corrupted venv
Remove-Item -Recurse -Force .venv
```

### Step 2: Create New venv with Python 3.11
```powershell
# Use Python 3.11 (available at: C:\Users\NAVEEN\AppData\Local\Programs\Python\Python311\python.exe)
C:\Users\NAVEEN\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv

# Activate new venv
.\.venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip
```

### Step 3: Install Core Dependencies
```powershell
# Install NumPy (compatible version)
pip install numpy==1.26.4

# Install SciPy
pip install scipy==1.11.4

# Install scikit-learn
pip install scikit-learn==1.3.2

# Install matplotlib
pip install matplotlib==3.8.2

# Install seaborn
pip install seaborn==0.13.0

# Install other requirements
pip install pandas tqdm
```

### Step 4: Install PyTorch with CUDA 12.1 Support
```powershell
# For CUDA 12.1 (compatible with your CUDA 12.8 driver)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Step 5: Verify Installation
```powershell
# Test Python version
python --version
# Expected: Python 3.11.x

# Test NumPy
python -c "import numpy as np; print(f'NumPy: {np.__version__}')"
# Expected: NumPy: 1.26.4

# Test PyTorch and CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
# Expected: PyTorch 2.x.x, CUDA Available: True, CUDA Device: NVIDIA GeForce RTX 4060 Laptop GPU

# Test SciPy
python -c "import scipy; print(f'SciPy: {scipy.__version__}')"

# Test sklearn
python -c "import sklearn; print(f'scikit-learn: {sklearn.__version__}')"

# Test matplotlib
python -c "import matplotlib; print(f'Matplotlib: {matplotlib.__version__}')"
```

### Step 6: Test Validation Modules
```powershell
# Navigate to test_dataset
cd test_dataset

# Test simplified validation (no dependencies)
python validation\test_all_validations_simple.py

# Test physics validation (requires numpy only initially)
python validation\physics_validation.py

# Test downstream validation (requires sklearn)
python validation\downstream_validation.py

# Test statistical validation (requires scipy)
python validation\statistical_validation.py

# Test report generation
python validation\generate_validation_report.py
```

---

## Quick Command Sequence (Copy-Paste)

```powershell
# 1. Deactivate and cleanup
deactivate
cd C:\Predictive_maintenance
Remove-Item -Recurse -Force .venv

# 2. Create Python 3.11 venv
C:\Users\NAVEEN\AppData\Local\Programs\Python\Python311\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install all dependencies
python -m pip install --upgrade pip
pip install numpy==1.26.4 scipy==1.11.4 scikit-learn==1.3.2 matplotlib==3.8.2 seaborn==0.13.0 pandas tqdm
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 4. Verify
python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# 5. Test validations
cd test_dataset
python validation\test_all_validations_simple.py
```

---

## Expected Results After Fix

✅ Python 3.11.x  
✅ NumPy 1.26.4  
✅ PyTorch 2.x with CUDA support  
✅ All validation modules runnable  
✅ Ready for Phase 4.1 training  

---

## Alternative: Use System Python 3.11 Directly

If you prefer not to use venv:

```powershell
# Deactivate venv
deactivate

# Use system Python 3.11 directly
cd C:\Predictive_maintenance\test_dataset

# Install packages to user directory
C:\Users\NAVEEN\AppData\Local\Programs\Python\Python311\python.exe -m pip install --user numpy scipy scikit-learn matplotlib seaborn torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Run with system Python
C:\Users\NAVEEN\AppData\Local\Programs\Python\Python311\python.exe validation\test_all_validations_simple.py
```

---

## Current Status

- ❌ Python 3.14 venv (corrupted, incompatible)
- ✅ Python 3.11 available on system
- ✅ All validation code implemented (3,100+ lines)
- ✅ All training infrastructure ready
- ⏳ Waiting for environment fix to proceed

**Next Action**: Execute Step 1-6 above to fix environment, then proceed to Phase 4.1 training.
