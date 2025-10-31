# ⚡ Quick Fix - Run This Command

## 🎯 Problem
Your validation modules can't run because Python 3.14 is incompatible with NumPy/PyTorch.

## ✅ Solution  
**Run ONE command:**

```powershell
cd C:\Predictive_maintenance
.\fix_environment.ps1
```

**Time**: ~10-15 minutes  
**Result**: Working Python 3.11 environment with all dependencies

---

## 📋 What the Script Does

1. ✅ Removes corrupted Python 3.14 venv
2. ✅ Creates new Python 3.11 venv
3. ✅ Installs NumPy 1.26.4
4. ✅ Installs SciPy, scikit-learn, matplotlib
5. ✅ Installs PyTorch with CUDA 12.1
6. ✅ Verifies everything works

---

## 🧪 After Fix - Test Everything

```powershell
cd test_dataset

# Test all validations
python validation\test_all_validations_simple.py

# Test individual modules
python validation\physics_validation.py
python validation\statistical_validation.py
python validation\downstream_validation.py

# Verify CUDA
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

**Expected**: All tests pass ✅

---

## 📖 Full Documentation

Need more details? See:
- `ENVIRONMENT_FIX_INSTRUCTIONS.md` - Step-by-step manual
- `VALIDATION_ERROR_REPORT.md` - Complete error analysis
- `VALIDATION_FIX_SUMMARY.md` - Full summary

---

## 🚀 Ready for Training

After fix, you can train:

```python
from models.trainer import HCGANTrainer
trainer.train(num_epochs=500)
```

---

**That's it! One command fixes everything.** 🎉
