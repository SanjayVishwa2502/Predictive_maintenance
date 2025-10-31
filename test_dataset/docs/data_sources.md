# Data Sources Registry
**Phase 1.2 Deliverable**

This document tracks all data sources used to create machine profiles for synthetic data generation.

---

## Manufacturer Documentation

### Motors

| Manufacturer | Model Series | Documentation Type | URL/Reference | Access Date | Status |
|--------------|--------------|-------------------|---------------|-------------|--------|
| Siemens | 1LA7 (Low Voltage) | Technical Datasheet | https://mall.industry.siemens.com | 2025-10-29 | ✅ Available |
| ABB | M3BP | Product Guide | https://new.abb.com/motors-generators | - | 🔲 To collect |
| WEG | W22 | Technical Catalog | https://www.weg.net | - | 🔲 To collect |

### Pumps

| Manufacturer | Model Series | Documentation Type | URL/Reference | Access Date | Status |
|--------------|--------------|-------------------|---------------|-------------|--------|
| Grundfos | CR (Vertical Multistage) | Product Brochure | https://product-selection.grundfos.com | - | 🔲 To collect |
| Flowserve | ANSI B73.1 | Technical Manual | https://www.flowserve.com | - | 🔲 To collect |
| KSB | Etanorm | Operating Instructions | https://www.ksb.com | - | 🔲 To collect |

### Compressors

| Manufacturer | Model Series | Documentation Type | URL/Reference | Access Date | Status |
|--------------|--------------|-------------------|---------------|-------------|--------|
| Atlas Copco | GA (Oil-injected) | User Manual | https://www.atlascopco.com | - | 🔲 To collect |
| Ingersoll Rand | 2545 (Reciprocating) | Installation Manual | https://www.ingersollrand.com | - | 🔲 To collect |

### CNC Machines

| Manufacturer | Model | Documentation Type | URL/Reference | Access Date | Status |
|--------------|-------|-------------------|---------------|-------------|--------|
| Haas | VF-2 | Technical Specifications | https://www.haascnc.com | - | 🔲 To collect |
| DMG Mori | NLX 2500 | Machine Manual | https://www.dmgmori.com | - | 🔲 To collect |

### Industrial Robots

| Manufacturer | Model | Documentation Type | URL/Reference | Access Date | Status |
|--------------|-------|-------------------|---------------|-------------|--------|
| FANUC | M-20iA | Mechanical Unit Maintenance Manual | https://www.fanuc.com | - | 🔲 To collect |
| ABB | IRB 6700 | Product Specification | https://new.abb.com/products/robotics | - | 🔲 To collect |

---

## Industry Standards & Technical References

### Vibration Standards

| Standard | Title | Relevance | Access Method | Status |
|----------|-------|-----------|---------------|--------|
| ISO 20816-1:2016 | Mechanical vibration - Measurement and evaluation of machine vibration - Part 1: General guidelines | Baseline vibration limits for all rotating machinery | ISO Store / Library | 🔲 To review |
| ISO 10816-1:1995 | (Superseded by ISO 20816) | Historical vibration standards | Reference only | ✅ Referenced |
| ISO 10816-3 | Vibration of industrial machines - Part 3: Industrial machines with nominal power above 15 kW | Specific to motors/generators | Library | 🔲 To review |

### Bearing Calculations

| Source | Title | Relevance | URL | Status |
|--------|-------|-----------|-----|--------|
| SKF | Bearing frequency calculations | BPFO, BPFI, BSF, FTF formulas | https://www.skf.com | ✅ Available |
| Timken | Bearing Engineering Manual | Bearing life calculations, failure modes | https://www.timken.com | 🔲 To collect |
| NSK | Bearing Technical Guide | Bearing specifications, mounting | https://www.nsk.com | 🔲 To collect |

### Electrical Standards

| Standard | Title | Relevance | Access | Status |
|----------|-------|-----------|--------|--------|
| NEMA MG 1 | Motors and Generators | Motor efficiency, current ratings | Purchase | 🔲 To acquire |
| IEEE 112 | Standard Test Procedure for Polyphase Induction Motors and Generators | Testing methods | IEEE Xplore | 🔲 To review |
| IEC 60034-30-1 | Efficiency classes of line operated AC motors | IE1, IE2, IE3, IE4 ratings | IEC Store | 🔲 To review |

---

## Open Industrial Datasets

### ⭐ Fleet-Level Datasets (PRIMARY SOURCES)

| Dataset | Source | Machines | Features | Size | Download URL | Status | Priority |
|---------|--------|----------|----------|------|--------------|--------|----------|
| **NASA C-MAPSS FD001** | NASA PCoE | 100 engines | 26 (21 sensors + 3 settings) | ~5 MB | https://data.nasa.gov/dataset/CMAPSS-Jet-Engine-Simulated-Data | ⭐ **TO DOWNLOAD** | **HIGHEST** |
| **NASA C-MAPSS FD002** | NASA PCoE | 260 engines | 26 | ~13 MB | Same as above | ⭐ **TO DOWNLOAD** | **HIGHEST** |
| **NASA C-MAPSS FD003** | NASA PCoE | 100 engines | 26 | ~5 MB | Same as above | ⭐ **TO DOWNLOAD** | **HIGHEST** |
| **NASA C-MAPSS FD004** | NASA PCoE | 248 engines | 26 | ~12 MB | Same as above | ⭐ **TO DOWNLOAD** | **HIGHEST** |
| **AI4I 2020 PdM** | UCI ML Repo | 10,000 samples | 14 (6 operational + 8 labels) | ~500 KB | https://archive.ics.uci.edu/dataset/601 | ⭐ **TO DOWNLOAD** | **HIGHEST** |
| **SCANIA Component X** | SCANIA AB / arXiv | 5,000+ trucks | 107 | TBD | https://arxiv.org/abs/2401.15199 | 🔲 To locate | High |
| **SCANIA APS Failure** | UCI ML Repo | 60,000 events | 170 | ~5 MB | https://archive.ics.uci.edu/dataset/421 | 🔲 To download | Medium |

**NASA C-MAPSS Details**:
- **Type**: Simulated turbofan engine run-to-failure data
- **21 Sensors**: T2, T24, T30, T50 (temps), P2, P15, P30, Ps30 (pressures), Nf, Nc (speeds), epr, phi, NRf, NRc, BPR, farB, htBleed, Nf_dmd, PCNfR_dmd, W31, W32
- **3 Operating Settings**: Altitude, Mach number, Throttle resolver angle
- **Labels**: Complete RUL (Remaining Useful Life) for every cycle
- **Fault Modes**: HPC degradation (FD001/FD002), HPC + Fan degradation (FD003/FD004)
- **Use Case**: Primary training data for turbomachinery profiles (turbofan engines, compressors, fans)

**AI4I 2020 Details**:
- **Type**: Synthetic milling machine with transparent physics
- **Features**: Air temp, Process temp, Rotational speed, Torque, Tool wear, Product type
- **5 Failure Modes**: TWF (tool wear), HDF (heat dissipation), PWF (power), OSF (overstrain), RNF (random)
- **Explicit Rules**: Each failure mode has documented mathematical trigger condition
- **Use Case**: CNC machine profile creation (Haas VF-2, DMG Mori NLX) + XAI validation

### Bearing Datasets

| Dataset | Source | Description | Size | Download URL | Status |
|---------|--------|-------------|------|--------------|--------|
| CWRU Bearing Data | Case Western Reserve University | Bearing fault data with vibration signals | ~300 MB | https://engineering.case.edu/bearingdatacenter | 🔲 To download |
| IMS Bearing Dataset | NASA IMS Center | Run-to-failure bearing data | ~2 GB | https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository | 🔲 To download |
| FEMTO Bearing | IEEE PHM 2012 Challenge | Bearing degradation data | ~500 MB | https://github.com/wkzs111/phm-ieee-2012-data-challenge-dataset | 🔲 To download |
| MFPT Bearing | Machinery Failure Prevention Technology | Baseline and fault data | ~100 MB | https://www.mfpt.org/fault-data-sets/ | 🔲 To download |

### Manufacturing Datasets (Production Line - Lower Priority)

| Dataset | Source | Description | Size | Status | Use Case |
|---------|--------|-------------|------|--------|----------|
| SECOM | UCI ML Repo | Semiconductor wafer data (1,567 wafers, 590 features) | ~2 MB | 🔲 To download | Process anomaly detection reference |
| Bosch Production Line | Kaggle | Part-level tracking (1.1M+ parts, 3,000+ features) | Very Large | 🔲 Optional | Production quality modeling reference |

---

## Research Papers & Case Studies

### Bearing Fault Detection

| Title | Authors | Year | Journal/Conference | Key Contribution | PDF Available |
|-------|---------|------|-------------------|------------------|---------------|
| Rolling element bearing diagnostics using envelope analysis | McFadden & Smith | 1984 | Shock and Vibration | Foundation of envelope analysis | 🔲 To locate |
| Bearing fault diagnosis using FFT | Various | Recent | IEEE conferences | Modern techniques | 🔲 To collect |

### Motor Fault Detection

| Title | Authors | Year | Focus | Status |
|-------|---------|------|-------|--------|
| Motor Current Signature Analysis | Benbouzid | 2000 | Broken rotor bars, MCSA | 🔲 To collect |

---

## Vendor Sample Data

### Predictive Maintenance Software Vendors

| Vendor | Product | Sample Data Available | Format | Access Method | Status |
|--------|---------|----------------------|--------|---------------|--------|
| SKF | @ptitude Analyst | Demo datasets | Proprietary | Trial license | 🔲 To request |
| Emerson | AMS Suite | Sample machine data | CSV/Proprietary | Contact sales | 🔲 To request |
| Baker Hughes (Bently Nevada) | ADRE | Vibration samples | Proprietary | Product demo | 🔲 To request |
| Fluke | Vibration analyzers | Sample data files | CSV | Website download | 🔲 To check |

---

## Data Collection Plan

### 🎯 Priority 1 (Week 1) - **CRITICAL DATASETS**
- [x] Create this registry
- [x] Extract dataset information from technical survey
- [ ] **⭐ Download NASA C-MAPSS** (all 4 sub-datasets: FD001-FD004) - ~35 MB total
  - Parse into unified schema format
  - Extract sensor baseline statistics (first 50 cycles per engine)
  - Calculate degradation patterns (last 50 cycles before failure)
- [ ] **⭐ Download AI4I 2020 PdM** - ~500 KB
  - Extract failure mode rules
  - Calculate operational parameter distributions
  - Document tool wear progression rates
- [ ] Download CWRU bearing dataset (300 MB)
- [ ] Collect Siemens 1LA7 datasheet
- [ ] Collect SKF bearing specifications for 6207 and 6208

### Priority 2 (Week 2) - **MACHINE PROFILES**
- [ ] **Parse C-MAPSS data** into machine profiles
  - Create turbofan engine profile template
  - Extract 21 sensor baseline ranges
  - Document 6 operating condition profiles
  - Map HPC/Fan degradation signatures
- [ ] **Parse AI4I data** into CNC machine profiles
  - Create milling machine profile template
  - Document 5 failure mode trigger conditions
  - Extract load-temperature relationships
- [ ] Collect all motor manufacturer datasheets (ABB M3BP, WEG W22)
- [ ] Collect pump specifications (Grundfos CR3, Flowserve, KSB)
- [ ] Download IMS bearing data (2 GB)
- [ ] Review ISO 20816 standard (library)

### Priority 3 (Week 3) - **VALIDATION & EXPANSION**
- [ ] **Validate synthetic data** against C-MAPSS
  - Generate 1,000 samples from turbofan profiles
  - Compare statistical distributions (KS test, Jensen-Shannon divergence)
  - Adjust profile ranges for better match
- [ ] **Cross-reference** with manufacturer datasheets
  - Verify C-MAPSS temperature ranges against real turbofan specs
  - Validate AI4I power calculations against CNC machine ratings
- [ ] Collect CNC machine specs (Haas VF-2, DMG Mori NLX)
- [ ] Collect robot specifications (FANUC M-20iA, ABB IRB 6700)
- [ ] Download FEMTO bearing dataset (500 MB)
- [ ] Request vendor sample data
- [ ] Collect research papers on bearing fault detection

---

## Notes

- Focus on publicly available data first
- Purchase standards only if library access unavailable
- For proprietary vendor data, use for validation not distribution
- Document all licensing restrictions
- Prioritize data that includes both normal and fault conditions

---

**Last Updated:** October 29, 2025  
**Next Review:** Phase 1.2 completion
