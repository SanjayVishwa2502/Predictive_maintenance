# Machine Catalog - 20 Target Industrial Machines
**Phase 1.1 Deliverable**

This catalog defines the 20 specific industrial machines we will profile for machine-specific synthetic data generation.

---

## Selection Criteria

✅ **Diverse equipment types** - Cover major industrial asset classes  
✅ **Real commercial models** - Actual machines from major manufacturers  
✅ **Publicly available specs** - Datasheets and documentation accessible  
✅ **Common in industry** - Widely deployed, high failure impact  
✅ **Range of sizes** - Small, medium, large per category  

---

# ROTATING EQUIPMENT (10 machines)

## 1. MOTORS (3 machines)

### Motor #1: Siemens 1LA7 113-4AA60 (Small)
- **Machine ID:** `MOTOR_SIEMENS_1LA7_001`
- **Power:** 5.5 kW / 7.5 HP
- **Speed:** 1500 RPM (4-pole, 50 Hz)
- **Voltage:** 400V
- **Frame:** IEC 132M
- **Weight:** 95 kg
- **Bearings:** DE: 6208-2Z, NDE: 6207-2Z
- **Application:** General purpose, conveyors, pumps
- **Availability:** ✅ Datasheet available
- **Profile Status:** 🔄 Template created

### Motor #2: ABB M3BP 180L 4 (Medium)
- **Machine ID:** `MOTOR_ABB_M3BP_002`
- **Power:** 45 kW / 60 HP
- **Speed:** 1485 RPM (4-pole, 50 Hz)
- **Voltage:** 400V
- **Frame:** IEC 180L
- **Weight:** 280 kg
- **Efficiency:** IE3 (92.7%)
- **Application:** Pumps, fans, compressors
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

### Motor #3: WEG W22 315S/M 6 (Large)
- **Machine ID:** `MOTOR_WEG_W22_003`
- **Power:** 200 kW / 268 HP
- **Speed:** 990 RPM (6-pole, 50 Hz)
- **Voltage:** 400V
- **Frame:** IEC 315
- **Weight:** 1250 kg
- **Efficiency:** IE3 Premium (95.4%)
- **Application:** Large pumps, mills, crushers
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

## 2. PUMPS (3 machines)

### Pump #1: Grundfos CR 3-8 (Small Vertical Multistage)
- **Machine ID:** `PUMP_GRUNDFOS_CR3_004`
- **Type:** Centrifugal, vertical multistage
- **Power:** 2.2 kW / 3 HP
- **Flow:** 3 m³/h
- **Head:** 80 m
- **Speed:** 2900 RPM
- **Stages:** 8
- **Motor:** Built-in 3-phase
- **Application:** Water supply, HVAC, industrial process
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

### Pump #2: Flowserve ANSI B73.1 3x2-13 (Medium End-Suction)
- **Machine ID:** `PUMP_FLOWSERVE_ANSI_005`
- **Type:** Centrifugal, end-suction
- **Power:** 18.5 kW / 25 HP
- **Flow:** 500 GPM (113 m³/h)
- **Head:** 100 ft (30 m)
- **Speed:** 1750 RPM
- **Impeller:** 13" diameter
- **Application:** Chemical, petrochemical, general industry
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

### Pump #3: KSB Etanorm 200-400 (Large Horizontal Split-Case)
- **Machine ID:** `PUMP_KSB_ETANORM_006`
- **Type:** Centrifugal, horizontal split-case
- **Power:** 110 kW / 150 HP
- **Flow:** 1000 m³/h
- **Head:** 60 m
- **Speed:** 1480 RPM
- **Application:** Water supply, power generation, irrigation
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

## 3. FANS & BLOWERS (2 machines)

### Fan #1: ebm-papst A3G710-AV38-52 (Axial Fan)
- **Machine ID:** `FAN_EBM_A3G710_007`
- **Type:** Axial fan, external rotor motor
- **Power:** 2.2 kW / 3 HP
- **Flow:** 17,500 m³/h
- **Pressure:** 650 Pa
- **Speed:** 1370 RPM
- **Diameter:** 710 mm
- **Application:** Ventilation, HVAC, cooling towers
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

### Fan #2: Howden Buffalo Centrifugal Blower (Large)
- **Machine ID:** `BLOWER_HOWDEN_BUFFALO_008`
- **Type:** Centrifugal blower, high-pressure
- **Power:** 55 kW / 75 HP
- **Flow:** 5000 CFM
- **Pressure:** 15 psi
- **Speed:** 3550 RPM
- **Application:** Pneumatic conveying, aeration, combustion air
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

## 4. COMPRESSORS (2 machines)

### Compressor #1: Atlas Copco GA 30 VSD+ (Rotary Screw)
- **Machine ID:** `COMPRESSOR_ATLASCOPCO_GA30_009`
- **Type:** Oil-injected rotary screw with VSD
- **Power:** 30 kW / 40 HP
- **Pressure:** 7.5 bar (110 psi)
- **Flow:** 5.0 m³/min (175 CFM)
- **Speed:** Variable (VSD)
- **Application:** General industrial compressed air
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

### Compressor #2: Ingersoll Rand 2545 (Reciprocating)
- **Machine ID:** `COMPRESSOR_IR_2545_010`
- **Type:** Two-stage reciprocating, air-cooled
- **Power:** 3.7 kW / 5 HP
- **Pressure:** 175 psi (12 bar)
- **Tank:** 80 gallon
- **Speed:** 720 RPM
- **Cylinders:** 2-stage (low + high pressure)
- **Application:** Auto repair, small manufacturing
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

# NON-ROTATING EQUIPMENT (10 machines)

## 5. HYDRAULIC SYSTEMS (2 machines)

### Hydraulic Press #1: Beckwood BP-250
- **Machine ID:** `HYDRAULIC_BECKWOOD_BP250_011`
- **Type:** H-frame hydraulic press
- **Tonnage:** 250 ton (2224 kN)
- **Stroke:** 24 inches (610 mm)
- **Pump:** Vane pump, 30 HP
- **System pressure:** 2500 psi
- **Application:** Metal forming, molding, assembly
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

### Hydraulic Power Unit #2: Parker HPU-7500
- **Machine ID:** `HYDRAULIC_PARKER_HPU7500_012`
- **Type:** Industrial hydraulic power unit
- **Motor:** 37 kW / 50 HP
- **Pump:** Variable displacement piston pump
- **Flow:** 75 GPM
- **Pressure:** 3000 psi (207 bar)
- **Tank:** 200 gallon
- **Application:** Injection molding, presses, test stands
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

## 6. CNC MACHINES (2 machines)

### CNC Mill #1: Haas VF-2
- **Machine ID:** `CNC_HAAS_VF2_013`
- **Type:** Vertical machining center (3-axis)
- **Spindle power:** 22 kW / 30 HP
- **Spindle speed:** 8100 RPM (standard)
- **Spindle taper:** CAT-40
- **Table size:** 30" x 16" (762 x 406 mm)
- **Axis travel:** X=30", Y=16", Z=20"
- **Bearings:** High-speed angular contact
- **Application:** General machining, mold-making
- **Availability:** ✅ Specs available online
- **Profile Status:** 🔲 Not started

### CNC Lathe #2: DMG Mori NLX 2500
- **Machine ID:** `CNC_DMGMORI_NLX2500_014`
- **Type:** CNC turning center
- **Spindle power:** 18.5 kW / 25 HP
- **Spindle speed:** 4500 RPM
- **Chuck size:** 10" (250 mm)
- **Max turning diameter:** 430 mm
- **Max turning length:** 500 mm
- **Application:** Precision turning, shaft work
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

## 7. CONVEYORS (2 machines)

### Belt Conveyor #1: Dorner 2200 Series
- **Machine ID:** `CONVEYOR_DORNER_2200_015`
- **Type:** Modular belt conveyor
- **Belt width:** 24 inches (610 mm)
- **Length:** 10 ft (configurable)
- **Motor:** 0.55 kW / 0.75 HP
- **Speed:** 0-100 ft/min (variable)
- **Load capacity:** 50 lbs/ft
- **Application:** Manufacturing, packaging, assembly
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

### Roller Conveyor #2: Hytrol E24EZ
- **Machine ID:** `CONVEYOR_HYTROL_E24EZ_016`
- **Type:** Powered roller conveyor (24V DC)
- **Roller diameter:** 1.9" (48 mm)
- **Width:** 24 inches
- **Motor:** 24V brushless DC per zone
- **Speed:** Up to 150 ft/min
- **Application:** Distribution, warehousing, order fulfillment
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

## 8. INDUSTRIAL ROBOTS (2 machines)

### Robot #1: FANUC M-20iA
- **Machine ID:** `ROBOT_FANUC_M20IA_017`
- **Type:** 6-axis articulated robot
- **Payload:** 20 kg
- **Reach:** 1811 mm
- **Repeatability:** ±0.08 mm
- **Axes:** 6 (J1-J6)
- **Motors:** AC servo motors (all axes)
- **Gearboxes:** Harmonic drive (wrist axes)
- **Application:** Material handling, welding, assembly
- **Availability:** ✅ Maintenance manual available
- **Profile Status:** 🔲 Not started

### Robot #2: ABB IRB 6700-200/2.60
- **Machine ID:** `ROBOT_ABB_IRB6700_018`
- **Type:** 6-axis industrial robot
- **Payload:** 200 kg
- **Reach:** 2600 mm
- **Repeatability:** ±0.05 mm
- **Axes:** 6
- **Application:** Material handling, machine tending, foundry
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

## 9. TRANSFORMERS (1 machine)

### Transformer #1: Square D (Schneider Electric) 500 kVA Dry-Type
- **Machine ID:** `TRANSFORMER_SQUARED_500KVA_019`
- **Type:** Dry-type transformer
- **Rating:** 500 kVA
- **Primary voltage:** 480V
- **Secondary voltage:** 208Y/120V
- **Impedance:** 5.75%
- **Insulation class:** 220°C
- **Cooling:** AA (self-cooled)
- **Application:** Industrial power distribution
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

## 10. COOLING SYSTEMS (1 machine)

### Cooling Tower #1: BAC VTI 500-ton
- **Machine ID:** `COOLINGTOWER_BAC_VTI500_020`
- **Type:** Induced draft cooling tower
- **Capacity:** 500 ton (1760 kW)
- **Fan motor:** 15 HP (11 kW)
- **Fan diameter:** 16 ft (4.9 m)
- **Fan speed:** 200 RPM
- **Water flow:** 1500 GPM
- **Application:** HVAC, process cooling, data centers
- **Availability:** 🔲 To collect
- **Profile Status:** 🔲 Not started

---

# SUMMARY TABLE

| ID | Machine | Category | Power | Datasheet Status | Profile Status |
|----|---------|----------|-------|------------------|----------------|
| 001 | Siemens 1LA7 Motor | Motor | 5.5 kW | ✅ Available | 🔄 Template |
| 002 | ABB M3BP Motor | Motor | 45 kW | 🔲 To collect | 🔲 Not started |
| 003 | WEG W22 Motor | Motor | 200 kW | 🔲 To collect | 🔲 Not started |
| 004 | Grundfos CR3 Pump | Pump | 2.2 kW | 🔲 To collect | 🔲 Not started |
| 005 | Flowserve ANSI Pump | Pump | 18.5 kW | 🔲 To collect | 🔲 Not started |
| 006 | KSB Etanorm Pump | Pump | 110 kW | 🔲 To collect | 🔲 Not started |
| 007 | ebm-papst Fan | Fan | 2.2 kW | 🔲 To collect | 🔲 Not started |
| 008 | Howden Blower | Fan | 55 kW | 🔲 To collect | 🔲 Not started |
| 009 | Atlas Copco GA30 | Compressor | 30 kW | 🔲 To collect | 🔲 Not started |
| 010 | Ingersoll Rand 2545 | Compressor | 3.7 kW | 🔲 To collect | 🔲 Not started |
| 011 | Beckwood BP-250 | Hydraulic | 22 kW | 🔲 To collect | 🔲 Not started |
| 012 | Parker HPU-7500 | Hydraulic | 37 kW | 🔲 To collect | 🔲 Not started |
| 013 | Haas VF-2 | CNC Mill | 22 kW | ✅ Available | 🔲 Not started |
| 014 | DMG Mori NLX2500 | CNC Lathe | 18.5 kW | 🔲 To collect | 🔲 Not started |
| 015 | Dorner 2200 | Conveyor | 0.55 kW | 🔲 To collect | 🔲 Not started |
| 016 | Hytrol E24EZ | Conveyor | 24V DC | 🔲 To collect | 🔲 Not started |
| 017 | FANUC M-20iA | Robot | Servo | ✅ Manual available | 🔲 Not started |
| 018 | ABB IRB 6700 | Robot | Servo | 🔲 To collect | 🔲 Not started |
| 019 | Square D 500kVA | Transformer | 500 kVA | 🔲 To collect | 🔲 Not started |
| 020 | BAC VTI-500 | Cooling Tower | 11 kW | 🔲 To collect | 🔲 Not started |

---

# NEXT STEPS (Phase 1.2 & 1.3)

## Week 1 Actions:
- [ ] Collect Siemens 1LA7 complete datasheet
- [ ] Collect FANUC M-20iA maintenance manual
- [ ] Collect Haas VF-2 specifications
- [ ] Search for ABB M3BP motor datasheet
- [ ] Search for Grundfos CR3 pump catalog

## Week 2 Actions:
- [ ] Complete data collection for all 20 machines
- [ ] Download relevant bearing specifications
- [ ] Acquire ISO 20816 vibration standards
- [ ] Identify any available operational data

## Week 3 Actions:
- [ ] Create detailed JSON profiles for all 20 machines
- [ ] Validate profiles against collected data
- [ ] Document any gaps or assumptions

---

**Created:** October 29, 2025  
**Status:** Phase 1.1 Complete  
**Next Phase:** 1.2 - Data Source Collection
