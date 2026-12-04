# polymerized-lqg-matter-transporter

A concept-level simulation of a "matter transport" configuration built from polymer-corrected loop-quantum-gravity field models. It includes a configuration class for a multi-field transporter model, a junction-condition calculator, validation and demonstration scripts, and a number of earlier exploratory scripts.

**Status: concept and simulation code. Matter transport has not been demonstrated, and nothing in this repo describes a working device.** The energy and field-strength figures are outputs of the author's models under assumed parameters. The "zero exotic energy" and "FTL compatibility" statements in earlier text are assumptions built into the model, not results. Crew-safety, medical and "time travel" framings in the repo's scripts and older docs are illustrations of the concept and have no validation behind them.

## What is here

| Area | Location | Notes |
|---|---|---|
| Transporter model | `enhanced_stargate_transporter.py` | `EnhancedStargateTransporter` and `TransporterConfiguration` |
| Field and control models | `src/` | Field configuration, optimisation and junction-condition code |
| Validation | `validate_framework.py`, `validate_*.py`, `*_validation_results.json` | Consistency checks and saved results |
| Demonstrations | `demonstrate_*.py`, `time_travel_demo.py`, `examples/` | Illustrative scripts; several are concept demos |
| Energy-reduction scripts | `UQ_VALIDATION_4_PHASE_ENERGY_REDUCTION.py`, `balanced_feasibility_final.py`, `conservative_recalibration_framework.py` | Model calculations with assumed inputs |
| Docs | `docs/` | Design notes and status reports |

## Setup

```bash
pip install -r requirements_prototype.txt
```

The requirements file lists several optional packages. The core scripts need `numpy`, and some need `scipy` and `sympy`.

## Running

```bash
python validate_framework.py
python demonstrate_enhanced_transporter.py
```

Many other scripts in the top-level folder are exploratory and have not been tested as a set. Read a script before running it.

## Limitations

- The configurations, field strengths and energy figures are model inputs and outputs. They are not measurements.
- Junction conditions and energy-condition checks are only as good as the stress-energy model they are applied to.
- The repo has no hardware interface. Nothing here controls real equipment.
- Safety and human-use aspects are not assessed. Any experimental work would need institutional review and regulatory approval.

## Licence

This repository has no LICENSE file, so its licence is not stated. Ask the author before reusing the code.
