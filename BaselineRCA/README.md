# Standalone Baseline Models

This project contains four baseline root cause analysis models extracted from the RCAEval project:
- **RCD**
- **BARO**
- **CIRCA**
- **PDiagnose**

## Structure
- `models/`: Contains the baseline algorithms.
- `utils/`: Contains the standalone helper methods and classes required for the models to run independently.
  - No external repository code structure (`RCAEval`) is required.
- `run_baselines.py`: A simple test script to ensure all models are importable.

## Dependencies
You will still need standard data science libraries such as `numpy`, `pandas`, `sklearn`, `networkx`, and `causallearn` (for causal discovery). Ensure they are available in your python environment.

To run the import test:
```bash
python run_baselines.py
```
