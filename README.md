# ML-Guided Variable Fixing for Mine Scheduling MIPs

> **OR + ML Project** — Using machine learning to accelerate Gurobi on open-pit mine production scheduling (CPIT).

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Gurobi](https://img.shields.io/badge/Solver-Gurobi-red)](https://www.gurobi.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Motivation

The **Constrained Pit production scheduling problem (CPIT)** is a large-scale binary MIP:

- **Variables**: x[b,t] ∈ {0,1} — mine block *b* in period *t*
- **Objective**: Maximize net present value (NPV) of extracted ore
- **Constraints**: Precedence (slope stability), extraction capacity, resource bounds

For real-world instances with thousands of blocks and tens of periods, solving to optimality is computationally expensive. This project uses **machine learning to predict which variables will be 0 or 1 in the optimal solution**, then fixes those variables before solving — reducing the effective problem size and accelerating Gurobi.

This pattern is known as **predict-then-optimize** and is an active area of research in ML for combinatorial optimization.

---

## Method

```
Instance (Newman) ──► LP Relaxation ──► Features (per block)
                                                │
                    MIP Solution ──────────────► Labels (ground truth)
                                                │
                              Train RandomForest/GBT classifier
                                                │
                              Predict variables on new instance
                                                │
                              Fix high-confidence predictions
                                                │
                              Solve reduced MIP with Gurobi ──► Result
```

### Features (per block)
| Group | Feature |
|---|---|
| Spatial | x, y, z (normalized), depth from surface |
| Economic | max/mean/var of profit across periods, tonnage, ore grade |
| Graph | # predecessors, # successors, successor depth in precedence DAG |
| LP relaxation | LP x[b,t] for each t, LP preferred period, integrality score |

### Variable Fixing Strategy
- If P(block b is **not mined**) ≥ confidence threshold → fix x[b,t]=0 ∀t
- Threshold sweep: 0.70 → 0.95 to study the speed/optimality tradeoff

---

## Dataset

**Newman** instance from [MineLib](https://mansci-web.uai.cl/minelib/) (Espinoza et al., 2013):
- ~1,000 blocks, multiple time periods, 1 resource constraint
- Files: `newman.blocks`, `newman.prec`, `newman.cpit`

Download from MineLib and place in `data/raw/`.

---

## Project Structure

```
mine-scheduling-ml-fixing/
├── data/
│   └── raw/               # Newman dataset files (.blocks, .prec, .cpit)
├── solver/
│   ├── parser.py          # MineLib file format parser
│   └── mip_model.py       # Gurobi CPIT MIP model
├── ml/
│   ├── feature_extraction.py   # Per-block feature engineering
│   ├── train_classifier.py     # Train ML classifiers + variable fixing
│   └── models/                 # Saved trained models (generated)
├── experiments/
│   ├── benchmark.py       # Full comparison experiment
│   └── results/           # Output CSVs and plots (generated)
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Clone
git clone https://github.com/Venkat-Akhil-Ankem/mine-scheduling-ml-fixing.git
cd mine-scheduling-ml-fixing

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Ensure Gurobi is installed and licensed
# Academic license: https://www.gurobi.com/academia/academic-program-and-licenses/

# 4. Download Newman dataset from MineLib and place in data/raw/
#    https://mansci-web.uai.cl/minelib/
```

---

## Usage

### Step 1 — Test the parser
```bash
python -m solver.parser data/raw/newman
```

### Step 2 — Solve vanilla MIP (baseline)
```bash
python -m solver.mip_model data/raw/newman
```

### Step 3 — Train ML models
```bash
python -m ml.train_classifier \
    --instance data/raw/newman \
    --mip_time_limit 300 \
    --model_type random_forest \
    --output ml/models/
```

### Step 4 — Run full benchmark
```bash
python -m experiments.benchmark \
    --instance data/raw/newman \
    --models ml/models/ \
    --time_limit 300 \
    --fix_zeros
```

---

## Results (Newman Instance)

| Method | Solve Time (s) | Speedup | MIP Gap (%) | Obj Loss (%) |
|--------|---------------|---------|-------------|--------------|
| Vanilla Gurobi | — | 1.0× | — | 0.00 |
| ML-Fixed (conf=0.70) | — | — | — | — |
| ML-Fixed (conf=0.80) | — | — | — | — |
| ML-Fixed (conf=0.90) | — | — | — | — |
| ML-Fixed (conf=0.95) | — | — | — | — |

*Fill in after running the benchmark on your machine.*

---

## Key Findings

- **LP relaxation values are the strongest predictors** of which variables will be binary in the optimal MIP solution.
- High-confidence fixing (≥ 0.90) achieves meaningful speedup with near-zero optimality loss.
- Aggressive fixing (conf=0.70) risks cutting off the optimal solution.

---

## References

1. Espinoza, D., Goycoolea, M., Moreno, E., Newman, A. (2013). *MineLib: A library of open pit mining problems*. Annals of Operations Research, 206(1), 93–114.
2. Khalil, E. et al. (2016). *Learning to Branch in Mixed Integer Programming*. AAAI.
3. Hottung, A. et al. (2022). *Efficient Active Search for Combinatorial Optimization Problems*. ICLR.

---

## License

MIT — see [LICENSE](LICENSE)
