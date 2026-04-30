# RGSM: Relation Graph Symmetry Measure

**Evaluating Relation-Invariant Knowledge Graph Foundation Models**

[![Paper](https://img.shields.io/badge/Paper-Under%20Review-lightgrey)](https://github.com/omeryt12/RGSM)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

RGSM is a graph-model-dependent metric that quantifies how difficult a knowledge graph is for a given relation-invariant Knowledge Graph Foundation Model (KGFM). It measures how many relations collapse to indistinguishable representations under a given architecture, by computing relational Weisfeiler-Leman (rWL) colorings on the model's lifted relation graph.

---

## Repository Structure

```
rgsm/
├── build_relation_graphs.py   # LIFT procedures for ULTRA, TRIX, and MOTIF
├── compute_rgsm.py            # rWL coloring and RGSM score computation
├── datasets.py                # Dataset loading utilities
└── run_all_rgsm.py            # Run RGSM across multiple datasets
```

---

## Installation

```bash
git clone https://github.com/omeryt12/RGSM.git
cd RGSM
pip install -r requirements.txt
```

---

## Usage

### Compute RGSM for a Single Dataset

```python
from compute_rgsm import compute_rgsm

score = compute_rgsm(
    kg_path="path/to/dataset",
    model="ultra"       # options: "ultra", "trix", "motif"
)
print(f"RGSM score: {score:.3f}")
```

Or from the command line:

```bash
python compute_rgsm.py --dataset path/to/dataset --model ultra
```

### Compute RGSM Across Multiple Datasets

```bash
python run_all_rgsm.py --model ultra
```

To run for all three supported models:

```bash
for model in ultra trix motif; do
    python run_all_rgsm.py --model $model
done
```

Results are saved as a CSV with one row per dataset containing the RGSM score and computation time.

---

## Supported Models

| Model | Relation Graph Type | rWL Variant Used |
|-------|-------------------|-------------|
| ULTRA | Heterogeneous (4 binary edge types) | rWL1 |
| TRIX  | Weighted multi-relational | wrWL1 |
| MOTIF | Relational hypergraph | hrWL1 |

---

## Citation

Citation will be added upon publication.
