# TrustWave

**TrustWave** is a social network analytics and recommender systems pipeline built on the **Epinions** trust and ratings dataset. It brings together trust-aware recommendation, information diffusion modeling, influence maximization, and group consensus strategies in a single reproducible Python framework.

---

## 1. About TrustWave

Online rating matrices are typically sparse, making accurate personalization difficult from interaction data alone. **TrustWave** addresses this by coupling user-item rating histories with directed social trust relationships to improve recommendations and analyze how information spreads through a network:

- **Trust-Aware Recommendation:** Compares popularity/user/item baselines, User-Based Collaborative Filtering, and SGD Matrix Factorization against a trust-blended recommender (`trust_aware.py`) and multi-strategy Group Recommendation (`Average Satisfaction`, `Least Misery`, `Most Pleasure`).
- **Network & Topology Analysis:** Builds a directed trust graph (`DiGraph`) and computes structural properties such as degree distributions, connected components, clustering, and reciprocity.
- **Information Diffusion:** Simulates viral spread and epidemic dynamics using **Independent Cascade (IC)** and **SIR** models with Monte Carlo estimation.
- **Influence Maximization:** Benchmarks **Submodular Greedy**, **Degree Centrality**, and **Random** seed selection across varying seed budgets.

### Dataset Summary (Epinions)
- **Ratings Interaction Matrix:** 664,824 user-item ratings across 40,163 unique users and 139,738 items (99.988% sparsity).
- **Social Trust Network:** 487,183 directed trust edges across 49,288 nodes with 43.52% reciprocity.

---

## 2. Project Structure & Architecture

```text
project/
├── configs/default.yaml          # Central hyperparameters, dataset paths, and seeds
├── scripts/run_all.py            # End-to-end experiment runner
├── src/
│   ├── data/                     # Loading, validation, preprocessing, and splits
│   ├── network/                  # Directed graph construction and topology metrics
│   ├── recommendation/           # Baselines, User-CF, MF (SGD), Trust-Aware, Group Rec, Evaluation
│   ├── diffusion/                # Independent Cascade (IC) and SIR models
│   ├── influence/                # Seed selection (Greedy, Degree, Random)
│   └── utils/                    # Reproducibility, logging, and plotting helpers
└── results/
    ├── tables/                   # Saved JSON benchmark outputs
    ├── figures/                  # Generated PNG visualizations
    └── logs/                     # Execution logs
```

---

## 3. Environment Setup & Installation

### Requirements
- Operating System: Windows 11 / Windows 10 / Linux / macOS
- RAM: Approximately 8 GB
- Python Version: Python 3.10 to 3.14

### Installation
```bash
# Navigate to the project root
cd project

# Install all dependencies
pip install -r requirements.txt
```

---

## 4. Running the Master End-to-End Pipeline

To execute the entire research pipeline (data audit, preprocessing, splitting, model training, diffusion benchmarks, influence maximization, and group recommendation):

```bash
python scripts/run_all.py
```
Results will be permanently saved to:
- Benchmark Tables: `results/tables/*.json`
- Scientific Figures: `results/figures/*.png`
- Execution Transcripts: `results/logs/*.log`

---

## 5. Hardware Optimizations & Troubleshooting

- **Memory Efficiency (~8 GB RAM):**
  - Directed graphs are stored in NetworkX `DiGraph` structures using native integers (~185 MB).
  - Spring-layout visualizations render degree-bounded subgraphs (top 50 nodes) rather than the 49k node network.
  - Greedy seed selection employs candidate pruning (sampling top 500 out-degree nodes) to ensure fast convergence without heap exhaustion.
- **Windows Console Encoding:**
  - Standard UTF-8 reconfiguration has been added to scripts to prevent `cp1252` charmap encoding errors on Windows PowerShell.
