# EEL 5937 Final Project: Stim + PyMatching v2 (Sparse Blossom) Memory Experiment

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Stim](https://img.shields.io/badge/QEC_Simulator-Stim-orange.svg)](https://github.com/quantumlib/Stim)
[![PyMatching v2](https://img.shields.io/badge/Decoder-PyMatching_v2_(Sparse_Blossom)-green.svg)](https://github.com/oscarhiggott/PyMatching)

**Repository:** [github.com/Aurelius1824/EEL5937_Final_Project](https://github.com/Aurelius1824/EEL5937_Final_Project)

## Overview

This repository contains a quantum error correction (QEC) memory experiment evaluating the performance, logical error suppression, and runtime complexity of **PyMatching v2 (Sparse Blossom)** paired with **Stim**. 

Building upon a baseline two-distance memory demo, this study benchmarks a rotated surface code $Z$-basis memory circuit across three code distances ($d \in \{5, 9, 17\}$) under uniform circuit-level depolarizing noise ($p = 0.20\%$). Through structured `pandas` summary tables, ordinary least squares (OLS) and power-law regression models, and scaling visualizations, this project validates the core empirical claims of Higgott & Gidney's *Sparse Blossom* algorithm—demonstrating that while total decoding time scales roughly cubically with code distance ($O(d^3)$) due to 3D space-time graph expansion, it scales **linearly with the detector graph size ($O(N_{\text{det}})$)** below the surface code threshold.

---

## Experimental Setup

### Software & Environment
* **Primary Notebook:** `FINAL_V2.ipynb` (derived from `demo_sparse_blossom.py`)
* **Language & Runtime:** Python 3.12.2 (`.venv` on Windows)
* **Hardware:** Lenovo Slim 7 Pro X (AMD Ryzen 7 6800HS Creator Edition)
* **Dependencies:**
  * `stim` — Stabilizer circuit construction, Pauli-frame simulation, and Detector Error Model (DEM) extraction.
  * `pymatching` — PyMatching v2 C++ Sparse Blossom Minimum-Weight Perfect Matching (MWPM) decoder.
  * `numpy` — Vectorized logical failure evaluation and polynomial/power-law regression fits.
  * `pandas` — Structured data caching (`df_raw`) and formatted HTML summary tables (`df_summary`, `df_regression`).
  * `matplotlib` — Linear-scale, power-law, and log–log runtime scaling plots.

### Circuit, Noise Model & Parameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Code Family** | `surface_code:rotated_memory_z` | Rotated planar surface code initialized in $\lvert 0_L \rangle$ and measured in the $Z$ basis |
| **Code Distances ($d$)** | $5, 9, 17$ | Spans a $40.8\times$ increase in detector graph size ($N_{\text{det}} = 120 \to 4,896$) |
| **Measurement Rounds ($r$)** | $r = d$ ($5, 9, 17$) | Equalizes space-like and time-like minimum-weight logical error chains |
| **Noise Model** | Circuit-level depolarizing | Uniform error probability applied to Clifford gates, resets, measurements, and idle data qubits |
| **Physical Error Rate ($p$)** | $0.002$ ($0.20\%$) | Well below the $\approx 0.7\%$ circuit-level surface code threshold |
| **Shots per Distance** | $50,000$ | Reproducible sampling initialized with `seed = 42` |
| **DEM Decomposition** | `decompose_errors=True` | Decomposes multi-detector error hyperedges into graphlike edges for MWPM |

### Timing Methodology
Wall-clock elapsed time is measured independently via `time.perf_counter()`:
1. **Sampling Time (`Sample (s)`):** Measures `sampler.sample(shots=50_000, separate_observables=True)` in Stim.
2. **Decoding Time (`Decode (s)`):** Measures `matcher.decode_batch(syndromes)` in PyMatching v2.
3. **Graph Compilation Excluded:** `pymatching.Matching.from_detector_error_model(dem)` is executed prior to starting timers to reflect steady-state decoding latency rather than one-time graph initialization.

---

## Reproducing the Results

1. **Clone the repository and navigate into the project directory:**
   ```bash
   git clone https://github.com/Aurelius1824/EEL5937_Final_Project.git
   cd EEL5937_Final_Project
   ```

2. **Create and activate a virtual environment, then install dependencies:**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate

   pip install stim pymatching numpy pandas matplotlib jupyter
   ```

3. **Verify installed versions (optional):**
   ```bash
   python -c "import stim, pymatching; print('Stim:', stim.__version__, '| PyMatching:', pymatching.__version__)"
   ```

4. **Run the Jupyter Notebook end-to-end:**
   ```bash
   jupyter nbconvert --to notebook --execute --inplace FINAL_V2.ipynb
   # Or open interactively in Jupyter Lab / VS Code:
   jupyter lab FINAL_V2.ipynb
   ```

---

## Notebook Architecture

`FINAL_V2.ipynb` is structured as a modular 6-cell pipeline:

1. **Cell 1 — Imports & `run_memory_experiment()`:** Defines the core benchmark function that constructs the noisy Stim circuit, extracts the decomposed DEM, initializes the Sparse Blossom matcher, times sampling and batch decoding separately, and returns accuracy and latency metrics.
2. **Cell 2 — Experiment Sweep (`d = 5, 9, 17`):** Runs 50,000 shots per distance at $p = 0.20\%$ and caches raw numeric outputs in `df_raw`.
3. **Cell 3 — Formatted Summary Table (`df_summary`):** Renders a clean presentation table of qubits, detectors, logical error rates, sampling/decoding times, per-round latency, per-detector amortized cost, and batch throughput.
4. **Cell 4 — Regression Analysis & Complexity Observations (`df_regression`):** Evaluates linear ($y = mx + b$) and power-law ($y = c \cdot x^{\alpha}$) fits via `np.polyfit` (with $R^2$ computed in linear space) and prints quantitative runtime complexity findings.
5. **Cell 5 — Two-Panel Scaling Visualization:** Contrasts total runtime vs. code distance $d$ (left) against decoding runtime vs. detector graph size $N_{\text{det}}$ (right).
6. **Cell 6 — Paper-Style Log–Log Scaling Plot:** Plots per-round decoding latency against $N_{\text{det}}$ on log–log axes with a fitted power-law trend line mirroring the benchmark style of Higgott & Gidney.

---

## Measured Benchmark Results

### 1. Experiment Summary (`50,000` Shots @ $p = 0.20\%$)

| Dist ($d$) | Qubits | Detectors ($N_{\text{det}}$) | Logical Error Rate | Sample (s) | Decode (s) | Latency / Round | Time / Detector | Batch Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$d = 5$** | $64$ | $120$ | $0.00106 \pm 0.00015$ | $0.0367$ | $0.1580$ | $0.632\,\mu\text{s}$ | $26.33\,\text{ns}$ | $316,542\text{ shots/s}$ |
| **$d = 9$** | $188$ | $720$ | $0.00008 \pm 0.00004$ | $0.2786$ | $1.2009$ | $2.669\,\mu\text{s}$ | $33.36\,\text{ns}$ | $41,635\text{ shots/s}$ |
| **$d = 17$** | $628$ | $4,896$ | $0.00000 \pm 0.00000$ | $2.7652$ | $8.8865$ | $10.455\,\mu\text{s}$ | $36.30\,\text{ns}$ | $5,626\text{ shots/s}$ |

*(Note: Stim indexes physical qubits on a 2D coordinate grid with unused padding coordinates, reporting $64, 188, 628$ total indices for $2d^2 - 1 = 49, 161, 577$ active qubits. An observed logical error rate of `0.00000` at $d=17$ indicates zero logical failures across $50,000$ shots, corresponding to a 95% confidence upper bound of $p_L < 6.0 \times 10^{-5}$.)*

### 2. Regression & Runtime Complexity Models

| Regression Model | Fitted Equation | $R^2$ | Scaling Assessment |
| :--- | :--- | :---: | :--- |
| **Decode Time vs. $d$ (Linear)** | $t = 0.7607d - 4.4456$ | $0.95072$ | Superlinear curvature (unphysical $y$-intercept) |
| **Decode Time vs. $d$ (Power-Law)** | $t = 8.17 \times 10^{-4} \cdot d^{3.29}$ | $0.99830$ | Empirical $O(d^{3.29})$ [theory: $O(d^3)$] |
| **Latency/Round vs. $d$ (Power-Law)** | $L = 1.63 \times 10^{-2} \cdot d^{2.29}$ | $0.99766$ | Empirical $O(d^{2.29})$ [theory: $O(d^2)$] |
| **Decode Time vs. $N_{\text{det}}$ (Linear)** | $t = 1.83 \times 10^{-3} N_{\text{det}} - 0.0882$ | $0.99996$ | **Linear in detector graph size $O(N_{\text{det}})$** |

---

## Key Observations & Implications

1. **Exponential Logical Error Suppression Below Threshold:**
   Scaling code distance from $d = 5$ to $d = 9$ reduces the logical error rate by **$13.25\times$** (from $0.106\%$ to $0.008\%$, corresponding to an error suppression factor $\Lambda \approx 3.64$ per $+2$ distance step). By $d = 17$, zero logical errors occur across $50,000$ shots.
2. **Cubic Scaling in Distance ($O(d^3)$) vs. Linear Scaling in Graph Size ($O(N_{\text{det}})$):**
   Increasing $d$ by $3.40\times$ ($5 \to 17$) increases batch decoding time by **$56.26\times$** ($0.1580\,\text{s} \to 8.8865\,\text{s}$), ruling out linear scaling in $d$. Because $r = d$ rounds are executed, the 3D space-time detector graph expands cubically as $N_{\text{det}} = d(d^2 - 1) = \Theta(d^3)$ ($40.80\times$ larger from $d=5$ to $d=17$). When plotted directly against $N_{\text{det}}$, decoding time follows a straight line with **$R^2 = 0.99996$**, confirming Sparse Blossom's expected linear scaling in graph size below threshold.
3. **Mild Small-Distance Boundary & Cache Overhead ($\alpha = 3.29$ vs. $3.00$):**
   Amortized per-detector decoding cost rises modestly from $26.33\,\text{ns}$ ($d=5$) to $33.36\,\text{ns}$ ($d=9$, $+27\%$) before leveling off at $36.30\,\text{ns}$ ($d=17$, $+9\%$). At $d=5$, a higher fraction of detectors border spatial/temporal boundaries (terminating Flooder search trees early) and the 120-node graph fits entirely in L1 CPU cache; by $d=17$, bulk exploration and L2/L3 cache pressure stabilize the per-node cost.
4. **Real-Time QEC Architectural Takeaway:**
   While a single CPU core easily beats the $\sim 1\,\mu\text{s}$ superconducting syndrome cycle time at $d = 5$ ($0.632\,\mu\text{s/round}$), scaling up to $d = 17$ at $p = 0.20\%$ pushes single-core latency to $10.455\,\mu\text{s/round}$—illustrating why real-time fault-tolerant architectures require parallel windowed decoding or hardware acceleration at large code distances.

---

## References

1. O. Higgott and C. Gidney, *"Sparse Blossom: correcting a million errors per core second with minimum-weight matching,"* Quantum **9**, 1600 (2025). [arXiv:2303.15933](https://arxiv.org/abs/2303.15933)
2. C. Gidney, *"Stim: a fast stabilizer circuit simulator,"* Quantum **5**, 497 (2021). [arXiv:2103.02202](https://arxiv.org/abs/2103.02202)
