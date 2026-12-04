# Stim + PyMatching v2 (Sparse Blossom) Surface Code Memory Experiment

## Overview

This project benchmarks **PyMatching v2 (Sparse Blossom)** alongside **Stim** on a rotated surface code $Z$-basis quantum memory experiment. Building on an initial two-distance comparison, the experiment evaluates logical failure rate, decoding latency, batch throughput, and asymptotic runtime scaling across three code distances: $d \in \{5, 9, 17\}$.

By combining structured `pandas` summary tables, linear and power-law regression analyses, and a two-panel visualization, this study demonstrates why total decoding runtime scales cubically with code distance ($O(d^3)$) while scaling **linearly with the detector graph size** ($O(N_{\text{det}})$) below the surface code threshold.

---

## Experimental Setup

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Code Family** | `surface_code:rotated_memory_z` | Rotated planar surface code initialized and measured in the $Z$ basis |
| **Code Distances ($d$)** | $5, 9, 17$ | Spans a $40.8\times$ increase in detector graph size |
| **Measurement Rounds ($r$)** | $r = d$ | Matches time-like and space-like minimum error chain lengths |
| **Noise Model** | Circuit-level depolarizing | Uniform error rate applied to Clifford gates, resets, measurements, and idle data qubits |
| **Physical Error Rate ($p$)** | $0.002$ ($0.20\%$) | Well below the $\approx 0.7\%\text{--}1.0\%$ surface code threshold |
| **Shots per Distance** | $50,000$ | Fixed RNG seed (`42`) for reproducible sampling |

### Graph Scaling Across Distances

For a rotated surface code memory circuit with $r = d$ rounds, the 3D space-time detector graph contains $N_{\text{det}} = d(d^2 - 1)$ detectors:

| Code Distance ($d$) | Rounds ($r$) | Detectors ($N_{\text{det}}$) | Scale Factor vs. $d = 5$ |
| :---: | :---: | :---: | :---: |
| $5$ | $5$ | $120$ | $1.0\times$ |
| $9$ | $9$ | $720$ | $6.0\times$ |
| $17$ | $17$ | $4,896$ | $40.8\times$ |

---

## Prerequisites & Installation

Install the required Python packages in your environment (or inside a notebook cell using `%pip install`):

```bash
pip install stim pymatching numpy pandas matplotlib
```

### Recommended Execution Format

A **Jupyter Notebook (`.ipynb`)** is recommended over a standalone `.py` script for this workflow:
* **Faster iteration:** The 50,000-shot simulation runs once in Cell 2 and caches `df_raw`, allowing instant adjustments to tables, regressions, and plots in later cells.
* **Clean table rendering:** `pandas.DataFrame` displays styled HTML tables inline without triggering Windows `cp1252` terminal encoding errors.
* **Integrated reporting:** Inline figures and Markdown complexity notes export cleanly to PDF or HTML.

*(If running as a standalone `.py` script on Windows, use `tabulate` with `tablefmt="psql"` for ASCII-safe terminal tables.)*

---

## Notebook Pipeline Architecture

The notebook is organized into five modular cells:

1. **Cell 1 — Imports & `run_memory_experiment()`**
   * Generates the noisy Stim circuit and extracts the Detector Error Model (DEM) with `decompose_errors=True` so multi-detector hyperedges are decomposed into graphlike edges for MWPM.
   * Constructs the `pymatching.Matching` graph ahead of timing.
   * Uses `time.perf_counter()` to time **Stim syndrome sampling** and **PyMatching `decode_batch()`** separately.
   * Computes logical error rate, binomial standard error, latency per round, amortized time per detector, and batch throughput.
2. **Cell 2 — Experiment Sweep (`d = 5, 9, 17`)**
   * Executes the benchmark across all three distances and stores raw numerical results in `df_raw`.
3. **Cell 3 — Formatted Summary Table (`df_summary`)**
   * Builds a presentation-layer `pandas.DataFrame` with formatted units and sets `"Dist (d)"` as the index for clean HTML rendering without altering the underlying numeric data.
4. **Cell 4 — Regression Analysis & Complexity Observations**
   * Fits linear ($y = mx + b$) and power-law ($y = c \cdot x^{\alpha}$) models via `np.polyfit`, evaluating all $R^2$ values in linear space for direct comparison.
   * Prints data-driven complexity observations computed directly from the measured runtimes.
5. **Cell 5 — Runtime Comparison & Regression Plots**
   * Renders a two-panel figure comparing runtime vs. code distance ($d$) and decoding runtime vs. detector count ($N_{\text{det}}$), and saves a 300 DPI PNG (`sparse_blossom_runtime_analysis.png`).

---

## Key Metrics Evaluated

* **Logical Error Rate ($\hat{p}_L$):** Fraction of shots where the decoded observable disagrees with the actual logical observable, reported with binomial standard error $\text{SE} = \sqrt{\hat{p}_L(1 - \hat{p}_L) / N_{\text{shots}}}$.
* **Sampling vs. Decoding Time ($\text{s}$):** Isolates Stim's Pauli-frame simulation cost from Sparse Blossom's C++ batch decoding cost.
* **Latency per Round ($\mu\text{s}/\text{round}$):** Average decoding time per syndrome extraction round—the key real-time QEC metric (superconducting hardware typically requires $< 1\,\mu\text{s}/\text{round}$).
* **Amortized Time per Detector ($\text{ns}/\text{detector}/\text{shot}$):** Directly tests whether Sparse Blossom maintains constant work per detector as the code scales.
* **Batch Throughput ($\text{shots}/\text{s}$):** Total number of shots decoded per second in batch mode.

---

## Runtime Complexity Observations

1. **Total Decoding Runtime Is *Not* Linear in Code Distance ($d$):**
   * Because $N_{\text{det}} = d(d^2 - 1) = \Theta(d^3)$, increasing $d$ from $5$ to $17$ ($3.4\times$) expands the detector graph by $40.8\times$.
   * The power-law fit $t(d) = c \cdot d^{\alpha}$ yields an empirical exponent near $\alpha \approx 2.8\text{--}3.1$, confirming roughly **cubic** scaling ($O(d^3)$).
2. **Beware Misleading Linear $R^2$ on Three Points:**
   * A naive linear regression on $d \in \{5, 9, 17\}$ can still produce $R^2 \approx 0.94\text{--}0.95$ because $d = 17$ acts as a high-leverage endpoint. However, the unphysical negative $y$-intercept ($b < 0$) and clear upward curvature confirm superlinear growth.
3. **Per-Round Latency Scales Quadratically ($O(d^2)$):**
   * Normalizing decoding latency by `rounds = d` isolates the 2D spatial stabilizer count per round ($d^2 - 1$), yielding a power-law exponent near $\alpha_{\text{rnd}} \approx 1.8\text{--}2.1$.
4. **Sparse Blossom Scales Linearly in Graph Size ($O(N_{\text{det}})$):**
   * Below threshold ($p = 0.002$), error chains remain localized, so Sparse Blossom explores only small local neighborhoods around detection events rather than computing all-pairs shortest paths.
   * Plotting decoding time directly against $N_{\text{det}}$ collapses the cubic curve into a straight line ($R^2 \approx 0.999+$), and the amortized cost ($\text{ns}/\text{detector}/\text{shot}$) remains nearly flat across all three code distances.

---

## Generated Outputs

* **Inline Tables:** Formatted experiment summary (`df_summary`) and regression comparison (`df_regression`) rendered in Jupyter.
* **Chart:** `sparse_blossom_runtime_analysis.png` — 300 DPI two-panel figure contrasting $O(d^3)$ scaling in code distance (Panel 1) against $O(N_{\text{det}})$ linearity in detector count (Panel 2).