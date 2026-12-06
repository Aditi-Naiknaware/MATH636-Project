# Mathematical Modeling of Prolonged CRISPR-Cas9 Editing

This repository contains the computational implementation for our MATH 636 project investigating prolonged CRISPR-Cas9 editing in nondividing human neurons.

The project compares two mathematical mechanisms that may explain prolonged editing:

1. **Slow DNA repair** — Cas9-induced double-strand breaks remain unresolved for an extended period before being repaired.
2. **Repeated cutting** — DNA is precisely repaired back to a cuttable state and can be cut again while Cas9 remains active.

Both models are implemented as systems of ordinary differential equations (ODEs), fitted to experimental editing data, and compared using replicate-level RMSE, residual analysis, and Akaike Information Criterion (AIC).

---

## Models

Both models track four fractions of the target-DNA population:

- \(U(t)\): uncut DNA
- \(B(t)\): DNA containing a Cas9-induced double-strand break
- \(P(t)\): precisely repaired DNA
- \(E(t)\): permanently edited DNA

The total target-DNA population is normalized so that

\[
U(t)+B(t)+P(t)+E(t)=1.
\]

Cas9 cutting activity is modeled as

\[
c(t)=c_0e^{-\lambda t},
\]

where \(c_0\) is the initial cutting rate and \(\lambda\) controls the decay of Cas9 activity.

The experimental quantity used for model fitting is the permanently edited fraction \(E(t)\).

---

## Slow-Repair Model

The slow-repair model assumes that precisely repaired DNA is a terminal state.

The ODE system is

\[
\frac{dU}{dt}=-c(t)U,
\]

\[
\frac{dB}{dt}=c(t)U-(k_p+k_e)B,
\]

\[
\frac{dP}{dt}=k_pB,
\]

\[
\frac{dE}{dt}=k_eB.
\]

In this model, prolonged editing is explained by slow removal of DNA from the broken state \(B(t)\).

The characteristic repair timescale is

\[
\tau_{\text{repair}}
=
\frac{1}{k_p+k_e}.
\]

---

## Repeated-Cutting Model

The repeated-cutting model allows precisely repaired DNA to be recognized and cut again by persistent Cas9.

The ODE system is

\[
\frac{dU}{dt}=-c(t)U,
\]

\[
\frac{dB}{dt}
=
c(t)(U+P)
-
(k_p+k_e)B,
\]

\[
\frac{dP}{dt}
=
k_pB-c(t)P,
\]

\[
\frac{dE}{dt}=k_eB.
\]

The transition

\[
P\rightarrow B
\]

is the key difference between the two models.

The Cas9 persistence timescale is

\[
\tau_{\text{Cas9}}
=
\frac{1}{\lambda}.
\]

Repeated cutting is expected to be most relevant when Cas9 remains active substantially longer than the characteristic repair time.

---

## Model Parameters

| Parameter | Meaning |
|---|---|
| \(c_0\) | Initial Cas9 cutting rate |
| \(\lambda\) | Cas9 activity-decay rate |
| \(k_p\) | Precise DNA-repair rate |
| \(k_e\) | Error-prone DNA-repair rate |

All rate parameters have units of day\(^{-1}\).

---

## Experimental Data

The analysis uses experimental CRISPR-Cas9 editing measurements organized in:

```text
CRISPR_Modeling_Data.xlsx
```

The workbook is **not included in this repository**.

To run the analysis, place a local copy at:

```text
data/CRISPR_Modeling_Data.xlsx
```

The main editing trajectories are read from the `Fit Ready` sheet.

The analysis includes:

- Figure 2a neuronal B2Mg1 measurements
- Figure 2b neuronal B2Mg1 measurements
- Figure 2b neuronal B2Mg2 measurements
- Figure 2b neuronal HSPB1g2 measurements
- Figure 2b neuronal NEFLg1 measurements
- neuronal Cas9-abundance measurements

Figure 2a and Figure 2b represent separate experimental conditions and are therefore analyzed separately rather than pooled.

---

## Cas9 Decay

Cas9 abundance is modeled using

\[
C(t)=Ae^{-\lambda t}.
\]

Fitting the neuronal Cas9-abundance measurements gives approximately

\[
\lambda=0.078267\ \text{day}^{-1}.
\]

This corresponds to a Cas9 persistence timescale of

\[
\tau_{\text{Cas9}}
=
\frac{1}{\lambda}
\approx12.78\text{ days},
\]

and a half-life of approximately

\[
8.86\text{ days}.
\]

This independently estimated value of \(\lambda\) is fixed during fitting of both mechanistic models.

---

## Project Structure

```text
MATH636-Project/
│
├── code/
│   ├── slow_repair_model.py
│   ├── fit_slow_repair.py
│   ├── fit_slow_repair_figure2b.py
│   ├── sensitivity_analysis.py
│   ├── sensitivity_all_guides.py
│   │
│   ├── repeated_cutting_model.py
│   ├── fit_repeated_cutting.py
│   ├── fit_repeated_cutting_figure2b.py
│   │
│   ├── fit_cas9_decay.py
│   ├── compare_models.py
│   └── compare_all_models.py
│
├── data/
│   └── CRISPR_Modeling_Data.xlsx
│       # Local only; excluded from Git
│
├── results/
│   ├── figure2b_slow_repair_results.csv
│   ├── figure2b_sensitivity_results.csv
│   ├── figure2b_repeated_cutting_results.csv
│   ├── figure2b_repeated_cutting_bound_profile.csv
│   ├── figure2b_repeated_cutting_best_profile.csv
│   ├── figure2b_model_comparison.csv
│   └── all_model_comparison.csv
│
├── plots/
│   ├── cas9/
│   │
│   ├── slow_repair/
│   │   ├── figure2a/
│   │   ├── figure2b/
│   │   └── sensitivity/
│   │
│   ├── repeated_cutting/
│   │   ├── figure2a/
│   │   └── figure2b/
│   │
│   └── model_comparison/
│
├── .gitignore
└── README.md
```

---

## Code Overview

### `slow_repair_model.py`

Implements and numerically tests the slow-repair ODE system.

The script verifies the conservation condition

\[
U+B+P+E=1.
\]

### `fit_cas9_decay.py`

Fits the exponential Cas9-abundance decay model and estimates \(\lambda\).

### `fit_slow_repair.py`

Fits the slow-repair model to the 36 replicate-level Figure 2a B2Mg1 observations.

The script calculates:

- fitted parameters
- repair timescale
- RMSE
- AIC
- residuals
- state trajectories
- DNA-conservation error

### `fit_slow_repair_figure2b.py`

Fits the slow-repair model independently to the four Figure 2b guides.

### `sensitivity_analysis.py`

Performs one-at-a-time sensitivity analysis for the Figure 2b B2Mg1 slow-repair fit.

### `sensitivity_all_guides.py`

Calculates normalized day-30 sensitivity for all four Figure 2b slow-repair fits.

### `repeated_cutting_model.py`

Implements and numerically tests the repeated-cutting ODE system.

### `fit_repeated_cutting.py`

Fits the repeated-cutting model to Figure 2a.

The script also performs:

- multi-start optimization checks
- parameter-bound diagnostics
- repair-rate upper-bound profiling

### `fit_repeated_cutting_figure2b.py`

Fits the repeated-cutting model independently to all four Figure 2b guides and checks whether fitted parameters reach optimization boundaries.

### `compare_models.py`

Directly compares slow repair and repeated cutting for the four Figure 2b trajectories.

### `compare_all_models.py`

Produces the final comparison across Figure 2a and Figure 2b using RMSE and AIC.

---

## Running the Analysis

The analysis requires:

- Python
- NumPy
- pandas
- SciPy
- Matplotlib
- openpyxl

Make sure the experimental workbook is located at:

```text
data/CRISPR_Modeling_Data.xlsx
```

Run all commands from the repository root.

The complete analysis pipeline can be run with:

```bash
python code/slow_repair_model.py && \
python code/fit_cas9_decay.py && \
python code/fit_slow_repair.py && \
python code/fit_slow_repair_figure2b.py && \
python code/sensitivity_analysis.py && \
python code/sensitivity_all_guides.py && \
python code/repeated_cutting_model.py && \
python code/fit_repeated_cutting.py && \
python code/fit_repeated_cutting_figure2b.py && \
python code/compare_models.py && \
python code/compare_all_models.py
```

Using `&&` stops the pipeline if an earlier analysis fails.

---

## Final Model Comparison

The final comparison uses

\[
\Delta AIC
=
AIC_{\text{repeated}}
-
AIC_{\text{slow}}.
\]

Therefore:

- positive \(\Delta AIC\) favors slow repair;
- negative \(\Delta AIC\) favors repeated cutting;
- \(|\Delta AIC|<2\) is treated as insufficient evidence to distinguish the models.

| Dataset | Slow RMSE | Repeated RMSE | \(\Delta AIC\) | Interpretation |
|---|---:|---:|---:|---|
| Figure 2a — B2Mg1 | 0.0262 | 0.0661 | +66.66 | Very strong support for slow repair |
| Figure 2b — B2Mg1 | 0.0543 | 0.0541 | −0.14 | Indistinguishable |
| Figure 2b — B2Mg2 | 0.0655 | 0.0656 | +0.06 | Indistinguishable |
| Figure 2b — HSPB1g2 | 0.0644 | 0.0647 | +0.21 | Indistinguishable |
| Figure 2b — NEFLg1 | 0.0711 | 0.0712 | +0.04 | Indistinguishable |

Overall:

- **1 dataset provides very strong support for slow repair**
- **4 datasets are indistinguishable by AIC**
- **0 datasets meaningfully favor repeated cutting**

---

## Parameter and Identifiability Notes

### Figure 2a Slow Repair

The Figure 2a slow-repair fit drives \(c_0\) to its optimization upper bound.

Therefore, \(c_0\) should not be interpreted as a well-identified biological estimate for this fit.

### Figure 2a Repeated Cutting

The repeated-cutting model moves toward an extreme fast-repair regime when the repair-rate bounds are relaxed.

The best relaxed-bound diagnostic gives approximately

\[
\tau_{\text{repair}}
\approx0.0033\text{ days}.
\]

These extreme repair parameters are treated as a limiting-regime diagnostic rather than biologically interpretable estimates.

Even after relaxing the bounds, the repeated-cutting model fits Figure 2a substantially worse than the slow-repair model.

### Figure 2b Repeated Cutting

For B2Mg1, the fitted repeated-cutting model has a nonzero precise-repair pathway:

\[
k_p\approx0.347\ \text{day}^{-1}.
\]

For B2Mg2, HSPB1g2, and NEFLg1, \(k_p\) reaches its lower fitting bound:

\[
k_p\approx10^{-6}.
\]

This effectively suppresses the precise-repair/re-cutting pathway

\[
B\rightarrow P\rightarrow B.
\]

Therefore, although the repeated-cutting model fits these trajectories about as well as the slow-repair model, the fitted solutions do not provide strong evidence that repeated precise repair is driving those trajectories.

---

## Sensitivity Analysis

Sensitivity analysis was performed for the slow-repair model.

For Figure 2b B2Mg1, the normalized day-30 sensitivity analysis showed the strongest influence from the error-prone repair rate \(k_e\).

Across all four Figure 2b guides, the mean absolute sensitivity ranking was

\[
k_e > c_0 > k_p > \lambda.
\]

The most influential parameter varied by guide:

- B2Mg1: \(k_e\)
- B2Mg2: \(k_e\)
- HSPB1g2: \(c_0\)
- NEFLg1: \(c_0\)

This indicates that both cutting and repair dynamics can influence the final editing trajectory depending on the genomic target.

---

## Main Conclusion

The experimental edited-fraction trajectories do not support a single conclusion across every dataset.

Figure 2a strongly favors the slow-repair model over the repeated-cutting model.

In contrast, the four Figure 2b trajectories cannot distinguish the two mechanisms using \(E(t)\) fit quality alone.

Furthermore, three of the four Figure 2b repeated-cutting fits suppress the precise-repair pathway required for repeated cutting.

These results suggest that edited-fraction trajectories alone may not always contain enough information to identify the biological mechanism responsible for prolonged CRISPR-Cas9 editing. Additional measurements related to DNA-break persistence, repair-state dynamics, or repeated cleavage may be required to distinguish the mechanisms more directly.

---

## Reference

Ramadoss, G. N., Namaganda, S. J., Kumar, M. M., et al. (2025). *Characterizing and controlling CRISPR repair outcomes in nondividing human cells*. Nature Communications, 16, 9883.