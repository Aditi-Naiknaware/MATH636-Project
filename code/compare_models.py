import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Output directories
# ============================================================

os.makedirs(
    "results",
    exist_ok=True
)

os.makedirs(
    "plots/model_comparison",
    exist_ok=True
)


# ============================================================
# 2. Load slow-repair results
# ============================================================

slow_file = (
    "results/"
    "figure2b_slow_repair_results.csv"
)

slow = pd.read_csv(
    slow_file
)


print("====================================")
print("SLOW-REPAIR RESULTS")
print("====================================")

print(
    slow.to_string(
        index=False
    )
)


# ============================================================
# 3. Load repeated-cutting results
# ============================================================

repeated_file = (
    "results/"
    "figure2b_repeated_cutting_results.csv"
)

repeated = pd.read_csv(
    repeated_file
)


print("\n")
print("====================================")
print("REPEATED-CUTTING RESULTS")
print("====================================")

print(
    repeated.to_string(
        index=False
    )
)


# ============================================================
# 4. Keep columns needed for comparison
# ============================================================

slow_compare = slow[
    [
        "guide",
        "n",
        "c0",
        "lambda",
        "kp",
        "ke",
        "repair_timescale",
        "rmse",
        "aic"
    ]
].copy()


slow_compare = slow_compare.rename(
    columns={
        "c0": "slow_c0",
        "lambda": "slow_lambda",
        "kp": "slow_kp",
        "ke": "slow_ke",
        "repair_timescale":
            "slow_repair_timescale",
        "rmse": "slow_rmse",
        "aic": "slow_aic"
    }
)


repeated_compare = repeated[
    [
        "guide",
        "n",
        "c0",
        "lambda",
        "kp",
        "ke",
        "repair_timescale",
        "cas9_timescale",
        "timescale_ratio",
        "edit_probability",
        "rmse",
        "aic",
        "boundary_parameters"
    ]
].copy()


repeated_compare = (
    repeated_compare.rename(
        columns={
            "c0":
                "repeated_c0",
            "lambda":
                "repeated_lambda",
            "kp":
                "repeated_kp",
            "ke":
                "repeated_ke",
            "repair_timescale":
                "repeated_repair_timescale",
            "cas9_timescale":
                "repeated_cas9_timescale",
            "timescale_ratio":
                "repeated_timescale_ratio",
            "edit_probability":
                "repeated_edit_probability",
            "rmse":
                "repeated_rmse",
            "aic":
                "repeated_aic",
            "boundary_parameters":
                "repeated_boundary"
        }
    )
)


# ============================================================
# 5. Merge results by guide
# ============================================================

comparison = pd.merge(
    slow_compare,
    repeated_compare,
    on=[
        "guide",
        "n"
    ],
    how="inner"
)


# ============================================================
# 6. Calculate model-comparison statistics
# ============================================================

# Positive delta RMSE means repeated cutting has
# larger error and slow repair fits better.

comparison[
    "delta_rmse"
] = (
    comparison["repeated_rmse"]
    - comparison["slow_rmse"]
)


# Define:
#
# delta_AIC =
# AIC_repeated - AIC_slow
#
# Positive:
# slow repair has lower AIC.
#
# Negative:
# repeated cutting has lower AIC.

comparison[
    "delta_aic"
] = (
    comparison["repeated_aic"]
    - comparison["slow_aic"]
)


comparison[
    "abs_delta_aic"
] = np.abs(
    comparison["delta_aic"]
)


# ============================================================
# 7. AIC interpretation
# ============================================================

def classify_aic(delta_aic):
    """
    Interpret AIC difference.

    delta_aic =
        repeated AIC - slow AIC

    Lower AIC is preferred.
    """

    abs_delta = abs(
        delta_aic
    )

    # Differences below 2 provide little evidence
    # for preferring one model.
    if abs_delta < 2:

        return (
            "Indistinguishable"
        )

    # 2-4 gives some evidence.
    elif abs_delta < 4:

        if delta_aic > 0:

            return (
                "Some support for "
                "slow repair"
            )

        else:

            return (
                "Some support for "
                "repeated cutting"
            )

    # 4-10 gives stronger evidence.
    elif abs_delta < 10:

        if delta_aic > 0:

            return (
                "Strong support for "
                "slow repair"
            )

        else:

            return (
                "Strong support for "
                "repeated cutting"
            )

    # >10 is a very large difference.
    else:

        if delta_aic > 0:

            return (
                "Very strong support "
                "for slow repair"
            )

        else:

            return (
                "Very strong support "
                "for repeated cutting"
            )


comparison[
    "aic_interpretation"
] = comparison[
    "delta_aic"
].apply(
    classify_aic
)


# ============================================================
# 8. Identify numerically preferred model
# ============================================================

comparison[
    "lower_rmse_model"
] = np.where(
    comparison["slow_rmse"]
    < comparison["repeated_rmse"],
    "Slow repair",
    "Repeated cutting"
)


comparison[
    "lower_aic_model"
] = np.where(
    comparison["slow_aic"]
    < comparison["repeated_aic"],
    "Slow repair",
    "Repeated cutting"
)


# ============================================================
# 9. Mechanistic repeated-cutting flag
# ============================================================

# kp near its lower fitting bound means the fitted
# repeated-cutting solution is effectively suppressing
# precise repair and therefore suppressing the P -> B
# recutting pathway.

LOWER_BOUND = 1e-6


comparison[
    "repeated_kp_at_lower_bound"
] = np.isclose(
    comparison["repeated_kp"],
    LOWER_BOUND,
    rtol=1e-4,
    atol=1e-8
)


def repeated_mechanism_status(row):

    if row[
        "repeated_kp_at_lower_bound"
    ]:

        return (
            "Repeated-cutting pathway "
            "effectively suppressed"
        )

    return (
        "Nonzero repeated-cutting "
        "pathway"
    )


comparison[
    "repeated_mechanism_status"
] = comparison.apply(
    repeated_mechanism_status,
    axis=1
)


# ============================================================
# 10. Print concise final comparison
# ============================================================

display_columns = [
    "guide",
    "n",
    "slow_rmse",
    "repeated_rmse",
    "delta_rmse",
    "slow_aic",
    "repeated_aic",
    "delta_aic",
    "aic_interpretation",
    "repeated_mechanism_status"
]


print("\n")
print("=" * 120)
print(
    "FIGURE 2b: "
    "SLOW REPAIR VS REPEATED CUTTING"
)
print("=" * 120)


print(
    comparison[
        display_columns
    ].to_string(
        index=False
    )
)


# ============================================================
# 11. Parameter comparison
# ============================================================

parameter_columns = [
    "guide",
    "slow_c0",
    "repeated_c0",
    "slow_kp",
    "repeated_kp",
    "slow_ke",
    "repeated_ke",
    "slow_repair_timescale",
    "repeated_repair_timescale",
    "repeated_timescale_ratio",
    "repeated_edit_probability"
]


print("\n")
print("=" * 120)
print(
    "PARAMETER COMPARISON"
)
print("=" * 120)


print(
    comparison[
        parameter_columns
    ].to_string(
        index=False
    )
)


# ============================================================
# 12. Overall model-comparison summary
# ============================================================

indistinguishable_count = (
    comparison[
        "aic_interpretation"
    ]
    == "Indistinguishable"
).sum()


slow_preferred_count = (
    comparison[
        "delta_aic"
    ] > 2
).sum()


repeated_preferred_count = (
    comparison[
        "delta_aic"
    ] < -2
).sum()


suppressed_count = (
    comparison[
        "repeated_kp_at_lower_bound"
    ]
).sum()


print("\n")
print("=" * 80)
print(
    "OVERALL FIGURE 2b SUMMARY"
)
print("=" * 80)


print(
    f"Number of guides = "
    f"{len(comparison)}"
)

print(
    f"AIC-indistinguishable guides = "
    f"{indistinguishable_count}"
)

print(
    f"Guides meaningfully favoring "
    f"slow repair = "
    f"{slow_preferred_count}"
)

print(
    f"Guides meaningfully favoring "
    f"repeated cutting = "
    f"{repeated_preferred_count}"
)

print(
    f"Repeated-cutting fits with kp "
    f"at its lower bound = "
    f"{suppressed_count}"
)


# ============================================================
# 13. Save complete comparison
# ============================================================

comparison.to_csv(
    "results/"
    "figure2b_model_comparison.csv",
    index=False
)


print(
    "\nSaved full comparison to:"
)

print(
    "results/"
    "figure2b_model_comparison.csv"
)


# ============================================================
# 14. RMSE comparison plot
# ============================================================

guides = (
    comparison[
        "guide"
    ].tolist()
)


x = np.arange(
    len(guides)
)


width = 0.35


plt.figure(
    figsize=(9, 6)
)


plt.bar(
    x - width / 2,
    comparison["slow_rmse"],
    width,
    label="Slow repair"
)


plt.bar(
    x + width / 2,
    comparison["repeated_rmse"],
    width,
    label="Repeated cutting"
)


plt.xticks(
    x,
    guides
)


plt.ylabel(
    "RMSE"
)

plt.xlabel(
    "Guide"
)


plt.title(
    "Figure 2b Model Comparison: RMSE"
)


plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "plots/model_comparison/"
    "figure2b_rmse_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 15. Delta AIC plot
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


plt.axhline(
    2,
    linestyle=":",
    linewidth=1
)


plt.axhline(
    -2,
    linestyle=":",
    linewidth=1
)


plt.bar(
    guides,
    comparison["delta_aic"]
)


plt.xlabel(
    "Guide"
)

plt.ylabel(
    "Delta AIC "
    "(Repeated - Slow)"
)


plt.title(
    "Figure 2b Model Comparison: "
    "Delta AIC"
)


plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "plots/model_comparison/"
    "figure2b_delta_aic.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 16. Repair-timescale comparison plot
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.bar(
    x - width / 2,
    comparison[
        "slow_repair_timescale"
    ],
    width,
    label="Slow repair"
)


plt.bar(
    x + width / 2,
    comparison[
        "repeated_repair_timescale"
    ],
    width,
    label="Repeated cutting"
)


plt.xticks(
    x,
    guides
)


plt.xlabel(
    "Guide"
)

plt.ylabel(
    "Repair timescale (days)"
)


plt.title(
    "Figure 2b Fitted Repair Timescales"
)


plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "plots/model_comparison/"
    "figure2b_repair_timescales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nPlots saved:")

print(
    "plots/model_comparison/"
    "figure2b_rmse_comparison.png"
)

print(
    "plots/model_comparison/"
    "figure2b_delta_aic.png"
)

print(
    "plots/model_comparison/"
    "figure2b_repair_timescales.png"
)