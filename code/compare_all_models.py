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
# 2. Figure 2a results
# ============================================================
#
# Slow-repair result:
#   replicate-level fit to 36 Figure 2a observations
#   lambda fixed from Cas9 abundance data
#
# Repeated-cutting result:
#   best fit from the repair-rate bound profile
#   using the relaxed upper bound diagnostic
#
# The repeated-cutting relaxed-bound result is used so that
# the comparison does not unfairly penalize repeated cutting
# because of the original repair-rate upper bound of 10.
# ============================================================

figure2a = pd.DataFrame([
    {
        "experiment": "Figure 2a",
        "guide": "B2Mg1",
        "n": 36,

        # Slow repair
        "slow_rmse": 0.026203,
        "slow_aic": -256.2143,
        "slow_c0": 10.000000,
        "slow_lambda": 0.078267,
        "slow_kp": 0.087101,
        "slow_ke": 0.196156,
        "slow_repair_timescale": 3.5304,
        "slow_boundary": "c0 (upper)",

        # Repeated cutting
        # Best relaxed-bound result from the Figure 2a
        # repair-rate bound profile.
        "repeated_rmse": 0.066141,
        "repeated_aic": -189.5497,
        "repeated_c0": 0.137583,
        "repeated_lambda": 0.078267,
        "repeated_kp": 1.902065,
        "repeated_ke": 299.770250,
        "repeated_repair_timescale": 0.003315,
        "repeated_boundary":
            "ke near relaxed upper bound",
        "repeated_fit_type":
            "Best relaxed-bound diagnostic"
    }
])


# ============================================================
# 3. Load Figure 2b slow-repair results
# ============================================================

slow_2b = pd.read_csv(
    "results/"
    "figure2b_slow_repair_results.csv"
)


# ============================================================
# 4. Load Figure 2b repeated-cutting results
# ============================================================

repeated_2b = pd.read_csv(
    "results/"
    "figure2b_repeated_cutting_results.csv"
)


# ============================================================
# 5. Prepare Figure 2b slow-repair columns
# ============================================================

slow_2b = slow_2b[
    [
        "guide",
        "n",
        "c0",
        "lambda",
        "kp",
        "ke",
        "repair_timescale",
        "rmse",
        "aic",
        "c0_at_bound"
    ]
].copy()


slow_2b = slow_2b.rename(
    columns={
        "c0":
            "slow_c0",
        "lambda":
            "slow_lambda",
        "kp":
            "slow_kp",
        "ke":
            "slow_ke",
        "repair_timescale":
            "slow_repair_timescale",
        "rmse":
            "slow_rmse",
        "aic":
            "slow_aic"
    }
)


# Convert slow-repair boundary information
# into readable text.

slow_2b[
    "slow_boundary"
] = np.where(
    slow_2b[
        "c0_at_bound"
    ],
    "c0 (upper)",
    "None"
)


slow_2b = slow_2b.drop(
    columns=[
        "c0_at_bound"
    ]
)


# ============================================================
# 6. Prepare Figure 2b repeated-cutting columns
# ============================================================

repeated_2b = repeated_2b[
    [
        "guide",
        "n",
        "c0",
        "lambda",
        "kp",
        "ke",
        "repair_timescale",
        "rmse",
        "aic",
        "boundary_parameters"
    ]
].copy()


repeated_2b = repeated_2b.rename(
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
        "rmse":
            "repeated_rmse",
        "aic":
            "repeated_aic",
        "boundary_parameters":
            "repeated_boundary"
    }
)


# Pandas reads the string "None" from CSV
# as NaN in some situations. Replace missing
# boundary labels with the text "None".

repeated_2b[
    "repeated_boundary"
] = repeated_2b[
    "repeated_boundary"
].fillna(
    "None"
)


repeated_2b[
    "repeated_fit_type"
] = (
    "Standard fit"
)


# ============================================================
# 7. Merge Figure 2b results
# ============================================================

figure2b = pd.merge(
    slow_2b,
    repeated_2b,
    on=[
        "guide",
        "n"
    ],
    how="inner"
)


figure2b.insert(
    0,
    "experiment",
    "Figure 2b"
)


# ============================================================
# 8. Make Figure 2a and Figure 2b columns consistent
# ============================================================

comparison_columns = [
    "experiment",
    "guide",
    "n",

    "slow_rmse",
    "repeated_rmse",

    "slow_aic",
    "repeated_aic",

    "slow_c0",
    "repeated_c0",

    "slow_lambda",
    "repeated_lambda",

    "slow_kp",
    "repeated_kp",

    "slow_ke",
    "repeated_ke",

    "slow_repair_timescale",
    "repeated_repair_timescale",

    "slow_boundary",
    "repeated_boundary",

    "repeated_fit_type"
]


figure2a = figure2a[
    comparison_columns
]


figure2b = figure2b[
    comparison_columns
]


# ============================================================
# 9. Combine every dataset
# ============================================================

comparison = pd.concat(
    [
        figure2a,
        figure2b
    ],
    ignore_index=True
)


# ============================================================
# 10. Calculate RMSE differences
# ============================================================
#
# delta_rmse =
# repeated RMSE - slow RMSE
#
# Positive:
# slow repair has smaller RMSE.
#
# Negative:
# repeated cutting has smaller RMSE.
# ============================================================

comparison[
    "delta_rmse"
] = (
    comparison[
        "repeated_rmse"
    ]
    - comparison[
        "slow_rmse"
    ]
)


# ============================================================
# 11. Calculate AIC differences
# ============================================================
#
# delta_aic =
# repeated AIC - slow AIC
#
# Positive:
# slow repair has lower AIC.
#
# Negative:
# repeated cutting has lower AIC.
# ============================================================

comparison[
    "delta_aic"
] = (
    comparison[
        "repeated_aic"
    ]
    - comparison[
        "slow_aic"
    ]
)


comparison[
    "abs_delta_aic"
] = np.abs(
    comparison[
        "delta_aic"
    ]
)


# ============================================================
# 12. AIC interpretation
# ============================================================

def classify_aic(delta_aic):

    difference = abs(
        delta_aic
    )

    # Less than 2:
    # little evidence for preferring either model.
    if difference < 2:

        return (
            "Indistinguishable"
        )

    # 2 to <4:
    # some evidence.
    elif difference < 4:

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

    # 4 to <10:
    # stronger evidence.
    elif difference < 10:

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

    # >=10:
    # very large AIC difference.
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
# 13. Numerically preferred model
# ============================================================

comparison[
    "lower_rmse_model"
] = np.where(
    comparison[
        "slow_rmse"
    ]
    < comparison[
        "repeated_rmse"
    ],
    "Slow repair",
    "Repeated cutting"
)


comparison[
    "lower_aic_model"
] = np.where(
    comparison[
        "slow_aic"
    ]
    < comparison[
        "repeated_aic"
    ],
    "Slow repair",
    "Repeated cutting"
)


# ============================================================
# 14. Mechanistic repeated-cutting interpretation
# ============================================================

LOWER_BOUND = 1e-6


comparison[
    "repeated_kp_at_lower_bound"
] = np.isclose(
    comparison[
        "repeated_kp"
    ],
    LOWER_BOUND,
    rtol=1e-4,
    atol=1e-8
)


def mechanism_status(row):

    # Figure 2a:
    # repeated cutting runs toward an extreme
    # fast-repair limiting regime.
    if (
        row["experiment"]
        == "Figure 2a"
    ):

        return (
            "Extreme fast-repair "
            "limiting regime"
        )

    # Figure 2b:
    # kp at its lower bound means almost no
    # precise repair and therefore almost no
    # P -> B recutting pathway.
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
    mechanism_status,
    axis=1
)


# ============================================================
# 15. Dataset labels for tables and plots
# ============================================================

comparison[
    "dataset"
] = (
    comparison[
        "experiment"
    ]
    + " - "
    + comparison[
        "guide"
    ]
)


# ============================================================
# 16. Print final model-selection table
# ============================================================

display_columns = [
    "dataset",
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
print("=" * 140)
print(
    "FINAL MODEL COMPARISON: "
    "SLOW REPAIR VS REPEATED CUTTING"
)
print("=" * 140)


print(
    comparison[
        display_columns
    ].to_string(
        index=False
    )
)


# ============================================================
# 17. Print parameter comparison
# ============================================================

parameter_columns = [
    "dataset",

    "slow_c0",
    "repeated_c0",

    "slow_kp",
    "repeated_kp",

    "slow_ke",
    "repeated_ke",

    "slow_repair_timescale",
    "repeated_repair_timescale",

    "slow_boundary",
    "repeated_boundary",

    "repeated_fit_type"
]


print("\n")
print("=" * 140)
print(
    "FINAL PARAMETER COMPARISON"
)
print("=" * 140)


print(
    comparison[
        parameter_columns
    ].to_string(
        index=False
    )
)


# ============================================================
# 18. Overall summary
# ============================================================

indistinguishable = (
    comparison[
        "aic_interpretation"
    ]
    == "Indistinguishable"
).sum()


slow_supported = (
    comparison[
        "delta_aic"
    ] >= 2
).sum()


repeated_supported = (
    comparison[
        "delta_aic"
    ] <= -2
).sum()


print("\n")
print("=" * 100)
print(
    "OVERALL MODEL-SELECTION SUMMARY"
)
print("=" * 100)


print(
    f"Total datasets compared = "
    f"{len(comparison)}"
)

print(
    f"Indistinguishable by AIC = "
    f"{indistinguishable}"
)

print(
    f"Datasets supporting slow repair = "
    f"{slow_supported}"
)

print(
    f"Datasets supporting repeated cutting = "
    f"{repeated_supported}"
)


# ============================================================
# 19. Save complete results
# ============================================================

comparison.to_csv(
    "results/"
    "all_model_comparison.csv",
    index=False
)


print(
    "\nSaved complete model comparison to:"
)

print(
    "results/"
    "all_model_comparison.csv"
)


# ============================================================
# 20. RMSE comparison plot
# ============================================================

labels = comparison[
    "dataset"
].tolist()


x = np.arange(
    len(labels)
)


width = 0.35


plt.figure(
    figsize=(11, 6)
)


plt.bar(
    x - width / 2,
    comparison[
        "slow_rmse"
    ],
    width,
    label="Slow repair"
)


plt.bar(
    x + width / 2,
    comparison[
        "repeated_rmse"
    ],
    width,
    label="Repeated cutting"
)


plt.xticks(
    x,
    labels,
    rotation=25,
    ha="right"
)


plt.ylabel(
    "RMSE"
)

plt.xlabel(
    "Dataset"
)


plt.title(
    "Slow Repair vs Repeated Cutting: RMSE"
)


plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "plots/model_comparison/"
    "all_models_rmse.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 21. Delta AIC plot
# ============================================================

plt.figure(
    figsize=(11, 6)
)


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)


# +/- 2 indicates the approximate region
# where AIC differences provide little
# evidence for preferring either model.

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
    labels,
    comparison[
        "delta_aic"
    ]
)


plt.xticks(
    rotation=25,
    ha="right"
)


plt.ylabel(
    "Delta AIC "
    "(Repeated - Slow)"
)


plt.xlabel(
    "Dataset"
)


plt.title(
    "Slow Repair vs Repeated Cutting: "
    "Delta AIC"
)


plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "plots/model_comparison/"
    "all_models_delta_aic.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 22. Repair-timescale comparison
# ============================================================

plt.figure(
    figsize=(11, 6)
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
    labels,
    rotation=25,
    ha="right"
)


plt.ylabel(
    "Repair timescale (days)"
)

plt.xlabel(
    "Dataset"
)


plt.title(
    "Fitted Repair Timescales"
)


plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "plots/model_comparison/"
    "all_models_repair_timescales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 23. Print saved plots
# ============================================================

print("\nPlots saved:")

print(
    "plots/model_comparison/"
    "all_models_rmse.png"
)

print(
    "plots/model_comparison/"
    "all_models_delta_aic.png"
)

print(
    "plots/model_comparison/"
    "all_models_repair_timescales.png"
)