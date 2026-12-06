import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


# ============================================================
# 1. Repeated-Cutting ODE model
# ============================================================

def repeated_cutting_ode(t, y, c0, lam, kp, ke):
    """
    Repeated-cutting CRISPR-Cas9 model.

    States:
        U = uncut DNA
        B = broken DNA
        P = precisely repaired DNA that can be cut again
        E = permanently edited DNA

    Parameters:
        c0  = initial Cas9 cutting rate
        lam = Cas9 activity decay rate
        kp  = precise repair rate
        ke  = error-prone repair rate
    """

    U, B, P, E = y

    # Time-dependent Cas9 cutting rate
    c_t = c0 * np.exp(-lam * t)

    # Uncut DNA is cut by Cas9
    dUdt = -c_t * U

    # Broken DNA comes from cutting both U and P
    dBdt = c_t * (U + P) - (kp + ke) * B

    # Precisely repaired DNA can be cut again
    dPdt = kp * B - c_t * P

    # Error-prone repair produces a permanent edit
    dEdt = ke * B

    return [
        dUdt,
        dBdt,
        dPdt,
        dEdt
    ]


# ============================================================
# 2. Solve model
# ============================================================

def simulate_model(params, time_points):

    c0, lam, kp, ke = params

    # Initially all target DNA is uncut
    y0 = [
        1.0,
        0.0,
        0.0,
        0.0
    ]

    time_points = np.asarray(
        time_points,
        dtype=float
    )

    solution = solve_ivp(
        repeated_cutting_ode,
        [0, np.max(time_points)],
        y0,
        args=(c0, lam, kp, ke),
        t_eval=time_points,
        method="RK45",
        rtol=1e-8,
        atol=1e-10
    )

    if not solution.success:
        raise RuntimeError(
            solution.message
        )

    return solution


# ============================================================
# 3. Create output directories
# ============================================================

os.makedirs(
    "plots/repeated_cutting/figure2b",
    exist_ok=True
)

os.makedirs(
    "results",
    exist_ok=True
)


# ============================================================
# 4. Load Fit Ready data
# ============================================================

file_name = (
    "data/CRISPR_Modeling_Data.xlsx"
)

data = pd.read_excel(
    file_name,
    sheet_name="Fit Ready"
)


# ============================================================
# 5. Select Figure 2b neuronal data
# ============================================================

fig2b = data[
    (data["experiment_id"] == "Figure_2b") &
    (data["cell_type"] == "neuron")
].copy()


print("====================================")
print("FIGURE 2b REPEATED-CUTTING DATA")
print("====================================")

print(
    f"Total Figure 2b observations: "
    f"{len(fig2b)}"
)

print("\nGuides:")
print(
    fig2b["guide"].value_counts()
)

print("\nTime points by guide:")


for guide in sorted(
    fig2b["guide"].dropna().unique()
):

    guide_data = fig2b[
        fig2b["guide"] == guide
    ]

    print(
        guide,
        sorted(
            guide_data[
                "time_days"
            ].unique()
        )
    )


# ============================================================
# 6. Fixed lambda
# ============================================================

# Estimated independently from the neuronal
# Cas9-abundance analysis.

LAMBDA_FIXED = 0.078267


# ============================================================
# 7. Residual function
# ============================================================

def residuals_fixed_lambda(
    params,
    time_data,
    E_data
):

    c0, kp, ke = params

    full_params = [
        c0,
        LAMBDA_FIXED,
        kp,
        ke
    ]

    # solve_ivp requires unique evaluation times
    unique_times = np.sort(
        np.unique(time_data)
    )

    solution = simulate_model(
        full_params,
        unique_times
    )

    E_unique = solution.y[3]

    prediction_lookup = dict(
        zip(
            unique_times,
            E_unique
        )
    )

    # Every replicate at the same experimental
    # time receives the same deterministic
    # model prediction.
    E_model = np.array([
        prediction_lookup[t]
        for t in time_data
    ])

    return (
        E_model - E_data
    )


# ============================================================
# 8. Helper function for replicate-level predictions
# ============================================================

def predict_replicates(
    params,
    time_data
):

    unique_times = np.sort(
        np.unique(time_data)
    )

    solution = simulate_model(
        params,
        unique_times
    )

    prediction_lookup = dict(
        zip(
            unique_times,
            solution.y[3]
        )
    )

    predictions = np.array([
        prediction_lookup[t]
        for t in time_data
    ])

    return predictions


# ============================================================
# 9. Function to fit one Figure 2b guide
# ============================================================

def fit_guide(guide_name):

    print("\n")
    print("=" * 60)
    print(
        f"FITTING GUIDE: {guide_name}"
    )
    print("=" * 60)

    guide_data = fig2b[
        fig2b["guide"] == guide_name
    ].copy()

    guide_data = guide_data.sort_values(
        [
            "time_days",
            "replicate"
        ]
    )


    # --------------------------------------------------------
    # Experimental summary for plotting
    # --------------------------------------------------------

    summary = (
        guide_data
        .groupby("time_days")["value"]
        .agg([
            "mean",
            "std",
            "count"
        ])
        .reset_index()
    )

    print(
        "\nExperimental summary:"
    )

    print(
        summary
    )


    # --------------------------------------------------------
    # Replicate-level observations for fitting
    # --------------------------------------------------------

    time_data = guide_data[
        "time_days"
    ].to_numpy(
        dtype=float
    )

    E_data = guide_data[
        "value"
    ].to_numpy(
        dtype=float
    )

    print(
        f"\nNumber of observations = "
        f"{len(E_data)}"
    )


    # --------------------------------------------------------
    # Parameter fitting
    # --------------------------------------------------------

    initial_guess = [
        0.5,    # c0
        0.05,   # kp
        0.10    # ke
    ]

    lower_bounds = [
        1e-6,
        1e-6,
        1e-6
    ]

    upper_bounds = [
        10.0,
        10.0,
        10.0
    ]


    fit = least_squares(
        residuals_fixed_lambda,
        initial_guess,
        bounds=(
            lower_bounds,
            upper_bounds
        ),
        args=(
            time_data,
            E_data
        )
    )


    c0_fit, kp_fit, ke_fit = (
        fit.x
    )


    fitted_params = [
        c0_fit,
        LAMBDA_FIXED,
        kp_fit,
        ke_fit
    ]


    # --------------------------------------------------------
    # Model predictions at replicate observations
    # --------------------------------------------------------

    E_prediction = predict_replicates(
        fitted_params,
        time_data
    )


    # --------------------------------------------------------
    # Characteristic timescales
    # --------------------------------------------------------

    repair_timescale = (
        1.0
        / (kp_fit + ke_fit)
    )

    cas9_timescale = (
        1.0
        / LAMBDA_FIXED
    )

    timescale_ratio = (
        cas9_timescale
        / repair_timescale
    )


    # --------------------------------------------------------
    # Probability of permanent edit per repair event
    # --------------------------------------------------------

    edit_probability = (
        ke_fit
        / (kp_fit + ke_fit)
    )


    # --------------------------------------------------------
    # RMSE
    # --------------------------------------------------------

    rmse = np.sqrt(
        np.mean(
            (
                E_data
                - E_prediction
            ) ** 2
        )
    )


    # --------------------------------------------------------
    # AIC
    # --------------------------------------------------------

    n = len(
        E_data
    )

    # c0, kp and ke are fitted from the
    # Figure 2b editing observations.
    # lambda is fixed independently.
    k = 3

    rss = np.sum(
        (
            E_data
            - E_prediction
        ) ** 2
    )

    aic = (
        n
        * np.log(
            rss / n
        )
        + 2 * k
    )


    # --------------------------------------------------------
    # Detect parameters at lower or upper bounds
    # --------------------------------------------------------
    
    boundary_parameters = []
    
    
    parameter_names = [
        "c0",
        "kp",
        "ke"
    ]
    
    parameter_values = [
        c0_fit,
        kp_fit,
        ke_fit
    ]
    
    
    for name, value, lower, upper in zip(
        parameter_names,
        parameter_values,
        lower_bounds,
        upper_bounds
    ):
    
        if np.isclose(
            value,
            lower,
            rtol=1e-4,
            atol=1e-8
        ):
    
            boundary_parameters.append(
                f"{name} (lower)"
            )
    
    
        elif np.isclose(
            value,
            upper,
            rtol=1e-4,
            atol=1e-8
        ):
    
            boundary_parameters.append(
                f"{name} (upper)"
            )
    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        "\nFitted parameters:"
    )

    print(
        f"c0     = "
        f"{c0_fit:.6f} per day"
    )

    print(
        f"lambda = "
        f"{LAMBDA_FIXED:.6f} "
        f"per day (fixed)"
    )

    print(
        f"kp     = "
        f"{kp_fit:.6f} per day"
    )

    print(
        f"ke     = "
        f"{ke_fit:.6f} per day"
    )


    print(
        f"\nRepair timescale = "
        f"{repair_timescale:.4f} days"
    )

    print(
        f"Cas9 persistence timescale = "
        f"{cas9_timescale:.4f} days"
    )

    print(
        f"Cas9/repair timescale ratio = "
        f"{timescale_ratio:.4f}"
    )

    print(
        f"Permanent-edit probability "
        f"per repair event = "
        f"{edit_probability:.4f}"
    )


    print(
        f"\nRMSE = "
        f"{rmse:.6f}"
    )

    print(
        f"AIC = "
        f"{aic:.4f}"
    )


    if (
        LAMBDA_FIXED
        < kp_fit + ke_fit
    ):

        print(
            "lambda < kp + ke: "
            "Cas9 persists longer than "
            "the characteristic repair "
            "timescale."
        )

    else:

        print(
            "lambda >= kp + ke: "
            "Cas9 does not persist longer "
            "than the characteristic "
            "repair timescale."
        )


    if boundary_parameters:

        print(
            "WARNING: Boundary"
            "parameters: "
            + ", ".join(
                boundary_parameters
            )
        )

    else:

        print(
            "No fitted parameters reached "
            "their upper bounds."
        )


    # --------------------------------------------------------
    # Smooth trajectory
    # --------------------------------------------------------

    t_smooth = np.linspace(
        0,
        max(time_data),
        500
    )


    smooth_solution = (
        simulate_model(
            fitted_params,
            t_smooth
        )
    )


    U = smooth_solution.y[0]
    B = smooth_solution.y[1]
    P = smooth_solution.y[2]
    E = smooth_solution.y[3]


    # --------------------------------------------------------
    # DNA conservation check
    # --------------------------------------------------------

    total_DNA = (
        U
        + B
        + P
        + E
    )

    conservation_error = np.max(
        np.abs(
            total_DNA - 1
        )
    )

    print(
        f"Maximum conservation error = "
        f"{conservation_error:.3e}"
    )


    # --------------------------------------------------------
    # Experimental summary arrays
    # --------------------------------------------------------

    time_mean = summary[
        "time_days"
    ].to_numpy(
        dtype=float
    )

    E_mean = summary[
        "mean"
    ].to_numpy(
        dtype=float
    )

    E_sd = summary[
        "std"
    ].to_numpy(
        dtype=float
    )


    # --------------------------------------------------------
    # Plot experimental data vs model
    # --------------------------------------------------------

    plt.figure(
        figsize=(9, 6)
    )


    plt.scatter(
        time_data,
        E_data,
        alpha=0.35,
        label="Individual replicates"
    )


    plt.errorbar(
        time_mean,
        E_mean,
        yerr=E_sd,
        fmt="o",
        capsize=4,
        label="Experimental mean ± SD"
    )


    plt.plot(
        t_smooth,
        E,
        linewidth=2,
        label="Repeated-cutting model"
    )


    plt.xlabel(
        "Time (days)"
    )

    plt.ylabel(
        "Edited fraction E(t)"
    )


    plt.title(
        f"Figure 2b - {guide_name}: "
        f"Repeated-Cutting Model"
    )


    plt.ylim(
        0,
        1
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()


    safe_name = (
        guide_name.replace(
            " ",
            "_"
        )
    )


    plt.savefig(
        "plots/repeated_cutting/"
        "figure2b/"
        f"figure2b_{safe_name}_fit.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # --------------------------------------------------------
    # Residual plot
    # --------------------------------------------------------

    residual_values = (
        E_data
        - E_prediction
    )


    plt.figure(
        figsize=(8, 5)
    )


    plt.axhline(
        0,
        linestyle="--",
        linewidth=1
    )


    plt.scatter(
        time_data,
        residual_values,
        alpha=0.65
    )


    plt.xlabel(
        "Time (days)"
    )

    plt.ylabel(
        "Residual "
        "(Experimental - Model)"
    )


    plt.title(
        f"Figure 2b - {guide_name}: "
        f"Repeated-Cutting Residuals"
    )


    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()


    plt.savefig(
        "plots/repeated_cutting/"
        "figure2b/"
        f"figure2b_{safe_name}_"
        "residuals.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # --------------------------------------------------------
    # Return guide results
    # --------------------------------------------------------

    return {
        "guide": guide_name,
        "n": n,
        "c0": c0_fit,
        "lambda": LAMBDA_FIXED,
        "kp": kp_fit,
        "ke": ke_fit,
        "repair_timescale":
            repair_timescale,
        "cas9_timescale":
            cas9_timescale,
        "timescale_ratio":
            timescale_ratio,
        "edit_probability":
            edit_probability,
        "rmse": rmse,
        "aic": aic,
        "boundary_parameters": (
            ", ".join(
                boundary_parameters
            )
            if boundary_parameters
            else "None"
        )
    }


# ============================================================
# 10. Fit every Figure 2b guide separately
# ============================================================

guides = sorted(
    fig2b[
        "guide"
    ]
    .dropna()
    .unique()
)


all_results = []


for guide in guides:

    result = fit_guide(
        guide
    )

    all_results.append(
        result
    )


# ============================================================
# 11. Final standard-bound comparison table
# ============================================================

results_df = pd.DataFrame(
    all_results
)


print("\n")
print("=" * 100)
print(
    "FIGURE 2b REPEATED-CUTTING "
    "FINAL COMPARISON"
)
print("=" * 100)


print(
    results_df.to_string(
        index=False
    )
)


# Save standard bound results

results_df.to_csv(
    "results/"
    "figure2b_repeated_cutting_results.csv",
    index=False
)


print(
    "\nSaved standard-bound "
    "parameter comparison to:"
)

print(
    "results/"
    "figure2b_repeated_cutting_results.csv"
)


# ============================================================
# 12. Repair-rate upper-bound profile
# ============================================================

print("\n")
print("=" * 100)
print(
    "REPAIR-RATE BOUND PROFILE"
)
print("=" * 100)


repair_bounds = [
    10.0,
    30.0,
    100.0,
    300.0
]


bound_profile_results = []


for guide_name in guides:

    guide_data = fig2b[
        fig2b["guide"]
        == guide_name
    ].copy()


    time_data = guide_data[
        "time_days"
    ].to_numpy(
        dtype=float
    )


    E_data = guide_data[
        "value"
    ].to_numpy(
        dtype=float
    )


    print("\n")
    print(
        "=" * 70
    )

    print(
        f"GUIDE: {guide_name}"
    )

    print(
        "=" * 70
    )


    for repair_bound in repair_bounds:

        test_lower_bounds = [
            1e-6,
            1e-6,
            1e-6
        ]

        test_upper_bounds = [
            10.0,
            repair_bound,
            repair_bound
        ]


        # Start repair rates at values that
        # remain safely inside every tested bound.
        test_initial_guess = [
            0.3,
            1.0,
            1.0
        ]


        result = least_squares(
            residuals_fixed_lambda,
            test_initial_guess,
            bounds=(
                test_lower_bounds,
                test_upper_bounds
            ),
            args=(
                time_data,
                E_data
            )
        )


        c0_test, kp_test, ke_test = (
            result.x
        )


        params_test = [
            c0_test,
            LAMBDA_FIXED,
            kp_test,
            ke_test
        ]


        prediction_test = (
            predict_replicates(
                params_test,
                time_data
            )
        )


        rss_test = np.sum(
            (
                E_data
                - prediction_test
            ) ** 2
        )


        rmse_test = np.sqrt(
            np.mean(
                (
                    E_data
                    - prediction_test
                ) ** 2
            )
        )


        n_test = len(
            E_data
        )

        k_test = 3


        aic_test = (
            n_test
            * np.log(
                rss_test / n_test
            )
            + 2 * k_test
        )


        repair_timescale_test = (
            1.0
            / (
                kp_test
                + ke_test
            )
        )


        cas9_timescale_test = (
            1.0
            / LAMBDA_FIXED
        )


        timescale_ratio_test = (
            cas9_timescale_test
            / repair_timescale_test
        )


        edit_probability_test = (
            ke_test
            / (
                kp_test
                + ke_test
            )
        )


        boundary_parameters_test = []
        
        parameter_names_test = [
            "c0",
            "kp",
            "ke"
        ]
        
        parameter_values_test = [
            c0_test,
            kp_test,
            ke_test
        ]
        
        
        for name, value, lower, upper in zip(
            parameter_names_test,
            parameter_values_test,
            test_lower_bounds,
            test_upper_bounds
        ):
        
            if np.isclose(
                value,
                lower,
                rtol=1e-4,
                atol=1e-8
            ):
        
                boundary_parameters_test.append(
                    f"{name} (lower)"
                )
        
            elif np.isclose(
                value,
                upper,
                rtol=1e-4,
                atol=1e-8
            ):
        
                boundary_parameters_test.append(
                    f"{name} (upper)"
                )
        
        
        boundary_text = (
            ", ".join(
                boundary_parameters_test
            )
            if boundary_parameters_test
            else "None"
        )

        print(
            f"Bound={repair_bound:6.1f} | "
            f"c0={c0_test:.6f} | "
            f"kp={kp_test:.6f} | "
            f"ke={ke_test:.6f} | "
            f"tau={repair_timescale_test:.6f} | "
            f"ratio={timescale_ratio_test:.2f} | "
            f"RMSE={rmse_test:.6f} | "
            f"AIC={aic_test:.4f} | "
            f"boundary={boundary_text}"
        )


        bound_profile_results.append({
            "guide":
                guide_name,
            "repair_upper_bound":
                repair_bound,
            "c0":
                c0_test,
            "lambda":
                LAMBDA_FIXED,
            "kp":
                kp_test,
            "ke":
                ke_test,
            "repair_timescale":
                repair_timescale_test,
            "cas9_timescale":
                cas9_timescale_test,
            "timescale_ratio":
                timescale_ratio_test,
            "edit_probability":
                edit_probability_test,
            "rmse":
                rmse_test,
            "aic":
                aic_test,
            "boundary_parameters":
                boundary_text
        })


# ============================================================
# 13. Save bound-profile results
# ============================================================

bound_profile_df = pd.DataFrame(
    bound_profile_results
)


bound_profile_df.to_csv(
    "results/"
    "figure2b_repeated_cutting_"
    "bound_profile.csv",
    index=False
)


print("\n")
print(
    "Saved repair-rate bound profile to:"
)

print(
    "results/"
    "figure2b_repeated_cutting_"
    "bound_profile.csv"
)


# ============================================================
# 14. Best bound-profile result for each guide
# ============================================================

best_rows = []


for guide_name in guides:

    guide_profile = (
        bound_profile_df[
            bound_profile_df[
                "guide"
            ] == guide_name
        ]
        .copy()
    )


    best_index = (
        guide_profile[
            "rmse"
        ].idxmin()
    )


    best_row = (
        bound_profile_df.loc[
            best_index
        ]
    )


    best_rows.append(
        best_row
    )


best_profile_df = pd.DataFrame(
    best_rows
)


print("\n")
print("=" * 100)
print(
    "BEST REPEATED-CUTTING "
    "BOUND-PROFILE RESULT BY GUIDE"
)
print("=" * 100)


columns_to_show = [
    "guide",
    "repair_upper_bound",
    "c0",
    "kp",
    "ke",
    "repair_timescale",
    "timescale_ratio",
    "rmse",
    "aic",
    "boundary_parameters"
]


print(
    best_profile_df[
        columns_to_show
    ].to_string(
        index=False
    )
)


best_profile_df.to_csv(
    "results/"
    "figure2b_repeated_cutting_"
    "best_profile.csv",
    index=False
)


print("\nSaved best profile results to:")

print(
    "results/"
    "figure2b_repeated_cutting_"
    "best_profile.csv"
)