import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


# ============================================================
# 1. Repeated-cutting ODE model
# ============================================================

def repeated_cutting_ode(t, y, c0, lam, kp, ke):

    U, B, P, E = y

    c_t = c0 * np.exp(-lam * t)

    dUdt = -c_t * U

    # Broken DNA comes from cutting U and recutting P
    dBdt = (
        c_t * (U + P)
        - (kp + ke) * B
    )

    # Precise repair returns DNA to a cuttable state
    dPdt = (
        kp * B
        - c_t * P
    )

    # Error-prone repair produces permanent edits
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
# 3. Create output directory
# ============================================================

os.makedirs(
    "plots/repeated_cutting/figure2a",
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
# 5. Select Figure 2a neuronal B2Mg1 data
# ============================================================

fig2a = data[
    (data["experiment_id"] == "Figure_2a") &
    (data["cell_type"] == "neuron") &
    (data["guide"] == "B2Mg1")
].copy()


fig2a = fig2a.sort_values(
    ["time_days", "replicate"]
)


print("====================================")
print("FIGURE 2a REPEATED-CUTTING FIT")
print("====================================")

print(
    f"Number of observations = "
    f"{len(fig2a)}"
)


# ============================================================
# 6. Experimental summary
# ============================================================

summary = (
    fig2a
    .groupby("time_days")["value"]
    .agg(["mean", "std", "count"])
    .reset_index()
)


print("\nExperimental summary:")
print(summary)


# Replicate-level data used for fitting

time_data = fig2a[
    "time_days"
].to_numpy(dtype=float)

E_data = fig2a[
    "value"
].to_numpy(dtype=float)


# Summary data used for plotting

time_mean = summary[
    "time_days"
].to_numpy(dtype=float)

E_mean = summary[
    "mean"
].to_numpy(dtype=float)

E_sd = summary[
    "std"
].to_numpy(dtype=float)


# ============================================================
# 7. Fixed lambda
# ============================================================

# Estimated independently from neuron Cas9 abundance data

LAMBDA_FIXED = 0.078267


# ============================================================
# 8. Residual function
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

    E_model = np.array([
        prediction_lookup[t]
        for t in time_data
    ])

    return (
        E_model - E_data
    )


# ============================================================
# 9. Fit c0, kp, ke
# ============================================================

initial_guess = [
    0.5,
    0.05,
    0.10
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


c0_fit, kp_fit, ke_fit = fit.x

lam_fit = LAMBDA_FIXED


fitted_params = [
    c0_fit,
    lam_fit,
    kp_fit,
    ke_fit
]


# ============================================================
# 10. Predictions at experimental observations
# ============================================================

unique_times = np.sort(
    np.unique(time_data)
)


fitted_solution = simulate_model(
    fitted_params,
    unique_times
)


E_unique_prediction = (
    fitted_solution.y[3]
)


prediction_lookup = dict(
    zip(
        unique_times,
        E_unique_prediction
    )
)


E_prediction = np.array([
    prediction_lookup[t]
    for t in time_data
])


# ============================================================
# 11. Model statistics
# ============================================================

repair_timescale = (
    1.0 / (kp_fit + ke_fit)
)


cas9_timescale = (
    1.0 / lam_fit
)


edit_probability = (
    ke_fit / (kp_fit + ke_fit)
)


rmse = np.sqrt(
    np.mean(
        (E_data - E_prediction) ** 2
    )
)


n = len(E_data)

# c0, kp and ke estimated from editing data.
# lambda fixed independently.

k = 3


rss = np.sum(
    (E_data - E_prediction) ** 2
)


aic = (
    n * np.log(rss / n)
    + 2 * k
)


# ============================================================
# 12. Print fitted parameters
# ============================================================

print("\n")
print("====================================")
print("FITTED PARAMETERS")
print("====================================")


print(
    f"c0     = {c0_fit:.6f} per day"
)

print(
    f"lambda = {lam_fit:.6f} per day "
    f"(fixed)"
)

print(
    f"kp     = {kp_fit:.6f} per day"
)

print(
    f"ke     = {ke_fit:.6f} per day"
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
    f"Permanent-edit probability "
    f"per repair event = "
    f"{edit_probability:.4f}"
)


print(
    f"\nRMSE = {rmse:.6f}"
)

print(
    f"AIC = {aic:.4f}"
)


# ============================================================
# 13. Repeated-cutting timescale diagnostic
# ============================================================

ratio = (
    cas9_timescale
    / repair_timescale
)


print(
    f"\nCas9/repair timescale ratio = "
    f"{ratio:.4f}"
)


if lam_fit < (
    kp_fit + ke_fit
):

    print(
        "lambda < kp + ke: "
        "Cas9 persists longer than the "
        "characteristic repair timescale."
    )

else:

    print(
        "lambda >= kp + ke: "
        "Cas9 does not persist longer than "
        "the characteristic repair timescale."
    )


# ============================================================
# 14. Smooth trajectory
# ============================================================

t_smooth = np.linspace(
    0,
    max(time_data),
    500
)


smooth_solution = simulate_model(
    fitted_params,
    t_smooth
)


U = smooth_solution.y[0]
B = smooth_solution.y[1]
P = smooth_solution.y[2]
E = smooth_solution.y[3]


# ============================================================
# 15. Conservation check
# ============================================================

total_DNA = (
    U + B + P + E
)


conservation_error = np.max(
    np.abs(
        total_DNA - 1
    )
)


print(
    f"\nMaximum conservation error = "
    f"{conservation_error:.3e}"
)


# ============================================================
# 16. Boundary check
# ============================================================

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


if boundary_parameters:

    print(
        "WARNING: Boundary parameters: "
        + ", ".join(
            boundary_parameters
        )
    )

else:

    print(
        "No fitted parameters reached "
        "their fitting bounds."
    )


# ============================================================
# 17. Experimental data vs model
# ============================================================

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
    "Figure 2a: Experimental Data vs "
    "Repeated-Cutting Model"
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


plt.savefig(
    "plots/repeated_cutting/figure2a/"
    "figure2a_repeated_cutting_fit.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 18. Plot fitted states
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.plot(
    t_smooth,
    U,
    label="Uncut U(t)"
)

plt.plot(
    t_smooth,
    B,
    label="Broken B(t)"
)

plt.plot(
    t_smooth,
    P,
    label="Precisely repaired P(t)"
)

plt.plot(
    t_smooth,
    E,
    label="Edited E(t)"
)


plt.xlabel(
    "Time (days)"
)

plt.ylabel(
    "Fraction of target DNA"
)


plt.title(
    "Repeated-Cutting Model States - "
    "Figure 2a"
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


plt.savefig(
    "plots/repeated_cutting/figure2a/"
    "figure2a_repeated_cutting_states.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 19. Residual plot
# ============================================================

model_residuals = (
    E_data - E_prediction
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
    model_residuals,
    alpha=0.65
)


plt.xlabel(
    "Time (days)"
)

plt.ylabel(
    "Residual (Experimental - Model)"
)


plt.title(
    "Repeated-Cutting Residuals - "
    "Figure 2a"
)


plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "plots/repeated_cutting/figure2a/"
    "figure2a_repeated_cutting_residuals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nPlots saved:")

print(
    "plots/repeated_cutting/figure2a/"
    "figure2a_repeated_cutting_fit.png"
)

print(
    "plots/repeated_cutting/figure2a/"
    "figure2a_repeated_cutting_states.png"
)

print(
    "plots/repeated_cutting/figure2a/"
    "figure2a_repeated_cutting_residuals.png"
)


# ============================================================
# 20. Multi-start fitting check
# ============================================================

print("\n")
print("====================================")
print("MULTI-START FITTING CHECK")
print("====================================")


starting_points = [
    [0.1, 0.01, 0.01],
    [0.5, 0.05, 0.10],
    [1.0, 0.10, 0.20],
    [0.2, 1.00, 1.00],
    [1.0, 5.00, 5.00],
    [5.0, 1.00, 5.00],
    [5.0, 5.00, 1.00],
    [9.0, 9.00, 9.00]
]


for guess in starting_points:

    result = least_squares(
        residuals_fixed_lambda,
        guess,
        bounds=(
            lower_bounds,
            upper_bounds
        ),
        args=(
            time_data,
            E_data
        )
    )


    c0_test, kp_test, ke_test = (
        result.x
    )


    test_params = [
        c0_test,
        LAMBDA_FIXED,
        kp_test,
        ke_test
    ]


    unique_times_test = np.sort(
        np.unique(time_data)
    )


    test_solution = simulate_model(
        test_params,
        unique_times_test
    )


    lookup = dict(
        zip(
            unique_times_test,
            test_solution.y[3]
        )
    )


    prediction = np.array([
        lookup[t]
        for t in time_data
    ])


    rmse_test = np.sqrt(
        np.mean(
            (E_data - prediction) ** 2
        )
    )


    print(
        f"\nInitial guess: {guess}"
    )

    print(
        f"c0 = {c0_test:.6f}, "
        f"kp = {kp_test:.6f}, "
        f"ke = {ke_test:.6f}"
    )

    print(
        f"RMSE = {rmse_test:.6f}"
    )


    at_bounds = []


    test_parameter_names = [
        "c0",
        "kp",
        "ke"
    ]

    test_parameter_values = [
        c0_test,
        kp_test,
        ke_test
    ]


    for name, value, lower, upper in zip(
        test_parameter_names,
        test_parameter_values,
        lower_bounds,
        upper_bounds
    ):

        if np.isclose(
            value,
            lower,
            rtol=1e-4,
            atol=1e-8
        ):

            at_bounds.append(
                f"{name} (lower)"
            )

        elif np.isclose(
            value,
            upper,
            rtol=1e-4,
            atol=1e-8
        ):

            at_bounds.append(
                f"{name} (upper)"
            )


    if at_bounds:

        print(
            "Boundary parameters: "
            + ", ".join(
                at_bounds
            )
        )

    else:

        print(
            "No parameters at fitting bounds."
        )


# ============================================================
# 21. Repair-rate upper-bound profile diagnostic
# ============================================================

print("\n")
print("====================================")
print("REPAIR-RATE BOUND PROFILE")
print("====================================")


repair_upper_bounds = [
    10.0,
    30.0,
    100.0,
    300.0
]


for repair_bound in repair_upper_bounds:

    test_lower_bounds = [
        1e-6,   # c0
        1e-6,   # kp
        1e-6    # ke
    ]

    test_upper_bounds = [
        10.0,           # c0
        repair_bound,   # kp
        repair_bound    # ke
    ]


    result = least_squares(
        residuals_fixed_lambda,
        [0.3, 1.0, 1.0],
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


    test_params = [
        c0_test,
        LAMBDA_FIXED,
        kp_test,
        ke_test
    ]


    unique_times_test = np.sort(
        np.unique(time_data)
    )


    solution_test = simulate_model(
        test_params,
        unique_times_test
    )


    prediction_lookup = dict(
        zip(
            unique_times_test,
            solution_test.y[3]
        )
    )


    prediction_test = np.array([
        prediction_lookup[t]
        for t in time_data
    ])


    rss_test = np.sum(
        (E_data - prediction_test) ** 2
    )


    rmse_test = np.sqrt(
        np.mean(
            (E_data - prediction_test) ** 2
        )
    )


    aic_test = (
        len(E_data)
        * np.log(
            rss_test / len(E_data)
        )
        + 2 * 3
    )


    repair_timescale_test = (
        1.0
        / (kp_test + ke_test)
    )


    bound_status = []


    profile_parameter_names = [
        "c0",
        "kp",
        "ke"
    ]

    profile_parameter_values = [
        c0_test,
        kp_test,
        ke_test
    ]


    for name, value, lower, upper in zip(
        profile_parameter_names,
        profile_parameter_values,
        test_lower_bounds,
        test_upper_bounds
    ):

        if np.isclose(
            value,
            lower,
            rtol=1e-4,
            atol=1e-8
        ):

            bound_status.append(
                f"{name} (lower)"
            )

        elif np.isclose(
            value,
            upper,
            rtol=1e-4,
            atol=1e-8
        ):

            bound_status.append(
                f"{name} (upper)"
            )


    boundary_text = (
        ", ".join(bound_status)
        if bound_status
        else "None"
    )


    print(
        f"\nRepair upper bound = "
        f"{repair_bound:.1f}"
    )

    print(
        f"c0 = {c0_test:.6f}"
    )

    print(
        f"kp = {kp_test:.6f}"
    )

    print(
        f"ke = {ke_test:.6f}"
    )

    print(
        f"Repair timescale = "
        f"{repair_timescale_test:.6f} days"
    )

    print(
        f"RMSE = {rmse_test:.6f}"
    )

    print(
        f"AIC = {aic_test:.4f}"
    )

    print(
        f"Boundary parameters = "
        f"{boundary_text}"
    )