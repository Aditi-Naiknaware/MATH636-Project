import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp


# ============================================================
# Repeated-Cutting CRISPR-Cas9 Model
# ============================================================

def repeated_cutting_ode(t, y, c0, lam, kp, ke):
    """
    ODE system for the repeated-cutting model.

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

    # Time-dependent Cas9 cutting activity
    c_t = c0 * np.exp(-lam * t)

    # Repeated-cutting ODE equations
    dUdt = -c_t * U

    # Broken DNA can come from cutting U or recutting P
    dBdt = c_t * (U + P) - (kp + ke) * B

    # Precisely repaired DNA can be cut again
    dPdt = kp * B - c_t * P

    # Error-prone repair produces permanent edits
    dEdt = ke * B

    return [dUdt, dBdt, dPdt, dEdt]


# ============================================================
# Solve the model
# ============================================================

def simulate_repeated_cutting(params, t_eval):

    c0, lam, kp, ke = params

    # Initially all target DNA is uncut
    y0 = [
        1.0,  # U
        0.0,  # B
        0.0,  # P
        0.0   # E
    ]

    solution = solve_ivp(
        repeated_cutting_ode,
        [0, np.max(t_eval)],
        y0,
        t_eval=t_eval,
        args=(c0, lam, kp, ke),
        method="RK45",
        rtol=1e-8,
        atol=1e-10
    )

    if not solution.success:
        raise RuntimeError(
            "ODE solver failed: "
            + solution.message
        )

    return solution


# ============================================================
# Initial test parameters
# ============================================================

# These values are ONLY for testing the implementation.
# They are not fitted biological estimates.

c0 = 0.5
lam = 0.1
kp = 0.05
ke = 0.10

params = [
    c0,
    lam,
    kp,
    ke
]


# ============================================================
# Simulate for 30 days
# ============================================================

t = np.linspace(
    0,
    30,
    500
)

solution = simulate_repeated_cutting(
    params,
    t
)

U = solution.y[0]
B = solution.y[1]
P = solution.y[2]
E = solution.y[3]


# ============================================================
# DNA conservation check
# ============================================================

total_DNA = U + B + P + E

conservation_error = np.max(
    np.abs(total_DNA - 1.0)
)


print("====================================")
print("REPEATED-CUTTING MODEL TEST")
print("====================================")

print(
    f"Maximum conservation error = "
    f"{conservation_error:.3e}"
)


print("\nFinal state at day 30:")

print(
    f"U(30) = {U[-1]:.4f}"
)

print(
    f"B(30) = {B[-1]:.4f}"
)

print(
    f"P(30) = {P[-1]:.4f}"
)

print(
    f"E(30) = {E[-1]:.4f}"
)


# ============================================================
# Timescales
# ============================================================

repair_timescale = (
    1.0 / (kp + ke)
)

cas9_timescale = (
    1.0 / lam
)


print(
    f"\nRepair timescale = "
    f"{repair_timescale:.4f} days"
)

print(
    f"Cas9 persistence timescale = "
    f"{cas9_timescale:.4f} days"
)


# ============================================================
# Permanent-edit probability per repair event
# ============================================================

p_edit = (
    ke / (kp + ke)
)

print(
    f"Permanent-edit probability "
    f"per repair event = {p_edit:.4f}"
)


# ============================================================
# Plot model states
# ============================================================

plt.figure(
    figsize=(9, 6)
)

plt.plot(
    t,
    U,
    label="Uncut U(t)"
)

plt.plot(
    t,
    B,
    label="Broken B(t)"
)

plt.plot(
    t,
    P,
    label="Precisely repaired P(t)"
)

plt.plot(
    t,
    E,
    label="Permanently edited E(t)"
)


plt.xlabel(
    "Time (days)"
)

plt.ylabel(
    "Fraction of target DNA"
)

plt.title(
    "Repeated-Cutting CRISPR-Cas9 Model"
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
    "plots/repeated_cutting/repeated_cutting_states.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# Plot Cas9 cutting activity
# ============================================================

cas9_activity = (
    c0
    * np.exp(-lam * t)
)


plt.figure(
    figsize=(8, 5)
)

plt.plot(
    t,
    cas9_activity
)

plt.xlabel(
    "Time (days)"
)

plt.ylabel(
    "Effective cutting rate c(t)"
)

plt.title(
    "Cas9 Cutting Activity - Repeated-Cutting Model"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(
    "plots/repeated_cutting/repeated_cutting_cas9_activity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "\nPlots saved:"
)

print(
    "plots/repeated_cutting/"
    "repeated_cutting_states.png"
)

print(
    "plots/repeated_cutting/"
    "repeated_cutting_cas9_activity.png"
)

