"""
Leading-order (LO) DGLAP evolution of gluon and quark-singlet PDFs.

Dependencies:
    pip install numpy scipy matplotlib

Fixed n_f = 3, toy input. Evolves the coupled singlet/gluon equations from
Q = 1 GeV to Q = 10 GeV, plots the PDFs, checks momentum conservation and
cross-checks the result against the exact Mellin-space solution.

Variables
---------
The code evolves F(x) = x f(x), for which the DGLAP equations read

    dF_i(x)/dln(Q^2) = alpha_s/(2 pi) * sum_j  int_x^1 dz P_ij(z) F_j(x/z)

"Sigma" is the sum of all quarks AND antiquarks.

Limitations: no heavy-quark thresholds, no NLO corrections, and no fit to
experimental data. One-loop QCD at Q = 1 GeV is not quantitatively reliable.
The optional LHAPDF comparison is illustrative only.
"""

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import simpson, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.special import beta as beta_function
from scipy.special import lambertw

# --------------------------- Configuration ---------------------------

Q_VALUES = [1.0, 2.0, 5.0, 10.0]  # GeV; first is the input scale
NF = 3
CF, CA, TR = 4.0 / 3.0, 3.0, 0.5
BETA0 = 11.0 * CA / 3.0 - 4.0 * TR * NF / 3.0
LAMBDA_QCD_GEV = 0.2

X_MIN = 1.0e-5
N_X = 200          # x-grid points
N_QUADRATURE = 200  # Gauss-Legendre points per convolution
GRID_C = 4.0        # grid is uniform in ln(x) + GRID_C*x

# Input shapes  x f(x, Q0^2) = A * x^a * (1-x)^b
GLUON_MOMENTUM = 0.45
GLUON_A, GLUON_B = 0.8, 5.0      # g     ~ x^-0.2 (1-x)^5
SINGLET_A, SINGLET_B = 0.7, 3.0  # Sigma ~ x^-0.3 (1-x)^3
SINGLET_MOMENTUM = 1.0 - GLUON_MOMENTUM  # momentum sum rule

# Optional comparison; requires LHAPDF and the PDF set below.
COMPARE_WITH_LHAPDF = False
LHAPDF_SET_NAME = "NNPDF40_lo_as_01180"
LHAPDF_MEMBER = 0

# ------------------------------ Inputs -------------------------------

# Momentum sum rule: int_0^1 x f dx = A * B(a+1, b+1) = momentum fraction
A_G = GLUON_MOMENTUM / beta_function(GLUON_A + 1.0, GLUON_B + 1.0)
A_S = SINGLET_MOMENTUM / beta_function(SINGLET_A + 1.0, SINGLET_B + 1.0)


def initial_x_gluon(x):
    return A_G * x**GLUON_A * (1.0 - x) ** GLUON_B


def initial_x_singlet(x):
    return A_S * x**SINGLET_A * (1.0 - x) ** SINGLET_B


def alpha_s(Q2):
    """One-loop running coupling with fixed n_f."""
    return 4.0 * np.pi / (BETA0 * np.log(Q2 / LAMBDA_QCD_GEV**2))


# ------------------------------- Grid --------------------------------

def grid_variable(x):
    return np.log(x) + GRID_C * x


def make_grid(n_x):
    """Logarithmic spacing at small x, close to linear at large x."""
    s = np.linspace(grid_variable(X_MIN), grid_variable(1.0), n_x)
    x = np.real(lambertw(GRID_C * np.exp(s))) / GRID_C
    x[0], x[-1] = X_MIN, 1.0
    return s, x


# ------------------------- Splitting kernels -------------------------

def build_evolution_matrix(n_x, n_quad):
    """
    Return (x, M) such that M @ [F_Sigma, F_g] is the DGLAP convolution.

    F is interpolated with a cubic spline, which is linear in the grid
    values, so every convolution is a matrix that only has to be built once.

    For a plus distribution integrated from x (not from 0):

        int_x^1 dz h(z)/(1-z)_+ =
            int_x^1 dz [h(z) - h(1)]/(1-z)  +  h(1) ln(1-x)

    The ln(1-x) term is required for momentum conservation.
    """
    s, x = make_grid(n_x)
    basis = CubicSpline(s, np.eye(n_x))  # basis(s) -> (len(s), n_x)
    nodes, weights = leggauss(n_quad)

    qq, qg, gq, gg = (np.zeros((n_x, n_x)) for _ in range(4))

    # The last row (x = 1) stays zero because the PDFs vanish there.
    for i in range(n_x - 1):
        # Integrate in u = ln z to resolve the small-z region.
        half = -0.5 * np.log(x[i])
        z = np.exp(half * (nodes - 1.0))
        w = half * weights * z
        phi = basis(np.clip(grid_variable(x[i] / z), s[0], s[-1]))
        delta = np.zeros(n_x)
        delta[i] = 1.0
        log_term = np.log1p(-x[i])

        # P_qq = CF [ (1+z^2)/(1-z)_+  +  3/2 delta(1-z) ]
        plus = (w / (1 - z)) @ ((1 + z**2)[:, None] * phi - 2 * delta)
        qq[i] = CF * (plus + (2 * log_term + 1.5) * delta)

        # P_qg = 2 n_f TR [ z^2 + (1-z)^2 ]
        qg[i] = (w * 2 * NF * TR * (z**2 + (1 - z) ** 2)) @ phi

        # P_gq = CF [ 1 + (1-z)^2 ] / z
        gq[i] = (w * CF * (1 + (1 - z) ** 2) / z) @ phi

        # P_gg = 2 CA [ z/(1-z)_+ + (1-z)/z + z(1-z) ] + beta0/2 delta(1-z)
        plus = (w / (1 - z)) @ (z[:, None] * phi - delta)
        regular = (w * ((1 - z) / z + z * (1 - z))) @ phi
        gg[i] = 2 * CA * (plus + regular + log_term * delta) + 0.5 * BETA0 * delta

    return x, np.block([[qq, qg], [gq, gg]])


# ----------------------------- Evolution -----------------------------

def evolve(n_x=N_X, n_quad=N_QUADRATURE):
    """Solve the coupled equations in t = ln(Q^2)."""
    x, matrix = build_evolution_matrix(n_x, n_quad)
    state0 = np.concatenate((initial_x_singlet(x), initial_x_gluon(x)))
    t_values = np.log(np.square(Q_VALUES))

    def rhs(t, state):
        return alpha_s(np.exp(t)) / (2 * np.pi) * (matrix @ state)

    solution = solve_ivp(
        rhs, (t_values[0], t_values[-1]), state0,
        method="DOP853", t_eval=t_values, rtol=1e-8, atol=1e-10,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    results = {
        Q: {"singlet": solution.y[:n_x, j], "gluon": solution.y[n_x:, j]}
        for j, Q in enumerate(Q_VALUES)
    }
    return x, results


# ------------------------------ Moments ------------------------------

def moment(x, F, N):
    """
    int_0^1 x^(N-1) f(x) dx = int_0^1 x^(N-2) F(x) dx.
    N = 2 is the momentum fraction. The region below X_MIN is estimated by
    continuing the power law F ~ x^p seen at the two smallest grid points.
    """
    s = grid_variable(x)
    dx_ds = x / (1 + GRID_C * x)
    inside = simpson(x ** (N - 2) * F * dx_ds, x=s)
    p = np.log(F[1] / F[0]) / np.log(x[1] / x[0])
    below = F[0] * x[0] ** (N - 1) / (N - 1 + p)
    return inside + below


def anomalous_dimensions(N):
    """Analytic LO Mellin transforms of the splitting functions, integer N."""
    harmonic = sum(1.0 / k for k in range(2, N + 1))
    qq = CF * (-0.5 + 1.0 / (N * (N + 1)) - 2.0 * harmonic)
    qg = 2 * NF * TR * (N**2 + N + 2) / (N * (N + 1) * (N + 2))
    gq = CF * (N**2 + N + 2) / ((N - 1) * N * (N + 1))
    gg = 2 * CA * (-1 / 12 + 1 / (N * (N - 1)) + 1 / ((N + 1) * (N + 2))
                   - harmonic) - 2 * NF * TR / 3
    return np.array([[qq, qg], [gq, gg]])


def exact_moments(N, Q):
    """Exact one-loop solution of the moment equations: (singlet, gluon)."""
    initial = np.array([
        A_S * beta_function(SINGLET_A + N - 1, SINGLET_B + 1),
        A_G * beta_function(GLUON_A + N - 1, GLUON_B + 1),
    ])
    L = 2.0 / BETA0 * np.log(alpha_s(Q_VALUES[0] ** 2) / alpha_s(Q**2))
    return expm(anomalous_dimensions(N) * L) @ initial


# ------------------------------- Checks ------------------------------

def print_checks(x, results):
    print("\nMomentum fractions (including small-x tail estimate):")
    print("  Q [GeV]     gluon    singlet      total")
    for Q in Q_VALUES:
        fg = moment(x, results[Q]["gluon"], 2)
        fs = moment(x, results[Q]["singlet"], 2)
        print(f"  {Q:7.2f}  {fg:8.5f}  {fs:9.5f}  {fg + fs:9.5f}")
    limit_g = 4 * CF / (4 * CF + NF)
    print(f"  Q -> infinity limit: gluon {limit_g:.3f}, "
          f"singlet {1 - limit_g:.3f}")

    print(f"\nNumerical vs exact Mellin moments at Q = {Q_VALUES[-1]:g} GeV:")
    print("  N        quantity   numerical       exact   rel. diff.")
    final = results[Q_VALUES[-1]]
    for N in (2, 3, 4):
        exact = exact_moments(N, Q_VALUES[-1])
        for name, value in zip(("singlet", "gluon"), exact):
            numeric = moment(x, final[name], N)
            print(f"  {N}  {name:>14}  {numeric:10.6f}  {value:10.6f}"
                  f"  {numeric / value - 1:+.1e}")


# ------------------------------- Plots -------------------------------

def plot_results(x, results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key, title, label in [
        (axes[0], "gluon", "Gluon", r"$x\,g(x,Q^2)$"),
        (axes[1], "singlet", "Quark singlet", r"$x\,\Sigma(x,Q^2)$"),
    ]:
        for Q in Q_VALUES:
            ax.plot(x, results[Q][key], label=f"Q = {Q:g} GeV")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 100)
        ax.set_xlabel(r"Momentum fraction $x$")
        ax.set_ylabel(label)
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle("Illustrative leading-order DGLAP evolution")
    fig.tight_layout()
    fig.savefig("dglap_pdfs.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 5))
    gluon = np.array([moment(x, results[Q]["gluon"], 2) for Q in Q_VALUES])
    quark = np.array([moment(x, results[Q]["singlet"], 2) for Q in Q_VALUES])
    ax.plot(Q_VALUES, gluon, "o-", label="Gluon")
    ax.plot(Q_VALUES, quark, "s-", label="Quark singlet")
    ax.plot(Q_VALUES, gluon + quark, "^-", label="Total")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"Scale $Q$ [GeV]")
    ax.set_ylabel("Momentum fraction")
    ax.set_title("Momentum sharing during DGLAP evolution")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("dglap_momentum.png", dpi=150)


# --------------------- Optional LHAPDF comparison --------------------

def compare_with_lhapdf(x, results):
    try:
        import lhapdf
    except ImportError as exc:
        raise ImportError(
            "LHAPDF Python bindings are unavailable. Install LHAPDF and "
            "its Python bindings, or leave COMPARE_WITH_LHAPDF=False."
        ) from exc

    pdf = lhapdf.mkPDF(LHAPDF_SET_NAME, LHAPDF_MEMBER)
    Q = Q_VALUES[-1]
    mask = (x >= pdf.xMin) & (x < 1.0)
    xs = x[mask]

    # xfxQ2 already returns x*f(x, Q^2). All active quark flavours are summed
    # (d, u, s, c, b at 10 GeV) because they all carry momentum.
    ref = {
        "gluon": np.array([pdf.xfxQ2(21, v, Q**2) for v in xs]),
        "singlet": np.array([
            sum(pdf.xfxQ2(pid, v, Q**2) + pdf.xfxQ2(-pid, v, Q**2)
                for pid in range(1, 6))
            for v in xs
        ]),
    }

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    for column, (key, title) in enumerate(
        [("gluon", "Gluon"), ("singlet", "Quark singlet")]
    ):
        toy = results[Q][key][mask]
        top, bottom = axes[:, column]
        top.loglog(xs, toy, label=f"Toy evolution (n_f={NF})")
        top.loglog(xs, ref[key], "--", label=LHAPDF_SET_NAME)
        top.set_ylim(1e-3, 100)
        top.set_title(f"{title}, Q = {Q:g} GeV")
        top.set_ylabel(r"$x f(x,Q^2)$")
        top.legend()
        # Ratio is shown only where the reference is not close to zero.
        ratio = np.divide(toy, ref[key], out=np.full_like(toy, np.nan),
                          where=ref[key] > 1e-3)
        bottom.semilogx(xs, ratio)
        bottom.axhline(1.0, color="black", lw=0.8)
        bottom.set_ylim(0, 2)
        bottom.set_ylabel("toy / reference")
        bottom.set_xlabel(r"Momentum fraction $x$")
    fig.tight_layout()
    fig.savefig("dglap_lhapdf_comparison.png", dpi=150)

    print("\nLHAPDF comparison is illustrative only: the toy input was not "
          "fitted to data and this solver uses fixed n_f=3.")


# ------------------------------- Main --------------------------------

def main():
    print(f"Coupled LO DGLAP: Q = {Q_VALUES[0]:g} -> {Q_VALUES[-1]:g} GeV, "
          f"n_f = {NF}")
    for Q in (Q_VALUES[0], Q_VALUES[-1]):
        print(f"alpha_s({Q:g} GeV) = {alpha_s(Q**2):.4f}")

    x, results = evolve()
    print_checks(x, results)
    plot_results(x, results)
    if COMPARE_WITH_LHAPDF:
        compare_with_lhapdf(x, results)
    plt.show()


if __name__ == "__main__":
    main()
