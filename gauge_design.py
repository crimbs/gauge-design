# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "fonttools==4.64.0",
#     "matplotlib==3.11.1",
#     "numpy==2.5.2",
#     "scipy==1.18.1",
#     "tueplots==0.2.4",
# ]
# ///
"""Reproduce Gauge Freedom as a Numerical Design Variable in Generative Dynamics.

Run all experiments with uv run gauge_design.py. Use --help for individual
experiments. No external datasets or TeX installation are required.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator
from numpy.polynomial import Polynomial
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import sem
from tueplots import bundles


def fitted_order(steps, errors):
    # Omit errors at the floating-point floor before fitting the log-log slope.
    keep = errors > 2e-14
    return np.polyfit(np.log(1 / steps[keep]), np.log(errors[keep]), 1)[0]


def exact_rotation(R, h, cp):
    # On the paper's grid the positive root lies within 0.15 of its limit.
    def defect(c):
        return abs(R(h * (-1 + 1j * c))) ** 2 - math.exp(-2 * h)

    return brentq(defect, cp - 0.15, cp + 0.15, xtol=1e-14, rtol=1e-13)


def runge_kutta(figures):
    """Figures 1(a) and 3. Compare the fixed rotation with the exact one-step root."""
    steps = np.array([8, 12, 16, 24, 32, 48, 64, 96, 128])
    sizes = 1 / steps
    orders, branch = {}, {}
    _, error_plot = plt.subplots(figsize=PANEL_FIGSIZE)
    _, root_plot = plt.subplots()

    for p in range(1, 5):
        R = Polynomial([1 / math.factorial(k) for k in range(p + 1)])
        cp = math.tan(math.pi / (2 * (p + 1)))
        label = f"$p={p}$"
        row = {"c_p": cp}
        for c, key, style in [(0, "zero_gauge_order", "--o"), (cp, "fixed_gauge_order", "-s")]:
            # One step scales the covariance by |R(h(-1 + ic))|².
            multiplier = np.abs(R(sizes * (-1 + 1j * c))) ** 2
            errors = np.abs(multiplier**steps - math.exp(-2))
            row[key] = fitted_order(steps, errors)
            error_plot.loglog(
                steps, errors, style, color=COLOURS[p - 1], ms=3, label=label if c else None
            )
        orders[str(p)] = row

        roots = [exact_rotation(R, h, cp) for h in sizes]
        branch[str(p)] = {"limit": cp, "h": sizes.tolist(), "c_h": roots}
        root_plot.plot(sizes, roots, ms=3, label=label)

    save(error_plot, figures / "rk_order.pdf", "steps $N$", "covariance error", steps[::2])
    save(
        root_plot,
        figures / "rk_exact_branch.pdf",
        "step size $h$",
        r"exact gauge $\omega_h/\lambda$",
    )
    return {"orders": orders, "exact_branch": branch}


TARGET = np.diag([9.0, 0.1])
I2 = np.eye(2)
J = np.array([[0, 1], [-1, 0]])


def velocity(t, a, omega):
    """Section 4. Set both parameters to zero for the regression optimum."""
    S = (1 - t) ** 2 * I2 + t**2 * TARGET
    C = t * TARGET - (1 - t) * I2
    precision = np.linalg.inv(S)
    return (1 + a * (1 - t)) * (C @ precision) - omega * J @ precision


def endpoint_error(method, steps, a=0.0, omega=0.0):
    h = 1 / steps
    cov = I2
    for k in range(steps):
        t = k * h
        M = velocity(t, a, omega)
        if method == "euler":
            P = I2 + h * M
        else:
            next_M = velocity(t + h, a, omega)
            P = I2 + 0.5 * h * (M + next_M + h * next_M @ M)
        cov = P @ cov @ P.T

    # Squared Wasserstein distance for centred Gaussians. The target is diagonal.
    root = np.sqrt(TARGET)
    middle = root @ cov @ root
    eigenvalues = np.linalg.eigvalsh((middle + middle.T) / 2)
    return np.trace(cov) + np.trace(TARGET) - 2 * np.sqrt(eigenvalues.clip(min=0)).sum()


def minimise(error, bounds):
    fit = minimize_scalar(error, bounds=bounds, method="bounded", options={"xatol": 1e-13})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x, fit.fun


def compare_fields(method, budget, steps):
    a, rescaled = minimise(lambda a: endpoint_error(method, steps, a=a), (-2, 5))
    omega, rotated = minimise(lambda w: endpoint_error(method, steps, omega=w), (-5, 5))
    return dict(
        nsteps=steps,
        nfe=budget,
        baseline=endpoint_error(method, steps),
        clock_param=a,
        clock_error=rescaled,
        gauge_param=omega,
        gauge_error=rotated,
    )


def flow_matching(figures):
    """Figures 1(b) and 4. Tune each parameter separately at equal solver cost."""
    budgets = [8, 16, 32, 64, 128]
    results = {}
    for method, cost in [("euler", 1), ("heun", 2)]:
        rows = [compare_fields(method, budget, budget // cost) for budget in budgets]
        results[method] = rows
        _, ax = plt.subplots(figsize=PANEL_FIGSIZE if method == "euler" else None)
        for key, label in [
            ("baseline", "baseline"),
            ("clock_error", "rescaling"),
            ("gauge_error", "gauge"),
        ]:
            ax.loglog(budgets, [row[key] for row in rows], label=label)
        save(
            ax,
            figures / f"flow_matching_{method}.pdf",
            "field evaluations (NFE)",
            r"endpoint $W_2^2$",
            budgets,
            3,
        )

    first = results["euler"][0]
    np.testing.assert_allclose(
        [first["baseline"], first["clock_error"], first["gauge_error"]],
        [0.38345358848725475, 0.04013174609461956, 7.904760582988501e-6],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        [first["clock_param"], abs(first["gauge_param"])], [0.8182411, 1.5907113], atol=2e-5
    )
    return results


def finite_state(figures):
    """Figure 2. Compare four Euler updates on the same 20 random chains."""
    rng = np.random.default_rng(12345)
    steps = np.array([8, 16, 32, 64, 128, 256, 512])
    labels = ["plain Euler", r"fixed $\gamma=4$", r"$h\gamma=0.25$", r"$h\gamma=1$"]
    errors = np.empty((len(labels), 20, len(steps)))
    identity = np.eye(8)
    for trial in range(20):
        Q = rng.exponential(size=(8, 8))
        np.fill_diagonal(Q, 0)
        Q /= Q.sum(axis=1, keepdims=True)
        np.fill_diagonal(Q, -Q.sum(axis=1))
        initial = rng.dirichlet(np.ones(8))
        target = initial @ expm(Q)

        for j, n in enumerate(steps):
            h = 1 / int(n)
            # All four updates use the same exact marginal at each grid point.
            states = [initial] * 4
            rates = [0, 4, 0.25 / h, 1 / h]
            for k in range(n):
                marginal = initial @ expm((k * h) * Q)
                K = marginal - identity
                for i, gamma in enumerate(rates):
                    states[i] = states[i] @ (identity + h * (Q + gamma * K))
            errors[:, trial, j] = [np.linalg.norm(q - target) for q in states]

    _, ax = plt.subplots()
    results = {}
    for i, label in enumerate(labels):
        slopes = [fitted_order(steps, e) for e in errors[i]]
        mean = errors[i].mean(axis=0)
        results[label] = dict(
            mean_order=np.mean(slopes),
            se_order=sem(slopes),
            mean_error=mean.tolist(),
        )
        ax.loglog(steps, mean, label=label)
    save(ax, figures / "finite_state.pdf", "Euler steps", r"mean terminal $\ell_2$ error", steps, 0)
    return results


# Okabe--Ito colours. Each Runge--Kutta order shares a colour across both panels.
COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
PLOT_STYLE = bundles.jmlr2001(rel_width=0.62, nrows=1, ncols=1) | {
    "axes.prop_cycle": plt.cycler(color=COLOURS, marker=["o", "s", "^", "D"]),
    "lines.linewidth": 1.1,
    "lines.markersize": 3.5,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "text.usetex": False,
    "mathtext.fontset": "dejavuserif",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

PANEL_FIGSIZE = bundles.jmlr2001(rel_width=0.48, nrows=1, ncols=1)["figure.figsize"]


def save(ax, path, xlabel, ylabel, ticks=None, columns=4):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if ticks is not None:
        ax.set_xticks(ticks, labels=[str(n) for n in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
    if columns:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncols=columns,
            handlelength=1.25,
            handletextpad=0.35,
            columnspacing=0.85,
            borderaxespad=0.15,
            borderpad=0.15,
        )
    else:
        ax.legend(fontsize=8, loc="lower left")
    ax.figure.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(ax.figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="run all three experiments (default)")
    experiments = {
        "runge_kutta": runge_kutta,
        "flow_matching": flow_matching,
        "finite_state": finite_state,
    }
    for name, run in experiments.items():
        parser.add_argument("--" + name.replace("_", "-"), action="store_true", help=run.__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="parent of figures/ and results/ (default: current directory)",
    )
    args = parser.parse_args()

    selected = [name for name in experiments if getattr(args, name)]
    if args.all or not selected:
        selected = list(experiments)

    figures = args.output_dir / "figures"
    summaries = args.output_dir / "results"
    figures.mkdir(parents=True, exist_ok=True)
    summaries.mkdir(parents=True, exist_ok=True)
    plt.switch_backend("Agg")
    with plt.rc_context(PLOT_STYLE):
        results = {name: experiments[name](figures) for name in selected}

    stem = "summary" if len(selected) == len(experiments) else "-".join(selected)
    summary_path = summaries / f"{stem}.json"
    summary_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote figures to {figures} and results to {summary_path}")
    if "flow_matching" in results:
        d8 = results["flow_matching"]["euler"][0]
        print("Eight-step Euler:")
        print(f"  baseline W2^2 = {d8['baseline']:.6g}")
        print(f"  best rescaling: a={d8['clock_param']:.6f}, W2^2={d8['clock_error']:.6g}")
        print(f"  best gauge: omega={d8['gauge_param']:.6f}, W2^2={d8['gauge_error']:.6g}")


if __name__ == "__main__":
    main()
