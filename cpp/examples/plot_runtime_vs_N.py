#!/usr/bin/env python3
"""Grafica runtime vs N para BP, GBP/PTC real optimizado y GBP/PTC real.

Uso:
    .venv/bin/python examples/plot_runtime_vs_N.py [csv] [outdir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else "runtime_vs_N.csv"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "figs"
    os.makedirs(outdir, exist_ok=True)

    df = pd.read_csv(csv)
    T = int(df["T"].iloc[0])
    k = int(df["k"].iloc[0])
    reps = int(df["rep"].max()) + 1

    styles = {
        "BP": ("BP (modelo efectivo)", "#1f77b4", "o"),
        "GBP_opt": ("GBP/PTC real optimizado", "#2ca02c", "s"),
        "GBP_real": ("GBP/PTC real (6 comp.)", "#d62728", "^"),
    }

    stats = (
        df.groupby(["N", "algorithm"])["seconds"]
        .agg(["mean", "std"])
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Panel lineal
    ax = axes[0]
    for alg, (label, color, marker) in styles.items():
        sub = stats[stats["algorithm"] == alg].sort_values("N")
        if sub.empty:
            continue
        ax.errorbar(
            sub["N"], sub["mean"], yerr=sub["std"], marker=marker,
            color=color, label=label, capsize=2, linewidth=1.5, markersize=5,
        )
    ax.set_xlabel("N")
    ax.set_ylabel("tiempo de ejecución (s)")
    ax.set_title("Escala lineal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel log-log con ajustes de pendiente
    ax = axes[1]
    slopes = {}
    for alg, (label, color, marker) in styles.items():
        sub = stats[stats["algorithm"] == alg].sort_values("N")
        if sub.empty:
            continue
        x = sub["N"].to_numpy(dtype=float)
        y = sub["mean"].to_numpy(dtype=float)
        ax.loglog(x, y, marker=marker, color=color, label=label,
                  linewidth=1.5, markersize=5)
        slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
        slopes[alg] = slope
        xf = np.geomspace(x.min(), x.max(), 100)
        ax.loglog(xf, np.exp(intercept) * xf ** slope, "--", color=color,
                  alpha=0.45, linewidth=1)
        ax.text(
            0.03, 0.94 - 0.08 * list(styles).index(alg),
            f"{label}: pendiente {slope:.2f}",
            transform=ax.transAxes, color=color, fontsize=8,
        )
    ax.set_xlabel("N")
    ax.set_ylabel("tiempo de ejecución (s)")
    ax.set_title("Log-log (ajuste de pendiente)")
    ax.grid(True, which="both", alpha=0.3)

    fig.suptitle(
        f"Coste computacional vs N (T={T}, k={k}, media de {reps} semillas)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(outdir, "runtime_vs_N.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)

    print("Pendientes log-log:", {a: round(s, 3) for a, s in slopes.items()})
    print("Figura escrita en", out)


if __name__ == "__main__":
    main()
