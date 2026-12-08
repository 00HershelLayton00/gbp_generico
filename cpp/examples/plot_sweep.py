#!/usr/bin/env python3
"""Graficos del barrido A=BP articulo, B=GBP/PTC, exacta.

Uso:
    .venv/bin/python examples/plot_sweep.py [csv] [outdir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name), dpi=150)
    plt.close(fig)


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else "sweep_results.csv"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "figs"
    os.makedirs(outdir, exist_ok=True)

    df = pd.read_csv(csv)
    df["has_exact"] = df["has_exact"].astype(bool)
    types = sorted(df["type"].unique())

    # A vs B (R1): deberia ser ~0 en todos los casos.
    g = df.groupby(["type", "n"])["dAB_max"].agg(["mean", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    for t in types:
        sub = g[g["type"] == t]
        ax.plot(sub["n"], sub["mean"], marker="o", label=t)
    ax.set_xlabel("n")
    ax.set_ylabel("media de max |P_t(A) - P_t(B)|")
    ax.set_title("BP del articulo vs GBP/PTC (nivel R1)")
    if float(g["max"].max()) < 1e-9:
        ax.set_ylim(-1e-9, 1e-9)
        ax.text(0.5, 0.55, "todos los casos: identidad exacta (diff 0)",
                transform=ax.transAxes, ha="center", color="tab:green")
    else:
        ax.set_yscale("symlog", linthresh=1e-9)
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, outdir, "dAB_vs_n.png")

    # Error de R1 frente a la exacta (solo casos donde se calculo la exacta).
    ex = df[df["has_exact"]]
    if not ex.empty:
        g = ex.groupby(["type", "n"])["dAE_max"].agg(["mean", "max", "count"]).reset_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        for t in types:
            sub = g[g["type"] == t]
            if sub.empty:
                continue
            ax.plot(sub["n"], sub["mean"], marker="o",
                    label=f"{t} (casos: {int(sub['count'].sum())})")
        ax.set_xlabel("n")
        ax.set_ylabel("media de max |P_t(R1) - P_t(exacta)|")
        ax.set_title("Error de R1 frente a la exacta (solo casos con exacta)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        save(fig, outdir, "dAE_vs_n.png")

    # Iteraciones medias hasta converger.
    g = df.groupby(["type", "n"])[["itA", "itB"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    for t in types:
        sub = g[g["type"] == t]
        ax.plot(sub["n"], sub["itA"], marker="o", label=f"{t}")
    ax.set_xlabel("n")
    ax.set_ylabel("iteraciones medias (A)")
    ax.set_title("Iteraciones hasta converger")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, outdir, "iters_vs_n.png")

    print("Figuras escritas en", outdir)


if __name__ == "__main__":
    main()
