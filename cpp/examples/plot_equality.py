#!/usr/bin/env python3
"""Resumen grafico de equality_results.csv (A=BP articulo, B=GBP/PTC, exacta).

Uso:
    .venv/bin/python examples/plot_equality.py [csv] [outdir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def series(df, grupo, key, value):
    out = []
    for _, r in df[df["grupo"] == grupo].iterrows():
        out.append((r["N"], r[value], r[key]))
    return out


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else "equality_results.csv"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "figs"
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(csv)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # (1) Iteraciones medias de A (B identico)
    ax = axes[0]
    for grupo, marker in [("tree", "o"), ("rrg4", "s")]:
        sub = df[df["grupo"] == grupo]
        for tag, g in sub.groupby("xi" if grupo == "tree" else "lambda"):
            g = g.sort_values("N")
            ax.plot(g["N"], g["itA"], marker=marker, label=f"{grupo} ({tag})")
    ax.set_xlabel("N")
    ax.set_ylabel("iteraciones medias (A)")
    ax.set_title("Convergencia: iteraciones")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (2) top1 (A; B identico; exacta en grupo exact)
    ax = axes[1]
    for grupo in ["tree", "rrg4", "exact"]:
        sub = df[df["grupo"] == grupo].sort_values("N")
        if sub.empty:
            continue
        ax.plot(sub["N"], sub["top1A"], marker="o", label=f"{grupo} A")
    ex = df[(df["grupo"] == "exact") & (df["exact"] > 0)]
    if not ex.empty:
        ax.plot(ex["N"], ex["top1E"], marker="x", linestyle="none",
                label="exacta")
    ax.set_xlabel("N")
    ax.set_ylabel("top1 (fraccion)")
    ax.set_title("Recuperacion del origen (top1)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (3) rango normalizado (0 = mejor)
    ax = axes[2]
    for grupo in ["tree", "rrg4", "exact"]:
        sub = df[df["grupo"] == grupo].sort_values("N")
        if sub.empty:
            continue
        ax.plot(sub["N"], sub["nrankA"], marker="o", label=f"{grupo} A")
    ex = df[(df["grupo"] == "exact") & (df["exact"] > 0)]
    if not ex.empty:
        ax.plot(ex["N"], ex["nrankE"], marker="x", linestyle="none",
                label="exacta")
    ax.set_xlabel("N")
    ax.set_ylabel("rango normalizado (0 mejor)")
    ax.set_title("Rango normalizado del origen")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("A = BP articulo, B = GBP/PTC (sin t').  A=B en todos los casos.")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "equality_summary.png"), dpi=150)
    plt.close(fig)

    # Convergencia: convA y convB (deberian ser 1)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for grupo in df["grupo"].unique():
        sub = df[df["grupo"] == grupo].sort_values("N")
        ax.plot(sub["N"], sub["convA"], marker="o", label=f"{grupo} convA")
    ax.set_xlabel("N")
    ax.set_ylabel("fraccion convergida")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Convergencia de A (B identico)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "equality_convergence.png"), dpi=150)
    plt.close(fig)

    print("Figuras escritas en", outdir)


if __name__ == "__main__":
    main()
