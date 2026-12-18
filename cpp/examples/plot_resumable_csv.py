#!/usr/bin/env python3
"""Grafica un CSV de patient_zero_resumable (formato largo).

Uso:
    .venv/bin/python examples/plot_resumable_csv.py <csv> [outdir]

Genera, en outdir (por defecto plots_<nombre_csv>/):
  - hit_vs_lambda.png
  - rank_vs_lambda.png
  - hit_vs_NIR.png
  - rank_vs_NIR.png
  - convergence_vs_lambda.png
  - seconds_vs_lambda.png
Ademas imprime una tabla resumen agrupada por (N, lambda, algoritmo).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Uso: plot_resumable_csv.py <csv> [outdir]")
    csv_path = Path(sys.argv[1])
    if len(sys.argv) > 2:
        outdir = Path(sys.argv[2])
    else:
        outdir = csv_path.parent / ("plots_" + csv_path.stem)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path, on_bad_lines="skip")
    required = {"N", "lambda", "algorithm", "N_IR", "nrank", "top1",
                "converged", "iters", "seconds"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise SystemExit(f"Faltan columnas en el CSV: {sorted(missing_cols)}")
    if df.empty:
        raise SystemExit("CSV vacio")

    for c in ["N", "lambda", "N_IR", "nrank", "top1", "converged",
              "iters", "seconds"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["N", "lambda", "algorithm", "N_IR", "nrank", "top1"])

    g = (
        df.groupby(["N", "lambda", "algorithm"], as_index=False)
        .agg(
            count=("rep", "count"),
            N_IR_mean=("N_IR", "mean"),
            hit=("top1", "mean"),
            nrank=("nrank", "mean"),
            conv=("converged", "mean"),
            iters=("iters", "mean"),
            seconds=("seconds", "mean"),
        )
        .sort_values(["N", "algorithm", "lambda"])
    )

    print(g.to_string(index=False))
    g.to_csv(outdir / "summary.csv", index=False)

    Ns = sorted(g["N"].unique())
    algs = sorted(g["algorithm"].unique())
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
              "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    cmap = {n: colors[i % len(colors)] for i, n in enumerate(Ns)}
    style = {
        "BP": ("-", "o"),
        "GBP_OPT": ("--", "s"),
        "GBP_REAL": (":", "^"),
    }

    def plot_xy(xcol, ycol, xlabel, ylabel, title, fname, logy=False):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for (N, alg), sub in g.groupby(["N", "algorithm"]):
            sub = sub.sort_values("lambda")
            ls, mk = style.get(alg, ("-.", "x"))
            ax.plot(
                sub[xcol], sub[ycol], linestyle=ls, marker=mk,
                color=cmap[N], label=f"N={N}  {alg}",
                linewidth=1.4, markersize=5,
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        out = outdir / fname
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("Figura guardada en", out)

    # Parametros comunes si existen.
    def common(name, fmt="{:.3g}"):
        if name in df.columns and df[name].notna().any():
            vals = sorted(df[name].dropna().unique())
            if len(vals) == 1:
                return name + "=" + fmt.format(vals[0])
        return ""

    subtitle = ", ".join(x for x in [common("T"), common("k"), common("mu")] if x)

    plot_xy("lambda", "hit", r"$\lambda$", "probabilidad de acierto (hit)",
            "Hit vs lambda" + (f"  ({subtitle})" if subtitle else ""),
            "hit_vs_lambda.png")
    plot_xy("lambda", "nrank", r"$\lambda$", "rank normalizado medio",
            "Rank normalizado vs lambda" + (f"  ({subtitle})" if subtitle else ""),
            "rank_vs_lambda.png")
    plot_xy("N_IR_mean", "hit", r"$\bar N_{IR}$", "probabilidad de acierto (hit)",
            "Hit vs N_IR" + (f"  ({subtitle})" if subtitle else ""),
            "hit_vs_NIR.png")
    plot_xy("N_IR_mean", "nrank", r"$\bar N_{IR}$", "rank normalizado medio",
            "Rank normalizado vs N_IR" + (f"  ({subtitle})" if subtitle else ""),
            "rank_vs_NIR.png")
    plot_xy("lambda", "conv", r"$\lambda$", "fracción de convergencia",
            "Convergencia vs lambda" + (f"  ({subtitle})" if subtitle else ""),
            "convergence_vs_lambda.png")
    plot_xy("lambda", "seconds", r"$\lambda$", "tiempo medio por epidemia (s)",
            "Tiempo vs lambda" + (f"  ({subtitle})" if subtitle else ""),
            "seconds_vs_lambda.png", logy=True)


if __name__ == "__main__":
    main()
