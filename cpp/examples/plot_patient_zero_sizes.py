"""Figuras de paciente cero para varios tamanos N.

Lee patient_zero_sizes.csv (generado con patient_zero_fig2 --append para varios N)
y produce cuatro figuras:
  - patient_zero_hit_vs_lambda.png
  - patient_zero_rank_vs_lambda.png
  - patient_zero_hit_vs_NIR.png
  - patient_zero_rank_vs_NIR.png

Las curvas son los valores de BP; GBP/PTC real y GBP/PTC real optimizado dan los
mismos valores (comprobado en el CSV).
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "lambda": float(r["lambda"]),
                "mu": float(r["mu"]),
                "N": int(r["N"]),
                "T": int(r["T"]),
                "N_IR": int(r["N_IR"]),
                "nrankA": float(r["nrankA"]),
                "nrankB": float(r["nrankB"]),
                "nrankC": float(r["nrankC"]),
                "top1A": int(r["top1A"]),
                "top1B": int(r["top1B"]),
                "top1C": int(r["top1C"]),
            })
    return rows


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("patient_zero_sizes.csv")
    figs_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("figs")
    figs_dir.mkdir(parents=True, exist_ok=True)
    rows = load(csv_path)
    if not rows:
        raise SystemExit("CSV vacio")

    Ns = sorted({r["N"] for r in rows})
    lams = sorted({r["lambda"] for r in rows})
    mu = rows[0]["mu"]
    T = rows[0]["T"]
    M_per = defaultdict(int)
    for r in rows:
        M_per[(r["N"], r["lambda"])] += 1
    M = next(iter(M_per.values()))

    colors = {10: "#1f77b4", 20: "#ff7f0e", 40: "#2ca02c"}
    markers = {10: "o", 20: "s", 40: "^"}

    def series(N, metric):
        vals = []
        for lam in lams:
            sub = [r for r in rows if r["N"] == N and r["lambda"] == lam]
            if not sub:
                vals.append((float("nan"), float("nan")))
                continue
            x = mean([r["N_IR"] for r in sub])
            y = mean([r[metric] for r in sub])
            vals.append((x, y))
        return vals

    def save(fig, name):
        fig.tight_layout()
        out = figs_dir / name
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("Figura guardada en", out)

    # 1) hit vs lambda
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    for N in Ns:
        ys = [mean([r["top1A"] for r in rows if r["N"] == N and r["lambda"] == lam])
              for lam in lams]
        ax.plot(lams, ys, marker=markers.get(N, "o"), color=colors.get(N, None),
                label=f"N={N}")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"$P(\mathrm{acertar\ el\ origen})$")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Hit vs $\\lambda$ (T={T}, $\\mu$={mu}, k=3)")
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "patient_zero_hit_vs_lambda.png")

    # 2) rank normalizado vs lambda
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    for N in Ns:
        ys = [mean([r["nrankA"] for r in rows if r["N"] == N and r["lambda"] == lam])
              for lam in lams]
        ax.plot(lams, ys, marker=markers.get(N, "o"), color=colors.get(N, None),
                label=f"N={N}")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"rank normalizado $\mathrm{rank}(i_0)/N_{IR}$")
    ax.set_ylim(0, None)
    ax.set_title(f"Rank normalizado vs $\\lambda$ (T={T}, $\\mu$={mu}, k=3)")
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "patient_zero_rank_vs_lambda.png")

    # 3) hit vs N_IR medio (un punto por lambda y N)
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    for N in Ns:
        pts = series(N, "top1A")
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker=markers.get(N, "o"), color=colors.get(N, None),
                label=f"N={N}")
    ax.set_xlabel(r"tamano de la epidemia $N_{IR}$")
    ax.set_ylabel(r"$P(\mathrm{acertar\ el\ origen})$")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Hit vs $N_{{IR}}$ (T={T}, $\\mu$={mu}, k=3)")
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "patient_zero_hit_vs_NIR.png")

    # 4) rank normalizado vs N_IR medio
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    for N in Ns:
        pts = series(N, "nrankA")
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker=markers.get(N, "o"), color=colors.get(N, None),
                label=f"N={N}")
    ax.set_xlabel(r"tamano de la epidemia $N_{IR}$")
    ax.set_ylabel(r"rank normalizado $\mathrm{rank}(i_0)/N_{IR}$")
    ax.set_ylim(0, None)
    ax.set_title(f"Rank normalizado vs $N_{{IR}}$ (T={T}, $\\mu$={mu}, k=3)")
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "patient_zero_rank_vs_NIR.png")


if __name__ == "__main__":
    main()
