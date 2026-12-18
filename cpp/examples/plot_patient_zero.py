"""Grafica las figuras 2c/2d a partir de patient_zero_fig2.csv.

Uso:
    .venv/bin/python examples/plot_patient_zero.py [csv] [figs_dir]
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
                "N": int(r["N"]),
                "N_IR": int(r["N_IR"]),
                "rankA": int(r["rankA"]),
                "rankB": int(r["rankB"]),
                "rankC": int(r["rankC"]),
                "nrankA": float(r["nrankA"]),
                "nrankB": float(r["nrankB"]),
                "nrankC": float(r["nrankC"]),
                "top1A": int(r["top1A"]),
                "top1B": int(r["top1B"]),
                "top1C": int(r["top1C"]),
                "convA": int(r["convA"]),
                "convB": int(r["convB"]),
                "convC": int(r["convC"]),
            })
    return rows


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("patient_zero_fig2.csv")
    figs_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("figs")
    figs_dir.mkdir(parents=True, exist_ok=True)
    rows = load(csv_path)
    if not rows:
        raise SystemExit("CSV vacio")
    N = rows[0]["N"]

    fig, (ax_c, ax_d) = plt.subplots(1, 2, figsize=(11, 4.2))

    # Panel (c) del articulo: cada punto es un lambda, en x el N_IR medio
    # y en y la probabilidad media de acertar (no bins que mezclan lambda).
    lams_c = sorted({r["lambda"] for r in rows})
    cx = [mean([r["N_IR"] for r in rows if r["lambda"] == lam]) for lam in lams_c]
    ca = [mean([r["top1A"] for r in rows if r["lambda"] == lam]) for lam in lams_c]
    cb = [mean([r["top1B"] for r in rows if r["lambda"] == lam]) for lam in lams_c]
    cc = [mean([r["top1C"] for r in rows if r["lambda"] == lam]) for lam in lams_c]
    ax_c.plot(cx, ca, "o-", label="BP (articulo)")
    ax_c.plot(cx, cb, "s--", label="GBP/PTC real")
    ax_c.plot(cx, cc, "x:", label="GBP/PTC real optimizado")
    ax_c.set_xlabel("tamano de la epidemia  $N_{IR}$")
    ax_c.set_ylabel("P(acertar el origen)")
    ax_c.set_ylim(-0.02, 1.02)
    ax_c.set_title("(c) acierto vs $N_{IR}$")
    ax_c.legend()
    ax_c.grid(alpha=0.25)

    lams = sorted({r["lambda"] for r in rows})
    ra = [mean([r["nrankA"] for r in rows if r["lambda"] == lam]) for lam in lams]
    rb = [mean([r["nrankB"] for r in rows if r["lambda"] == lam]) for lam in lams]
    rc = [mean([r["nrankC"] for r in rows if r["lambda"] == lam]) for lam in lams]
    frac = [mean([r["N_IR"] / N for r in rows if r["lambda"] == lam]) for lam in lams]

    ax_d.plot(lams, ra, "o-", label="rank BP")
    ax_d.plot(lams, rb, "s--", label="rank GBP/PTC real")
    ax_d.plot(lams, rc, "x:", label="rank GBP/PTC real optimizado")
    ax_d.set_xlabel("$\\lambda$")
    ax_d.set_ylabel("rank normalizado  $\\mathrm{rank}(i_0)/N_{IR}$")
    ax_d.set_title("(d) rank del origen vs $\\lambda$")
    ax2 = ax_d.twinx()
    ax2.plot(lams, frac, ":", color="0.5", label="$N_{IR}/N$")
    ax2.set_ylabel("$N_{IR}/N$")
    ax_d.legend(loc="upper right")
    ax_d.grid(alpha=0.25)

    fig.tight_layout()
    out = figs_dir / "patient_zero_2cd.png"
    fig.savefig(out, dpi=150)
    print(f"Figura guardada en {out}")


if __name__ == "__main__":
    main()
