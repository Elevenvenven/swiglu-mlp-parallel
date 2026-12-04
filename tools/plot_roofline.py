#!/usr/bin/env python3
"""Plot Miyabi-G (Arm Grace, 72c) Roofline analysis from measured baseline CSVs.

    python3 tools/plot_roofline.py results/roofline_miyabi_g.png

Compares:
  - Measured single-thread Miyabi-G baselines (nvc++ on mg0030, g++ on mg0028)
  - Theoretical ceilings on Grace (512 GB/s LPDDR5X, 7.14 TFLOPS FP32 @ 3.1 GHz,
    and single-core ~99.2 GFLOP/s)
  - Arithmetic intensity shift from naive token-outer loop (AI = 0.5 FLOP/Byte)
    to weight-reusing batched loop (AI ~ 0.5 * T FLOP/Byte).
"""
from __future__ import annotations

import csv
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_gflops_at_tokens(path: pathlib.Path, target_tokens: int) -> float | None:
    if not path.exists():
        return None
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["tokens"]) == target_tokens:
                return float(row["gflops"])
    return None


def main() -> int:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/roofline_miyabi_g.png")
    res_dir = pathlib.Path("results")

    # Hardware specs for Miyabi-G Grace CPU (72 cores @ 3.1 GHz, 32 SP FLOP/cycle/core, 512 GB/s)
    bw_gbs = 512.0
    peak_72c = 7142.4   # 72 * 32 * 3.1 GFLOP/s (from course intro.pdf)
    peak_1c = 99.2      # 1 * 32 * 3.1 GFLOP/s
    ridge_72c = peak_72c / bw_gbs  # ~13.95 FLOP/Byte

    # Exact workload math for TinyLlama-1.1B layer (H=2048, I=5632, FP32)
    H, I = 2048, 5632
    weight_bytes = 3 * H * I * 4  # 138,412,032 B (~138.4 MB)

    def ai_reused(T: int) -> float:
        flops = 6.0 * T * H * I
        act_bytes = 4.0 * T * (2 * H + 2 * I)  # x read, out write, h write+read
        return flops / (weight_bytes + act_bytes)

    # Load actual measured T=16 numbers from Miyabi-G CSVs
    nvc_16 = load_gflops_at_tokens(res_dir / "baseline_mg0030_nvc++.csv", 16) or 17.90
    gcc_16 = load_gflops_at_tokens(res_dir / "baseline_mg0028_g++.csv", 16) or 3.91

    ai_grid = np.logspace(-1, 2.2, 400)
    roof_72c = np.minimum(peak_72c, bw_gbs * ai_grid)
    roof_1c = np.minimum(peak_1c, bw_gbs * ai_grid)

    fig, ax = plt.subplots(figsize=(9.2, 4.8))

    # Plot ceilings
    ax.loglog(ai_grid, roof_72c, color="#0B3D91", lw=2.6, label="Grace 72-core roof (512 GB/s, 7.14 TFLOPS FP32)")
    ax.loglog(ai_grid, roof_1c, color="#5C85D6", lw=1.8, ls="--", label="Grace 1-core roof (~99.2 GFLOP/s FP32)")

    # Shade memory-bound vs compute-bound for 72 cores
    ax.axvline(ridge_72c, color="#888888", ls=":", lw=1.2)
    ax.text(ridge_72c * 1.12, 230.0, f"72-core ridge\n({ridge_72c:.1f} FLOP/B,\nT ~ 29 tokens)",
            fontsize=8.5, color="#444444", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))

    # Vertical guides for key AI values
    ai_naive = 0.5
    ai_t16 = ai_reused(16)
    ai_t64 = ai_reused(64)

    ax.axvline(ai_naive, color="#C0392B", ls="--", lw=1.2, alpha=0.7)
    ax.axvline(ai_t16, color="#1E8449", ls="--", lw=1.2, alpha=0.7)
    ax.axvline(ai_t64, color="#117A65", ls="--", lw=1.2, alpha=0.55)

    # Measured single-thread points at AI = 0.5 (token-outer baseline)
    ax.scatter([ai_naive], [gcc_16], color="#E67E22", s=85, zorder=6, marker="o",
               label=f"Measured 1-core g++ (T=16): {gcc_16:.2f} GFLOP/s")
    ax.scatter([ai_naive], [nvc_16], color="#C0392B", s=95, zorder=6, marker="s",
               label=f"Measured 1-core nvc++ (T=16): {nvc_16:.2f} GFLOP/s")

    # Theoretical ceiling points
    ceil_naive = bw_gbs * ai_naive  # 256 GFLOP/s
    ceil_t16 = min(peak_72c, bw_gbs * ai_t16)
    ceil_t64 = min(peak_72c, bw_gbs * ai_t64)

    ax.scatter([ai_naive], [ceil_naive], color="#C0392B", facecolors="none", edgecolors="#C0392B",
               s=105, lw=2.0, zorder=6)
    ax.scatter([ai_t16], [ceil_t16], color="#1E8449", s=95, zorder=6, marker="^",
               label=f"Weight-reuse roof (T=16, AI={ai_t16:.1f}): {ceil_t16/1000:.2f} TFLOPS")
    ax.scatter([ai_t64], [ceil_t64], color="#117A65", s=95, zorder=6, marker="D",
               label=f"Weight-reuse roof (T=64, AI={ai_t64:.1f}): {ceil_t64/1000:.2f} TFLOPS")

    # Annotations
    ax.annotate("Naive 72c wall\n256 GFLOP/s\n(AI = 0.5)",
                xy=(ai_naive, ceil_naive), xytext=(0.13, 620),
                fontsize=8.5, color="#922B21", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2))

    ax.annotate("Weight reuse (Issue #6)\nshifts AI by ~16x at T=16",
                xy=(ai_t16 * 0.90, ceil_t16 * 0.92), xytext=(0.75, 3600),
                fontsize=8.5, color="#145A32", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.5, connectionstyle="arc3,rad=-0.12"))

    ax.annotate("1c nvc++ (17.9)\n~18% of 1c peak",
                xy=(ai_naive, nvc_16), xytext=(0.75, 19.5),
                fontsize=8.2, color="#922B21",
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.0))

    ax.annotate("1c g++ (3.9)\nscalar reduction",
                xy=(ai_naive, gcc_16), xytext=(0.75, 3.1),
                fontsize=8.2, color="#A04000",
                arrowprops=dict(arrowstyle="->", color="#E67E22", lw=1.0))

    ax.set_xlim(0.1, 120)
    ax.set_ylim(2, 14000)
    ax.set_xlabel("Arithmetic Intensity [FLOP / Byte]", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Performance [GFLOP/s] (FP32)", fontsize=10.5, fontweight="bold")
    ax.set_title("Miyabi-G (Arm Grace 72c) Roofline Analysis — SwiGLU Layer (H=2048, I=5632)",
                 fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.94)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
