"""
Plot the distribution of enhancement effects from enhancement.py's results.tsv.

Both deltas are signed so that positive = enhancement helped:
    d_stoi = STOI_enhanced - STOI_noisy
    d_wer  = WER_noisy - WER_enhanced

Figure 1 (delta_scatter.png): d_stoi vs d_wer, one point per condition. Quadrants show
    where the signal metric and ASR agree or disagree about enhancement.
Figure 2 (delta_by_snr.png): per-SNR distributions of each delta, separate y-axes.
Figure 3 (delta_by_noise.png): the same distributions split by noise type.

Usage: python code/plot_results.py [path/to/results.tsv]
"""
import sys
import pathlib as path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

DEFAULT_RESULTS = path.Path(__file__).resolve().parent.parent / "outputs" / "results.tsv"

# Ordinal blue ramp (light -> dark = low -> high SNR); validated for monotone lightness
# and >= 2:1 contrast of the light end against a white surface.
SNR_COLORS = ["#6da7ec", "#2a78d6", "#184f95"]
NOISE_MARKERS = ["o", "s", "^", "D", "v", "P"]
NEUTRAL = "0.6"
SEED = 0


def load(results_path):
    df = pd.read_csv(results_path, sep="\t")
    df["d_stoi"] = df.stoi_enhanced - df.stoi_noisy
    df["d_wer"] = df.wer_noisy - df.wer_enhanced  # positive = enhancement helped
    df["noise_short"] = df.noise.str.split("-").str[-1]
    return df


def quadrant_counts(df):
    """Count conditions in each agreement quadrant (ties at exactly 0 counted separately)."""
    s, w = np.sign(df.d_stoi), np.sign(df.d_wer)
    return {
        "both say helped": int(((s > 0) & (w > 0)).sum()),
        "both say hurt": int(((s < 0) & (w < 0)).sum()),
        "STOI helped, WER worse": int(((s > 0) & (w < 0)).sum()),
        "STOI worse, WER helped": int(((s < 0) & (w > 0)).sum()),
        "WER unchanged": int((w == 0).sum()),
        "STOI unchanged": int((s == 0).sum()),
    }


def plot_scatter(df, snrs, colors, markers, out_png, rng):
    counts = quadrant_counts(df)
    n = len(df)
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    for (snr, noise), g in df.groupby(["snr_target_db", "noise_short"]):
        # WER moves in 1/N-word steps, so jitter vertically to reveal overlapping points.
        ax.scatter(g.d_stoi, g.d_wer + rng.uniform(-0.01, 0.01, len(g)),
                   color=colors[snr], marker=markers[noise], s=48,
                   edgecolor="white", linewidth=1, alpha=0.9, zorder=3)
    ax.axhline(0, color=NEUTRAL, lw=1, zorder=1)
    ax.axvline(0, color=NEUTRAL, lw=1, zorder=1)

    # Quadrant annotations with counts.
    corner = dict(color="0.35", fontsize=9, transform=ax.transAxes)
    ax.text(0.98, 0.98, f"both helped\n{counts['both say helped']}/{n}",
            ha="right", va="top", **corner)
    ax.text(0.98, 0.02, f"STOI ↑ but WER worse\n{counts['STOI helped, WER worse']}/{n}",
            ha="right", va="bottom", **corner)
    ax.text(0.02, 0.02, f"both hurt\n{counts['both say hurt']}/{n}",
            ha="left", va="bottom", **corner)
    ax.text(0.02, 0.98, f"STOI ↓ but WER better\n{counts['STOI worse, WER helped']}/{n}",
            ha="left", va="top", **corner)

    ax.set_xlabel("ΔSTOI (enhanced − noisy)   → better")
    ax.set_ylabel("ΔWER (noisy − enhanced)   → better")
    ax.set_title("Does enhancement help? Signal metric vs ASR, one point per condition")

    snr_h = [Line2D([], [], ls="", marker="o", color=colors[s], label=f"{s:+d} dB") for s in snrs]
    noise_h = [Line2D([], [], ls="", marker=m, color="0.4", label=k) for k, m in markers.items()]
    l1 = fig.legend(handles=snr_h, title="SNR", loc="outside right upper", frameon=False)
    fig.legend(handles=noise_h, title="Noise", loc="outside right lower", frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return counts


def _box_strip(ax, groups, labels, point_colors, rng):
    """Box plot (no fliers) with every point overlaid and jittered horizontally."""
    ax.boxplot(groups, widths=0.5, showfliers=False,
               medianprops=dict(color="black"), boxprops=dict(color="0.5"),
               whiskerprops=dict(color="0.5"), capprops=dict(color="0.5"))
    for k, (d, c) in enumerate(zip(groups, point_colors), start=1):
        ax.scatter(k + rng.uniform(-0.12, 0.12, len(d)), d, color=c, s=18, alpha=0.8, zorder=3)
    ax.axhline(0, color=NEUTRAL, lw=1)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.grid(axis="y", alpha=0.2)


def plot_by_snr(df, snrs, colors, out_png, rng):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, col, title in zip(axes, ["d_stoi", "d_wer"],
                              ["ΔSTOI (positive = better)", "ΔWER (positive = better)"]):
        groups = [df.loc[df.snr_target_db == s, col].to_numpy() for s in snrs]
        _box_strip(ax, groups, [f"{s:+d} dB" for s in snrs], [colors[s] for s in snrs], rng)
        ax.set_title(title)
        ax.set_xlabel("Target SNR")
    fig.suptitle("Enhancement effect by SNR")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_by_noise(df, snrs, colors, noises, out_png, rng):
    """Rows = noise type, columns = metric; each panel grouped by SNR. Shared y per column."""
    fig, axes = plt.subplots(len(noises), 2, figsize=(10, 2.6 * len(noises)),
                             sharex=True, sharey="col", constrained_layout=True, squeeze=False)
    for r, noise in enumerate(noises):
        sub = df[df.noise_short == noise]
        for c, col in enumerate(["d_stoi", "d_wer"]):
            groups = [sub.loc[sub.snr_target_db == s, col].to_numpy() for s in snrs]
            _box_strip(axes[r, c], groups, [f"{s:+d} dB" for s in snrs],
                       [colors[s] for s in snrs], rng)
        axes[r, 0].set_ylabel(f"noise {noise}")
    axes[0, 0].set_title("ΔSTOI (positive = better)")
    axes[0, 1].set_title("ΔWER (positive = better)")
    fig.suptitle("Enhancement effect by noise type and SNR")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def print_summary(df, snrs, counts):
    n = len(df)
    print(f"{n} conditions from {df.utterance.nunique()} utterances, "
          f"{df.noise.nunique()} noises, {len(snrs)} SNRs\n")
    print("Quadrants (sign of ΔSTOI, sign of ΔWER):")
    for k, v in counts.items():
        print(f"  {k:<24} {v:>4}/{n}")
    print("\nMedian deltas by SNR (positive = enhancement helped):")
    print(df.groupby("snr_target_db")[["d_stoi", "d_wer"]].median().round(3).to_string())
    print("\nMedian deltas by noise:")
    print(df.groupby("noise_short")[["d_stoi", "d_wer"]].median().round(3).to_string())


def main():
    results_path = path.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RESULTS
    out_dir = results_path.parent
    df = load(results_path)
    rng = np.random.default_rng(SEED)

    snrs = sorted(df.snr_target_db.unique())
    if len(snrs) > len(SNR_COLORS):
        raise ValueError(f"{len(snrs)} SNR levels but only {len(SNR_COLORS)} ramp colors.")
    colors = dict(zip(snrs, SNR_COLORS))
    noises = sorted(df.noise_short.unique())
    markers = dict(zip(noises, NOISE_MARKERS))

    counts = plot_scatter(df, snrs, colors, markers, out_dir / "delta_scatter.png", rng)
    plot_by_snr(df, snrs, colors, out_dir / "delta_by_snr.png", rng)
    plot_by_noise(df, snrs, colors, noises, out_dir / "delta_by_noise.png", rng)
    print_summary(df, snrs, counts)
    print(f"\nFigures written to {out_dir}")


if __name__ == "__main__":
    main()
