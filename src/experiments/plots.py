import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from embeddings.export import ROOT

FIGURES_DIR = ROOT / "output" / "figures"
BAND_MIN_MODELS = 8
LOWEST_COLOR = "#d55e00"
HIGHEST_COLOR = "#0072b2"


def plot_for_paper(results, score, variant, out_file, top=2, baseline=None):
    """Plot each model's best score per experiment, naming only the lowest and highest models.

    `variant` is the column (classifier or clustering method) over which the best score is taken.
    `baseline` is an Embedding value drawn as a reference line instead of being ranked.
    """
    experiments = list(results["Experiment"].unique())
    best = results.sort_values(score, ascending=False, kind="stable").drop_duplicates(["Experiment", "Embedding"])

    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.6 * len(experiments)))
    lowest_names, highest_names = [], []
    for y, experiment in enumerate(experiments):
        rows = best[best["Experiment"] == experiment]
        reference = rows[rows["Embedding"] == baseline]
        models = rows[rows["Embedding"] != baseline]

        # Never name a model on both sides. A single model counts as the highest.
        highest_count = min(top, (len(models) + 1) // 2)
        lowest_count = min(top, len(models) // 2)
        highest = models.head(highest_count)
        lowest = models.tail(lowest_count).iloc[::-1]
        middle = models.iloc[highest_count:len(models) - lowest_count]

        if len(models) >= BAND_MIN_MODELS:
            low, median, high = models[score].quantile([0.25, 0.5, 0.75])
            ax.barh(y, high - low, left=low, height=0.3, color="0.9", zorder=1)
            ax.vlines(median, y - 0.15, y + 0.15, color="0.6", linewidth=1, zorder=2)
        ax.scatter(middle[score], [y] * len(middle), s=14, color="0.6", zorder=3)
        ax.scatter(lowest[score], [y] * len(lowest), s=36, color=LOWEST_COLOR, zorder=4)
        ax.scatter(highest[score], [y] * len(highest), s=36, color=HIGHEST_COLOR, zorder=4)
        ax.vlines(reference[score], y - 0.22, y + 0.22, color="black", linewidth=1.5, zorder=5)

        ax.text(0.005, y - 0.27, experiment, transform=ax.get_yaxis_transform(), fontsize=8, fontweight="bold",
                va="center")
        for names, group in ((lowest_names, lowest), (highest_names, highest)):
            names.append("\n".join(f"{e} ({v})" for e, v in zip(group["Embedding"], group[variant])))

    # Names go in the margins, so they cannot overlap however close the scores are.
    ax.set_ylim(len(experiments) - 0.6, -0.5)
    ax.set_yticks(range(len(experiments)), lowest_names, fontsize=7, color=LOWEST_COLOR)
    right = ax.twinx()
    right.set_ylim(ax.get_ylim())
    right.set_yticks(range(len(experiments)), highest_names, fontsize=7, color=HIGHEST_COLOR)

    for axis in (ax, right):
        axis.tick_params(axis="y", length=0)
        axis.spines[["top", "left", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"{score} (best {variant.lower()} per model)")

    handles = [
        Line2D([], [], color=LOWEST_COLOR, marker="o", linestyle="", label="Lowest (lowest first)"),
        Line2D([], [], color="0.6", marker="o", markersize=4, linestyle="", label="Other models"),
        Line2D([], [], color=HIGHEST_COLOR, marker="o", linestyle="", label="Highest (highest first)"),
    ]
    if baseline is not None and (results["Embedding"] == baseline).any():
        handles.append(Line2D([], [], color="black", marker="|", markersize=10, markeredgewidth=1.5, linestyle="",
                              label=baseline))
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), fontsize=7, frameon=False)
    fig.set_layout_engine("constrained")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Saved to {out_file}")
