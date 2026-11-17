import matplotlib.pyplot as plt

from thegenerationgap import ingest


def plot_grids(results, path="docs/report/era_grid.pdf"):
    """ one train era x test era accuracy heatmap per detector, side by side """
    eras = list(ingest.ERA)
    dets = results["detector"].unique()
    fig, axes = plt.subplots(1, len(dets), figsize=(7, 3), constrained_layout=True)
    for ax, det in zip(axes, dets):
        grid = (results[results["detector"] == det]
                .pivot(index="train_era", columns="test_era", values="acc")
                .loc[eras, eras])
        im = ax.imshow(grid, cmap="Blues", vmin=0.5, vmax=1.0)   # 0.5 = chance
        ax.set(title=det.upper(), xlabel="Test era", ylabel="Train era",
               xticks=range(len(eras)), xticklabels=eras,
               yticks=range(len(eras)), yticklabels=eras)
        for i in range(len(eras)):
            for j in range(len(eras)):
                v = grid.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.8 else "black")
    fig.colorbar(im, ax=axes, label="Accuracy", shrink=0.8)
    fig.savefig(path)


def plot_learning_curve(curve, path="docs/report/learning_curve.pdf"):
    """ mean accuracy per transfer type vs number of training prompts, one line each """
    means = curve.groupby(["transfer", "n_prompts"])["acc"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(3.3, 2.4), constrained_layout=True)
    for name in ["in era", "within chat", "within completion", "across paradigm"]:
        ax.plot(means.index, means[name], marker="o", lw=2, ms=4)
        ax.annotate(name, (means.index[-1], means[name].iloc[-1]), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=7, annotation_clip=False)
    ax.axhline(0.5, ls="--", color="gray", lw=1)
    ax.text(means.index[0], 0.505, "chance", fontsize=7, color="gray", va="bottom")
    ax.set(xscale="log", ylim=(0.45, 1.0), xlabel="Training prompts", ylabel="Accuracy",
           xticks=means.index, xticklabels=[f"{n:,}" for n in means.index])
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
