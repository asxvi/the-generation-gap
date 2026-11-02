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
