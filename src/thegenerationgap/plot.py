import pandas as pd
import matplotlib.pyplot as plt


LABELS = {"acc": "Accuracy", "auroc": "AUROC", "recall_human": "Recall (human)", "recall_ai": "Recall (AI)"}


def plot_grids(results, metric="acc", path=None):
    """ one train generator x test generator heatmap of one metric per detector, side by side """
    rows, cols = results["train_gen"].unique(), results["test_gen"].unique()
    dets = results["detector"].unique()
    fig, axes = plt.subplots(1, len(dets), figsize=(max(3.5, 0.65 * len(cols)) * len(dets), max(3, 0.5 * len(rows))),
                             squeeze=False, constrained_layout=True)
    for ax, det in zip(axes[0], dets):
        grid = (results[results["detector"] == det]
                .pivot(index="train_gen", columns="test_gen", values=metric)
                .loc[rows, cols])
        vmin = 0.0 if metric.startswith("recall") else 0.5   # 0.5 = chance for acc and auroc
        im = ax.imshow(grid, cmap="Blues", vmin=vmin, vmax=1.0)
        ax.set(title=det.upper(), xlabel="Test generator", ylabel="Train generator",
               xticks=range(len(cols)), xticklabels=cols,
               yticks=range(len(rows)), yticklabels=rows)
        ax.tick_params(axis="x", labelrotation=45)
        for i in range(len(rows)):
            for j in range(len(cols)):
                v = grid.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.8 else "black")
    fig.colorbar(im, ax=axes, label=LABELS[metric], shrink=0.8)
    fig.savefig(path or f"docs/report/{metric}_grid.pdf")


def plot_learning_curve(curve, path="docs/report/learning_curve.pdf"):
    """ mean accuracy per transfer type vs number of training prompts, one line each """
    means = curve.groupby(["transfer", "n_prompts"])["acc"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(3.3, 2.4), constrained_layout=True)
    for name in ["same generator", "within chat", "within completion", "across paradigm"]:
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


def plot_domains(res, path="docs/report/domain_grid.pdf"):
    """ mean AUROC per test domain and transfer type, one heatmap """
    cols = ["same generator", "within chat", "within completion", "across paradigm"]
    grid = res.groupby(["domain", "transfer"])["auroc"].mean().unstack()[cols]
    fig, ax = plt.subplots(figsize=(4.4, 3.4), constrained_layout=True)
    im = ax.imshow(grid, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set(xticks=range(len(cols)), xticklabels=[c.replace(" ", "\n") for c in cols],
           yticks=range(len(grid)), yticklabels=grid.index, xlabel="Transfer type", ylabel="Test domain")
    ax.tick_params(axis="x", labelsize=7)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.8 else "black")
    fig.colorbar(im, ax=ax, label="AUROC", shrink=0.8)
    fig.savefig(path)


def plot_ablation(abl, path="docs/report/ablation.pdf"):
    """ AUROC vs words removed, ChatGPT and GPT-4 cross cells vs their same generator cells, shared vs random words """
    pair = {"chatgpt", "gpt4"}
    d = abl[abl["train_gen"].isin(pair) & abl["test_gen"].isin(pair)].copy()
    d["cells"] = (d["train_gen"] == d["test_gen"]).map({True: "same generator", False: "ChatGPT <-> GPT-4"})
    none = d[d["removed"] == "none"]
    d = pd.concat([d[d["removed"] != "none"], none.assign(removed="shared"), none.assign(removed="random")])
    means = d.groupby(["cells", "removed", "k"])["auroc"].mean()
    fig, ax = plt.subplots(figsize=(3.3, 2.4), constrained_layout=True)
    for (cells, removed), s in means.groupby(level=[0, 1]):
        s = s.droplevel([0, 1])
        ax.plot(s.index + 1, s.values, marker="o", ms=3, lw=1.5,
                ls="-" if removed == "shared" else "--", color="C0" if cells == "same generator" else "C1",
                label=f"{cells}, {removed}")
    ax.set(xscale="log", xlabel="Words removed + 1", ylabel="AUROC")
    ax.legend(fontsize=6, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
