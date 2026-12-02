import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.manifold import MDS

from thegenerationgap import ingest
from thegenerationgap.model import CHAT


LABELS = {"acc": "Accuracy", "auroc": "AUROC", "recall_human": "Recall (human)", "recall_ai": "Recall (AI)"}
NAMES = {"gpt2": "GPT-2", "gpt3": "GPT-3", "chatgpt": "ChatGPT", "gpt4": "GPT-4", "gpt4o": "GPT-4o", "gpt5": "GPT-5",
		 "gpt6": "GPT-6.1 Terra", "mistral": "Mistral", "mistral-chat": "Mistral chat", "mpt": "MPT", "mpt-chat": "MPT chat",
		 "cohere": "Cohere", "cohere-chat": "Cohere chat", "llama-chat": "Llama chat"}   # paper names


def plot_grids(results, metric="acc", path=None):
	""" one train generator x test generator heatmap of one metric per detector, side by side. results from a sweep """
	rows, cols = results["train_gen"].unique(), results["test_gen"].unique()
	dets = results["detector"].unique()

	width = max(3.5, 0.65 * len(cols)) * len(dets)   # grows with the number of generators
	height = max(3, 0.5 * len(rows))
	fig, axes = plt.subplots(1, len(dets), figsize=(width, height), squeeze=False, constrained_layout=True)

	for ax, det in zip(axes[0], dets):
		grid = (results[results["detector"] == det]
				.pivot(index="train_gen", columns="test_gen", values=metric)
				.loc[rows, cols])
		if metric.startswith("recall"):
			norm, cmap = plt.Normalize(0.0, 1.0), "Blues"
		else:   # red below 0.5 (worse than guessing), white at 0.5, blue above
			norm, cmap = TwoSlopeNorm(vcenter=0.5, vmin=0.3, vmax=1.0), "RdBu"
		im = ax.imshow(grid, cmap=cmap, norm=norm)

		ax.set(title=det.upper(), xlabel="Test generator", ylabel="Train generator",
			   xticks=range(len(cols)), xticklabels=[NAMES[c] for c in cols],
			   yticks=range(len(rows)), yticklabels=[NAMES[r] for r in rows])
		ax.tick_params(axis="x", labelrotation=45)

		for i in range(len(rows)):
			for j in range(len(cols)):
				v = grid.iat[i, j]
				ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
						color="white" if abs(norm(v) - 0.5) > 0.3 else "black")   # white on dark cells

	ticks = None if metric.startswith("recall") else [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]   # 0.5 marks chance
	fig.colorbar(im, ax=axes, label=LABELS[metric], shrink=0.8, ticks=ticks)
	fig.savefig(path or f"report/figures/{metric}_grid.pdf")


def plot_learning_curve(curve, path="report/figures/learning_curve.pdf"):
	""" mean AUROC per transfer type vs number of training prompts, one line each. curve from run_learning_curve """
	means = curve.groupby(["transfer", "n_prompts"])["auroc"].mean().unstack(0)
	fig, ax = plt.subplots(figsize=(3.3, 2.4), constrained_layout=True)

	for name in ["same generator", "within chat", "within completion", "across paradigm"]:
		ax.plot(means.index, means[name], marker="o", lw=2, ms=4)
		ax.annotate(name, (means.index[-1], means[name].iloc[-1]), xytext=(5, 0),
					textcoords="offset points", va="center", fontsize=7, annotation_clip=False)

	ax.axhline(0.5, ls="--", color="gray", lw=1)
	ax.text(means.index[0], 0.505, "chance", fontsize=7, color="gray", va="bottom")
	ax.set(xscale="log", ylim=(0.45, 1.0), xlabel="Training prompts", ylabel="AUROC",
		   xticks=means.index, xticklabels=[f"{n:,}" for n in means.index])
	ax.minorticks_off()
	ax.spines[["top", "right"]].set_visible(False)
	fig.savefig(path)


def plot_domains(res, path="report/figures/domain_grid.pdf"):
	""" mean AUROC per test domain and transfer type, one heatmap. res from run_domains """
	cols = ["same generator", "within chat", "within completion", "across paradigm"]
	grid = res.groupby(["domain", "transfer"])["auroc"].mean().unstack()[cols]

	fig, ax = plt.subplots(figsize=(4.4, 3.4), constrained_layout=True)
	norm = TwoSlopeNorm(vcenter=0.5, vmin=0.3, vmax=1.0)   # same red below chance scale as plot_grids
	im = ax.imshow(grid, cmap="RdBu", norm=norm, aspect="auto")
	ax.set(xticks=range(len(cols)), xticklabels=[c.replace(" ", "\n") for c in cols],
		   yticks=range(len(grid)), yticklabels=grid.index, xlabel="Transfer type", ylabel="Test domain")
	ax.tick_params(axis="x", labelsize=7)

	for i in range(grid.shape[0]):
		for j in range(grid.shape[1]):
			v = grid.iat[i, j]
			ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(norm(v) - 0.5) > 0.3 else "black")

	fig.colorbar(im, ax=ax, label="AUROC", shrink=0.8, ticks=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
	fig.savefig(path)


def plot_ablation(abl, path="report/figures/ablation.pdf"):
	"""
	AUROC vs words removed (features.ablate) for the ChatGPT and GPT-4 cells.
	cross cells vs same generator cells, solid = shared words removed, dashed = random words removed
	"""
	pair = {"chatgpt", "gpt4"}
	d = abl[abl["train_gen"].isin(pair) & abl["test_gen"].isin(pair)].copy()
	d["cells"] = (d["train_gen"] == d["test_gen"]).map({True: "same generator", False: "ChatGPT <-> GPT-4"})

	none = d[d["removed"] == "none"]   # k = 0 starts both the shared and the random line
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


def plot_generator_map(vend, path="report/figures/generator_map.pdf"):
	"""
	2D MDS layout of the generators, distance = 1 - AUROC averaged over both directions,
	so generators whose detectors transfer to each other sit close. vend from run_vendors
	"""
	gens = [g for g in ingest.GENERATORS if g in set(vend["train_gen"])]
	m = vend.pivot(index="train_gen", columns="test_gen", values="auroc").loc[gens, gens].values
	dist = 1 - (m + m.T) / 2
	np.fill_diagonal(dist, 0)
	xy = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=8).fit_transform(dist)

	fig, ax = plt.subplots(figsize=(3.3, 2.8), constrained_layout=True)
	for g, (x, y) in zip(gens, xy):
		ax.scatter(x, y, s=30, color="C0" if g in CHAT else "C1", zorder=3)
		left = g in ("chatgpt", "mpt-chat")   # these sit under other labels
		ax.annotate(NAMES[g], (x, y), xytext=(-4 if left else 4, 3), ha="right" if left else "left", textcoords="offset points", fontsize=7)

	ax.scatter([], [], color="C0", label="chat")
	ax.scatter([], [], color="C1", label="completion")
	ax.legend(fontsize=7, loc="lower left", edgecolor="gray", fancybox=False)
	ax.margins(y=0.15)   # room under cohere for the legend box
	ax.set(xticks=[], yticks=[])
	ax.spines[:].set_visible(False)
	fig.savefig(path)
