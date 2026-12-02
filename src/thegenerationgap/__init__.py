from pathlib import Path

import pandas as pd

from thegenerationgap import ingest, model, plot, features


def main() -> None:
	""" runs every experiment and writes the figures and tables to report/figures/ """
	if not ingest.DB_PATH.exists():   # first ever run downloads RAID
		ingest.build_db()
	Path("report/figures").mkdir(parents=True, exist_ok=True)

	df = ingest.load()

	# main grid. the 4 RAID generators
	grid = model.run_sweep(df)
	grid.drop(columns="wrong").to_csv("report/figures/main_grid.csv", index=False)
	for metric in ["acc", "auroc", "recall_ai"]:
		plot.plot_grids(grid, metric)
    
    #experiment: top-k misclassifed prompts, domains etc
	model.misclassified(grid, df).to_csv("report/figures/misclassified.csv", index=False)
    # plot misclassified stats?
    
	# experiement: words each detector relies on
	train = model.build_data_split(df)[0]
	w = features.weights(train[train["domain"] != "recipes"])   # recipe layout words would top every generator
	features.top_words(w).to_csv("report/figures/top_words.csv", index=False)
	features.overlap(w).to_csv("report/figures/word_overlap.csv")

	curve = model.run_learning_curve(df, "lr", model.DETECTORS["lr"])
	plot.plot_learning_curve(curve)
	curve.drop(columns="wrong").to_csv("report/figures/learning_curve.csv", index=False)

	domains = model.run_domains(df, "lr", model.DETECTORS["lr"])
	plot.plot_domains(domains)
	domains.drop(columns="wrong").to_csv("report/figures/domains.csv", index=False)

	# 7 generator extension (adds gpt4o, gpt5, gpt6), markdown kept and stripped
	with_md = model.run_extension(df, ingest.load(generated=True), model.MARKDOWN)
	stripped = ingest.load(generated=True, markdown=False)
	no_md = model.run_extension(df, stripped)
	ext = pd.concat([with_md.assign(variant="markdown"), no_md.assign(variant="stripped")])
	ext.drop(columns="wrong").to_csv("report/figures/extension.csv", index=False)
	plot.plot_grids(with_md, "auroc", path="report/figures/extension_auroc_grid.pdf")
	plot.plot_grids(no_md[no_md["detector"] == "lr"], "auroc", path="report/figures/extension_lr_auroc_grid.pdf")
	features.overlap(features.weights(model.extension_split(df, stripped)[0])).to_csv("report/figures/word_overlap_extension.csv")

	# is the gap just bag of words? LR with word bigrams and char ngrams on the same 7 generators
	feats = model.run_features(df, stripped)
	feats.drop(columns="wrong").to_csv("report/figures/features.csv", index=False)

	# does the gap hold for other vendors? LR on the 11 RAID generators
	vend = model.run_vendors(df, ingest.load(vendors=True))
	vend.drop(columns="wrong").to_csv("report/figures/vendors.csv", index=False)
	plot.plot_grids(vend, "auroc", path="report/figures/vendor_auroc_grid.pdf")
	plot.plot_generator_map(vend)
