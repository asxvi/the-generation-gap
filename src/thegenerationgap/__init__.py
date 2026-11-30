from pathlib import Path

import pandas as pd

from thegenerationgap import ingest, model, plot, features


def main() -> None:
	""" runs every experiment and writes the figures and tables to docs/report/ """
	if not ingest.DB_PATH.exists():   # first run, downloads RAID (800 MB) and builds data/raid.db
		ingest.build_db()
	Path("docs/report").mkdir(parents=True, exist_ok=True)   # gitignored, so missing in a fresh clone

	df = ingest.load()

	# main grid, the 4 RAID generators
	grid = model.run_sweep(df)
	for metric in ["acc", "auroc", "recall_ai"]:
		plot.plot_grids(grid, metric)
	model.misclassified(grid, df).to_csv("docs/report/misclassified.csv", index=False)

	# words each detector relies on
	w = features.weights(model.build_data_split(df)[0])
	features.top_words(w).to_csv("docs/report/top_words.csv", index=False)
	features.overlap(w).to_csv("docs/report/word_overlap.csv")

	curve = model.run_learning_curve(df, "lr", model.DETECTORS["lr"])
	plot.plot_learning_curve(curve)

	domains = model.run_domains(df, "lr", model.DETECTORS["lr"])
	plot.plot_domains(domains)
	domains.drop(columns="wrong").to_csv("docs/report/domains.csv", index=False)

	# 7 generator extension (adds gpt4o, gpt5, gpt6), markdown kept and stripped
	with_md = model.run_extension(df, ingest.load(generated=True), model.MARKDOWN)
	no_md = model.run_extension(df, ingest.load(generated=True, markdown=False))
	ext = pd.concat([with_md.assign(variant="markdown"), no_md.assign(variant="stripped")])
	ext.drop(columns="wrong").to_csv("docs/report/extension.csv", index=False)
	plot.plot_grids(with_md, "auroc", path="docs/report/extension_auroc_grid.pdf")
