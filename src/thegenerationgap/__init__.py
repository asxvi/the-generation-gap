from pathlib import Path

import pandas as pd

from thegenerationgap import ingest, model, plot, features


def main() -> None:
	""" runs every experiment and writes the figures and tables to report/src/ """
	if not ingest.DB_PATH.exists():   # first ever run downloads RAID
		ingest.build_db()
	Path("report/src").mkdir(parents=True, exist_ok=True)

	df = ingest.load()

	# main grid. the 4 RAID generators
	grid = model.run_sweep(df)
	for metric in ["acc", "auroc", "recall_ai"]:
		plot.plot_grids(grid, metric)
    
    #experiment: top-k misclassifed prompts, domains etc
	model.misclassified(grid, df).to_csv("report/src/misclassified.csv", index=False)
    # plot misclassified stats?
    
	# experiement: words each detector relies on
	w = features.weights(model.build_data_split(df)[0])
	features.top_words(w).to_csv("report/src/top_words.csv", index=False)
	features.overlap(w).to_csv("report/src/word_overlap.csv")

	curve = model.run_learning_curve(df, "lr", model.DETECTORS["lr"])
	plot.plot_learning_curve(curve)

	domains = model.run_domains(df, "lr", model.DETECTORS["lr"])
	plot.plot_domains(domains)
	domains.drop(columns="wrong").to_csv("report/src/domains.csv", index=False)

	# 7 generator extension (adds gpt4o, gpt5, gpt6), markdown kept and stripped
	with_md = model.run_extension(df, ingest.load(generated=True), model.MARKDOWN)
	no_md = model.run_extension(df, ingest.load(generated=True, markdown=False))
	ext = pd.concat([with_md.assign(variant="markdown"), no_md.assign(variant="stripped")])
	ext.drop(columns="wrong").to_csv("report/src/extension.csv", index=False)
	plot.plot_grids(with_md, "auroc", path="report/src/extension_auroc_grid.pdf")
