import pandas as pd
from thegenerationgap import ingest, model, plot, features

def main() -> None:
    df = ingest.load()
    
    grid = model.run_sweep(df)
    for metric in ["acc", "auroc", "recall_ai"]:
        plot.plot_grids(grid, metric)
    model.misclassified(grid, df).to_csv("docs/report/misclassified.csv", index=False)

    w = features.weights(model.build_data_split(df)[0])
    features.top_words(w).to_csv("docs/report/top_words.csv", index=False)
    features.overlap(w).to_csv("docs/report/word_overlap.csv")

    curve = model.run_learning_curve(df, "lr", model.DETECTORS["lr"])
    plot.plot_learning_curve(curve)

    domains = model.run_domains(df, "lr", model.DETECTORS["lr"])
    plot.plot_domains(domains)
    domains.drop(columns="wrong").to_csv("docs/report/domains.csv", index=False)
    ext = pd.concat([model.run_extension(df, ingest.load(generated=True), model.MARKDOWN).assign(variant="markdown"),
                     model.run_extension(df, ingest.load(generated=True, markdown=False)).assign(variant="stripped")])
    ext.drop(columns="wrong").to_csv("docs/report/extension.csv", index=False)
    plot.plot_grids(ext[ext["variant"] == "markdown"], "auroc", path="docs/report/extension_auroc_grid.pdf")
