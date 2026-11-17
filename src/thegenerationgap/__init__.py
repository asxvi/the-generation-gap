from thegenerationgap import ingest, model, plot

def main() -> None:
    df = ingest.load()
    
    grid = model.run_sweep(df)
    for metric in ["acc", "auroc", "recall_ai"]:
        plot.plot_grids(grid, metric)
    model.misclassified(grid, df).to_csv("docs/report/misclassified.csv", index=False)

    curve = model.run_learning_curve(df, "lr", model.DETECTORS["lr"])
    plot.plot_learning_curve(curve)