from thegenerationgap import ingest, model, plot

def main() -> None:
    df = ingest.load()
    
    results = model.run_sweep(df)
    plot.plot_grids(results)

    curve = model.run_learning_curve(df, "lr", model.DETECTORS["lr"])
    plot.plot_learning_curve(curve)