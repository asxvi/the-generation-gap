from thegenerationgap import ingest, model, plot

def main() -> None:
    df = ingest.load()
    # ingest.df_to_table(df, 'raid_gpt_debug', drop=True)     # debugging table

    results = model.run(df)
    plot.plot_grids(results)

    curve = model.learning_curve(df, "lr", model.DETECTORS["lr"])
    plot.plot_learning_curve(curve)