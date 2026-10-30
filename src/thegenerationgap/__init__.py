from thegenerationgap import ingest, model

def main() -> None:
    df = ingest.load()
    # ingest.df_to_table(df, 'raid_gpt_debug', drop=True)     # debugging table 

    results = model.run(df)
    print(results)



