from thegenerationgap import ingest, model, helpers

from sklearn.feature_extraction.text import TfidfVectorizer

def main() -> None:
    df = ingest.load()
    # ingest.df_to_table(df, 'raid_gpt_debug', drop=True)     # debugging table 
    h3 = df[(df['model'] == "human") | (df['model'] == "gpt3")]
    
    print(h3.info())
    
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(h3)
    vectorizer.get_feature_names_out()



