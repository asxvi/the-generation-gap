from thegenerationgap import ingest, model

from sklearn.feature_extraction.text import TfidfVectorizer

def main() -> None:
    df = ingest.load()
    ingest.df_to_table(df, 'raid_gpt', drop=True)
    # h3 = df[(df['model'] == "human") | (df['model'] == "gpt3")]
    
    # print(h3.info())
    
    # TfidfVectorizer(h3['text'])

