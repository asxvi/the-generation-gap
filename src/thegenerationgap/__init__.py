from thegenerationgap import ingest, model

from sklearn.feature_extraction.text import TfidfVectorizer

def main() -> None:
    # df = ingest.load()
    df = ingest.get('alex')
    
    h3 = df[(df['model'] == "human") | (df['model'] == "gpt3")]
    
    print(h3.info())
    
    TfidfVectorizer(h3['text'])

