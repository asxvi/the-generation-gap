from thegenerationgap import ingest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB, ComplementNB

def is_ai_model1(df) -> bool:
    '''
        binary text classification
        
        preprocess and get data into df
        call this function per model?
        result in a percent (correct/total)
        
    '''
    
    # our model has to take in text and terutn T/F if is ai
    
    pass


def build_data_split(df:pd.DataFrame, test_size=0.2, seed=0):
    """ split df by group based splitting approach to keep source_id's fully within only train or test set"""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=df["source_id"]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    return train, test


def build_datasets(train:pd.DataFrame, test:pd.DataFrame, train_era:str, test_era:str):
    """ human vs train_era for training, human vs test_era for testing. """
    
    tr = train[train['model'].isin(['human', train_era])]
    te = test[test['model'].isin(['human', test_era])]
    return tr['text'], tr['is_ai'], te['text'], te['is_ai']


def build_tfidf_features(train_df:pd.DataFrame, test_df:pd.DataFrame):
    """ convert 1 or 2 df's from text -> TF/IDF sparse feature matrix of shape (n_samples, n_features) """
    vectorizer = TfidfVectorizer()
    Xtr = vectorizer.fit_transform(train_df)
    Xte = vectorizer.transform(test_df)         # reuse vocabulary from train
    return Xtr, Xte


def driver(df:pd.DataFrame):
    """
        primary driver of program. Builds datasets, converts text to TF/IDF, runs sweep on models and plots
    """
    train, test = build_data_split(df)
    
    models = ingest.ERA.keys()
    # sweep through models 
    for m1 in models:
        for m2 in models:
            # convert text(x) to TF/IDF
            xtr, ytr, xte, yte = build_datasets(train, test, m1, m2)
            Xtr, Xte = build_tfidf_features(xtr, xte)

            clf = MultinomialNB()
            clf.fit()