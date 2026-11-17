from thegenerationgap import ingest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


DETECTORS = {"nb": MultinomialNB(), "lr": LogisticRegression(max_iter=1000)}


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


def driver(train, test, name, clf):
    """ 4x4 era sweep for one detector. Returns one row per (train_era, test_era) """
    scores = []
    for m1 in ingest.ERA:
        for m2 in ingest.ERA:
            xtr, ytr, xte, yte = build_datasets(train, test, m1, m2)
            Xtr, Xte = build_tfidf_features(xtr, xte)

            clf.fit(Xtr, ytr)
            acc = accuracy_score(yte, clf.predict(Xte))
            scores.append({"detector": name, "train_era": m1, "test_era": m2, "acc": acc})
    return pd.DataFrame(scores)
            
            
def run(df:pd.DataFrame):
    """ Run driver (4x4 sweep) on every detector """
    train, test = build_data_split(df)
    return pd.concat([driver(train, test, name, clf) for name, clf in DETECTORS.items()])


CHAT = {"chatgpt", "gpt4"}

def transfer_type(train_era, test_era):
    """ label one grid cell by the kind of transfer it measures """
    if train_era == test_era:
        return "in era"
    if train_era in CHAT and test_era in CHAT:
        return "within chat"
    if train_era not in CHAT and test_era not in CHAT:
        return "within completion"
    return "across paradigm"


def learning_curve(df:pd.DataFrame, name, clf, fracs=(0.1, 0.25, 0.5, 1.0), seed=0):
    """ rerun the era sweep on growing fractions of the training prompts, test set fixed.
        subsamples by source_id so no prompt crosses train and test """
    train, test = build_data_split(df, seed=seed)
    ids = train["source_id"].drop_duplicates().sample(frac=1, random_state=seed)
    curves = []
    for frac in fracs:
        sub = train[train["source_id"].isin(ids[:int(frac * len(ids))])]
        res = driver(sub, test, name, clf)
        res["n_prompts"] = sub["source_id"].nunique()
        curves.append(res)
    out = pd.concat(curves)
    out["transfer"] = [transfer_type(a, b) for a, b in zip(out["train_era"], out["test_era"])]
    return out