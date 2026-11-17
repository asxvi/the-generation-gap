from thegenerationgap import ingest

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


DETECTORS = {"nb": MultinomialNB(), "lr": LogisticRegression(max_iter=1000)}


def build_data_split(df:pd.DataFrame, test_size=0.2, seed=0):
    """ split df by group based splitting approach to keep source_id's fully within only train or test set"""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=df["source_id"]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    return train, test


def human_vs(df:pd.DataFrame, gen:str):
    """ human vs one generator. Returns text and is_ai """
    d = df[df['model'].isin(['human', gen])]
    return d['text'], d['is_ai']


def score(vectorizer, clf, xte, yte) -> dict:
    """ metrics for one fitted detector on one test set """
    pred = clf.predict(vectorizer.transform(xte))   # reuse vocabulary from train
    return {"acc": accuracy_score(yte, pred)}


def sweep(train, test, name, clf):
    """ generator sweep for one detector, one fit per train generator. Returns one row per (train_gen, test_gen) """
    scores = []
    for g1 in ingest.GENERATORS:
        xtr, ytr = human_vs(train, g1)
        vectorizer = TfidfVectorizer()
        clf.fit(vectorizer.fit_transform(xtr), ytr)
        for g2 in ingest.GENERATORS:
            scores.append({"detector": name, "train_gen": g1, "test_gen": g2,
                           **score(vectorizer, clf, *human_vs(test, g2))})
    return pd.DataFrame(scores)
            
            
def run_sweep(df:pd.DataFrame):
    """ split df, then sweep every detector """
    train, test = build_data_split(df)
    return pd.concat([sweep(train, test, name, clf) for name, clf in DETECTORS.items()])


CHAT = {"chatgpt", "gpt4"}

def transfer_type(train_gen, test_gen):
    """ label one grid cell by the kind of transfer it measures """
    if train_gen == test_gen:
        return "same generator"
    if train_gen in CHAT and test_gen in CHAT:
        return "within chat"
    if train_gen not in CHAT and test_gen not in CHAT:
        return "within completion"
    return "across paradigm"


def run_learning_curve(df:pd.DataFrame, name, clf, fracs=(0.1, 0.25, 0.5, 1.0), seed=0):
    """ rerun the generator sweep on growing fractions of the training prompts, test set fixed.
        subsamples by source_id so no prompt crosses train and test """
    train, test = build_data_split(df, seed=seed)
    ids = train["source_id"].drop_duplicates().sample(frac=1, random_state=seed)
    curves = []
    for frac in fracs:
        sub = train[train["source_id"].isin(ids[:int(frac * len(ids))])]
        res = sweep(sub, test, name, clf)
        res["n_prompts"] = sub["source_id"].nunique()
        curves.append(res)
    out = pd.concat(curves)
    out["transfer"] = [transfer_type(a, b) for a, b in zip(out["train_gen"], out["test_gen"])]
    return out