from thegenerationgap import ingest

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score


DETECTORS = {"nb": MultinomialNB(), "lr": LogisticRegression(max_iter=1000),
             "mlp": MLPClassifier(hidden_layer_sizes=(100,), early_stopping=True, random_state=0)}


def build_data_split(df:pd.DataFrame, test_size=0.2, seed=0):
    """ split df by group based splitting approach to keep source_id's fully within only train or test set"""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=df["source_id"]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    return train, test


def human_vs(df:pd.DataFrame, gen:str):
    """ human vs one generator. Returns text, is_ai, source_id """
    d = df[df['model'].isin(['human', gen])]
    return d['text'], d['is_ai'], d['source_id']


def bootstrap(y, pred, prob, groups, n=1000, seed=0):
    """ 95% intervals for acc and auroc, resampling whole source_ids with replacement """
    y, pred, prob = np.asarray(y), np.asarray(pred), np.asarray(prob)
    _, g = np.unique(groups, return_inverse=True)
    k = g.max() + 1
    correct = pred == y
    rng = np.random.default_rng(seed)
    accs, aucs = [], []
    for _ in range(n):
        w = np.bincount(rng.integers(0, k, k), minlength=k)[g]   # times each row's prompt was drawn
        accs.append(np.average(correct, weights=w))
        aucs.append(roc_auc_score(y, prob, sample_weight=w))
    (acc_lo, acc_hi), (auc_lo, auc_hi) = np.percentile(accs, [2.5, 97.5]), np.percentile(aucs, [2.5, 97.5])
    return {"acc_lo": acc_lo, "acc_hi": acc_hi, "auroc_lo": auc_lo, "auroc_hi": auc_hi}


def score(vectorizer, clf, xte, yte, groups) -> dict:
    """ metrics for one fitted detector on one test set """
    Xte = vectorizer.transform(xte)   # reuse vocabulary from train
    pred, prob = clf.predict(Xte), clf.predict_proba(Xte)[:, 1]
    return {"acc": accuracy_score(yte, pred),
            "auroc": roc_auc_score(yte, prob),
            "recall_human": recall_score(yte, pred, pos_label=0),
            "recall_ai": recall_score(yte, pred, pos_label=1),
            **bootstrap(yte, pred, prob, groups)}


def sweep(train, test, name, clf):
    """ generator sweep for one detector, one fit per train generator. Returns one row per (train_gen, test_gen) """
    scores = []
    for g1 in ingest.GENERATORS:
        xtr, ytr, _ = human_vs(train, g1)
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