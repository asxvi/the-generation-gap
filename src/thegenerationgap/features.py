from thegenerationgap import ingest, model

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer


def weights(train:pd.DataFrame) -> pd.DataFrame:
    """ tuned LR weight of every word, one column per train generator. Positive = AI, negative = human """
    cols = {}
    for gen in ingest.generators(train):
        x, y, _ = model.human_vs(train, gen)
        v = TfidfVectorizer()
        clf = clone(model.DETECTORS["lr"]).fit(v.fit_transform(x), y)
        cols[gen] = pd.Series(clf.coef_[0], index=v.get_feature_names_out())
    return pd.DataFrame(cols)   # words missing from one vocabulary are NaN


def top_words(w:pd.DataFrame, n=15) -> pd.DataFrame:
    """ n strongest AI and human words per generator """
    rows = []
    for gen in w:
        s = w[gen].dropna().sort_values()
        rows += [{"gen": gen, "side": "ai", "rank": i + 1, "word": k, "weight": v} for i, (k, v) in enumerate(s[::-1][:n].items())]
        rows += [{"gen": gen, "side": "human", "rank": i + 1, "word": k, "weight": v} for i, (k, v) in enumerate(s[:n].items())]
    return pd.DataFrame(rows)


def overlap(w:pd.DataFrame, n=100) -> pd.DataFrame:
    """ Jaccard overlap of the n strongest AI words between every pair of generators """
    tops = {g: set(w[g].dropna().nlargest(n).index) for g in w}
    return pd.DataFrame({a: {b: len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for b in w} for a in w})


def shared_ai_words(w:pd.DataFrame, a="chatgpt", b="gpt4") -> pd.Index:
    """ words ranked by how strongly AI they are for both generators (the weaker of the two weights) """
    return w[[a, b]].dropna().min(axis=1).sort_values(ascending=False).index


def ablate(df:pd.DataFrame, ks=(0, 25, 50, 100, 200, 400), seed=0) -> pd.DataFrame:
    """ LR sweep with the top k shared ChatGPT and GPT-4 AI words removed, and with k random frequent words as a control """
    train, test = model.build_data_split(df)
    w = weights(train)
    shared = shared_ai_words(w)
    frequent = TfidfVectorizer(max_features=10000).fit(train["text"]).get_feature_names_out()
    rng = np.random.default_rng(seed)
    runs = []
    for k in ks:
        for removed, words in [("shared", list(shared[:k])), ("random", list(rng.choice(frequent, k, replace=False)))]:
            if k == 0 and removed == "random":
                continue
            r = model.sweep(train, test, "lr", clone(model.DETECTORS["lr"]), stop_words=words or None)
            runs.append(r.drop(columns="wrong").assign(removed=removed if k else "none", k=k))
    return pd.concat(runs)
