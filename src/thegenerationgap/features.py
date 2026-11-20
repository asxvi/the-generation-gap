from thegenerationgap import ingest, model

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer


def weights(train:pd.DataFrame) -> pd.DataFrame:
    """ tuned LR weight of every word, one column per train generator. Positive = AI, negative = human """
    cols = {}
    for gen in ingest.GENERATORS:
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
