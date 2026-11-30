from thegenerationgap import ingest, model

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer


def weights(train:pd.DataFrame) -> pd.DataFrame:
	"""
	tuned LR weight of every word, one column per train generator. positive = AI word, negative = human word.
	feeds top_words, overlap and shared_ai_words
	"""
	cols = {}
	for gen in ingest.generators(train):
		x, y, _ = model.human_vs(train, gen)
		v = TfidfVectorizer()
		clf = clone(model.DETECTORS["lr"]).fit(v.fit_transform(x), y)
		cols[gen] = pd.Series(clf.coef_[0], index=v.get_feature_names_out())

	return pd.DataFrame(cols)   # words missing from one vocabulary are NaN


def top_words(w:pd.DataFrame, n=15) -> pd.DataFrame:
	""" n strongest AI and human words per generator, from weights """
	rows = []
	for gen in w:
		s = w[gen].dropna().sort_values()
		for side, words in [("ai", s[::-1][:n]), ("human", s[:n])]:
			for rank, (word, weight) in enumerate(words.items(), start=1):
				rows.append({"gen": gen, "side": side, "rank": rank, "word": word, "weight": weight})

	return pd.DataFrame(rows)


def overlap(w:pd.DataFrame, n=100) -> pd.DataFrame:
	""" Jaccard overlap of the n strongest AI words between every pair of generators """
	tops = {g: set(w[g].dropna().nlargest(n).index) for g in w}

	out = pd.DataFrame(index=w.columns, columns=w.columns, dtype=float)
	for a in w:
		for b in w:
			out.loc[b, a] = len(tops[a] & tops[b]) / len(tops[a] | tops[b])

	return out


def shared_ai_words(w:pd.DataFrame, a="chatgpt", b="gpt4") -> pd.Index:
	""" words ranked by how strongly AI they are for both generators (the weaker of the two weights) """
	return w[[a, b]].dropna().min(axis=1).sort_values(ascending=False).index


def ablate(df:pd.DataFrame, ks=(0, 25, 50, 100, 200, 400), seed=0) -> pd.DataFrame:
	"""
	LR sweep with the top k shared_ai_words removed through stop_words.
	the control removes k random words from the 10000 most frequent, so any extra drop comes from the shared words
	"""
	train, test = model.build_data_split(df)
	shared = shared_ai_words(weights(train))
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
