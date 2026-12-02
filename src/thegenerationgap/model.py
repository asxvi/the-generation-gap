from thegenerationgap import ingest

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score


'''
# why these: give probabilites, work on sparse data, can extract words
 Naive Bayes 		  	- generative, linear
 Logistic Regression 	- discriminative, linear
 MLP 					- discriminative, non linear

# why not these: they od, dupes, or not right fit
 decision trees, random forests, GD - split per word. TF/IDF is sparse text. So not the right fit
 KNN, linear SVM	- similar to LR but no probabilies output
 
# parameters were tuned via grid search in model.tune()
'''
DETECTORS = {"nb": MultinomialNB(alpha=0.3), "lr": LogisticRegression(C=10, max_iter=1000),   # tuned by tune()
			 "mlp": MLPClassifier(hidden_layer_sizes=(100,), early_stopping=True, random_state=0)}

WORDS = r"(?u)\b\w\w+\b"        # sklearn default, symbols dropped
MARKDOWN = WORDS + r"|[#*]+"    # also counts markdown runs like ** and ## as tokens


def build_data_split(df:pd.DataFrame, test_size=0.2, seed=0):
	""" split df by source_id, so every prompt is fully in train or fully in test """
	gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
	train_idx, test_idx = next(gss.split(df, groups=df["source_id"]))
	train, test = df.iloc[train_idx], df.iloc[test_idx]
	return train, test


def human_vs(df:pd.DataFrame, gen:str):
	""" human vs one generator. returns text, is_ai, source_id """
	d = df[df["model"].isin(["human", gen])]
	return d["text"], d["is_ai"], d["source_id"]


def bootstrap(y, pred, prob, groups, n=1000, seed=0):
	"""
	95% intervals for acc and auroc. each round resamples whole source_ids with replacement,
	done as row weights instead of copying rows. called by score
	"""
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

	acc_lo, acc_hi = np.percentile(accs, [2.5, 97.5])
	auc_lo, auc_hi = np.percentile(aucs, [2.5, 97.5])
	return {"acc_lo": acc_lo, "acc_hi": acc_hi, "auroc_lo": auc_lo, "auroc_hi": auc_hi}


def score(vectorizer, clf, xte, yte, groups) -> dict:
	"""
	metrics for one fitted detector on one test set, plus bootstrap intervals.
	wrong keeps the AI probability of misclassified rows for misclassified
	
 	AUROC = performance metric for discrimination. 
  	 Tells us how well bin classifier can distinguish betwen 2 classes. The probability that the detector scores a random generated document above a random human one. 
  	 	- https://glassboxmedicine.com/2019/02/23/measuring-performance-auc-auroc/
 """
	Xte = vectorizer.transform(xte)   # reuse vocabulary from train
	pred, prob = clf.predict(Xte), clf.predict_proba(Xte)[:, 1]

	return {"acc": accuracy_score(yte, pred),
			"auroc": roc_auc_score(yte, prob),
			"recall_human": recall_score(yte, pred, pos_label=0),
			"recall_ai": recall_score(yte, pred, pos_label=1),
			"wrong": pd.Series(prob, index=xte.index)[pred != yte],
			**bootstrap(yte, pred, prob, groups)}


def sweep(train, test, name, clf, by=None, **tfidf):
	"""
	the core experiment, every run_ function calls it. fits one detector per train generator,
	then scores it on every test generator. by="domain" also splits each test set by that column.
	tfidf goes to TfidfVectorizer, e.g. token_pattern (run_extension) or ngram_range (run_features)
	"""
	groups = test.groupby(by) if by else [(None, test)]

	scores = []
	for g1 in ingest.generators(train):
		print(time.strftime("%H:%M:%S"), name, "train", g1, by or "", flush=True)   # heartbeat, a full run takes a while
		xtr, ytr, _ = human_vs(train, g1)
		vectorizer = TfidfVectorizer(**tfidf)
		clf.fit(vectorizer.fit_transform(xtr), ytr)

		for g2 in ingest.generators(test):
			for key, part in groups:
				row = {"detector": name, "train_gen": g1, "test_gen": g2}
				if by:
					row[by] = key
				row.update(score(vectorizer, clf, *human_vs(part, g2)))
				scores.append(row)

	return pd.DataFrame(scores)

"""
NB: alhpa = additive smoothing/laplace smoothing - handles the problem of zero occurences/probabililty.
 - https://scikit-learn.org/stable/auto_examples/neural_networks/plot_mlp_alpha.html#sphx-glr-auto-examples-neural-networks-plot-mlp-alpha-py
 - https://en.wikipedia.org/wiki/Additive_smoothing
 
LR: C = inverse of regularization strength - inverse L2 strength. Larger = less regulaization and larger weights.
 - https://stackoverflow.com/questions/22851316/what-is-the-inverse-of-regularization-strength-in-logistic-regression-how-shoul
 - https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression.predict 

MLP: hidden_layer_size = number of hidden neurons in ith hidden layer - model capacity
 - https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
"""
GRIDS = {"nb": {"alpha": [0.01, 0.03, 0.1, 0.3, 1.0]},
		 "lr": {"C": [1, 3, 10, 30, 100]},
		 "mlp": {"hidden_layer_sizes": [(50,), (100,), (200,)]}}


def tune(train:pd.DataFrame, folds=3):
	"""
	cross validated AUROC for every GRIDS setting, per detector and train generator, on the train split only.
	the best settings are hard coded in DETECTORS
	"""
	rows = []
	for name, grid in GRIDS.items():
		for gen in ingest.generators(train):
			x, y, groups = human_vs(train, gen)
			pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", clone(DETECTORS[name]))])   # tfidf refit per fold
			params = {f"clf__{k}": v for k, v in grid.items()}
			search = GridSearchCV(pipe, params, scoring="roc_auc", cv=GroupKFold(folds), n_jobs=4)
			search.fit(x, y, groups=groups)

			for setting, cv in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
				rows.append({"detector": name, "train_gen": gen, "setting": str(list(setting.values())[0]), "cv_auroc": cv})

	return pd.DataFrame(rows)


def misclassified(grid:pd.DataFrame, df:pd.DataFrame, n=3):
	""" the n most confident errors per grid cell and class, joined with their test rows. grid comes from run_sweep """
	_, test = build_data_split(df)

	cells = []
	for _, cell in grid.iterrows():
		w = test.loc[cell["wrong"].index, ["source_id", "domain", "model", "is_ai", "text"]]
		w = w.assign(detector=cell["detector"], train_gen=cell["train_gen"], test_gen=cell["test_gen"], prob=cell["wrong"])
		w = w.iloc[(w["prob"] - 0.5).abs().argsort()[::-1]]   # most confident mistakes first
		cells.append(w.groupby("is_ai").head(n))

	return pd.concat(cells)


def run_sweep(df:pd.DataFrame):
	""" the main grid, every detector on the main split """
	train, test = build_data_split(df)
	return pd.concat([sweep(train, test, name, clf) for name, clf in DETECTORS.items()])


CHAT = {"chatgpt", "gpt4", "gpt4o", "gpt5", "gpt6", "mistral-chat", "mpt-chat", "cohere-chat", "llama-chat"}

def transfer_type(train_gen, test_gen):
	""" label one grid cell by the kind of transfer it measures """
	if train_gen == test_gen:
		return "same generator"
	if train_gen in CHAT and test_gen in CHAT:
		return "within chat"
	if train_gen not in CHAT and test_gen not in CHAT:
		return "within completion"
	return "across paradigm"


def run_domains(df:pd.DataFrame, name, clf):
	""" one detector trained on every domain, scored on each test domain separately """
	train, test = build_data_split(df)
	out = sweep(train, test, name, clf, by="domain")
	out["transfer"] = [transfer_type(a, b) for a, b in zip(out["train_gen"], out["test_gen"])]
	return out


def run_extension(df:pd.DataFrame, ext:pd.DataFrame, token_pattern=WORDS):
	"""
	every detector on the 7 generator set (ingest.load(generated=True)).
	reuses the train and test source_ids of the main split, since generate.py sampled the prompts from it
	"""
	train, test = extension_split(df, ext)

	results = []
	for name, clf in DETECTORS.items():
		results.append(sweep(train, test, name, clone(clf), token_pattern=token_pattern))

	return pd.concat(results)


def extension_split(df:pd.DataFrame, ext:pd.DataFrame):
	""" split ext by the train source_ids of the main split, used by run_extension and run_features """
	train_ids = set(build_data_split(df)[0]["source_id"])
	in_train = ext["source_id"].isin(train_ids)
	return ext[in_train], ext[~in_train]


# bag of words baseline vs features that keep word order or spelling, all on the tuned LR
FEATURES = {"words": {},
			"word 1-2 grams": {"ngram_range": (1, 2)},
			"char 3-5 grams": {"analyzer": "char_wb", "ngram_range": (3, 5)}}   # char_wb stays inside word boundaries

def run_features(df:pd.DataFrame, ext:pd.DataFrame):
	"""
	LR on the 7 generator set once per FEATURES entry. checks whether the transfer gap
	of run_extension comes from bag of words being too weak
	"""
	train, test = extension_split(df, ext)

	results = []
	for feature, tfidf in FEATURES.items():
		res = sweep(train, test, "lr", clone(DETECTORS["lr"]), **tfidf)
		res["features"] = feature
		results.append(res)

	out = pd.concat(results)
	out["transfer"] = [transfer_type(a, b) for a, b in zip(out["train_gen"], out["test_gen"])]
	return out


def vendor(gen):
	""" openai for every gpt, else the RAID name before -chat, e.g. mistral-chat -> mistral """
	return "openai" if gen in ingest.RAID_GPT else gen.split("-")[0]

def run_vendors(df:pd.DataFrame, vendors:pd.DataFrame):
	"""
	LR on the 11 RAID generators (ingest.load(vendors=True)), split like run_extension.
	checks whether the completion vs chat gap holds inside and across vendors
	"""
	train, test = extension_split(df, vendors)

	out = sweep(train, test, "lr", clone(DETECTORS["lr"]))
	out["transfer"] = [transfer_type(a, b) for a, b in zip(out["train_gen"], out["test_gen"])]
	out["same_vendor"] = [vendor(a) == vendor(b) for a, b in zip(out["train_gen"], out["test_gen"])]
	return out


def run_learning_curve(df:pd.DataFrame, name, clf, fracs=(0.1, 0.25, 0.5, 1.0), seed=0):
	"""
	rerun sweep on growing fractions of the training prompts with the test set fixed.
	subsamples by source_id so no prompt crosses train and test
	"""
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
