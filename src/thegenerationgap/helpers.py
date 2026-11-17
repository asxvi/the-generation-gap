from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
import pandas as pd

from thegenerationgap import ingest, model


def check_leak(df):
    ''' 
        check if df(from ingest.load) leaks using LogisticRegression and DecisionTreeClassifier
        
        Returns 1 dict per classifier {model: cross_val_score.mean()}
    '''
    lr_rv, dt_rv = {}, {}
    for m in ["gpt2", "gpt3", "chatgpt", "gpt4"]:
        d = df[df["model"].isin(["human", m])]
        X = d[["n_words"]]
        y = d["is_ai"]
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        lr = cross_val_score(LogisticRegression(), X, y, cv=cv)
        dt = cross_val_score(DecisionTreeClassifier(max_depth=3), X, y, cv=cv).mean()
        
        lr_rv[m] = lr.mean().round(3)
        dt_rv[m] = dt.mean().round(3)
    
    return lr_rv, dt_rv


def length_test(max_words=200, lengths=(25, 50, 100, 200), seed=0):
    """ LR sweep on prompts with max_words in all 5 sources, cut to each length so only length changes.
        Returns mean acc and auroc per transfer type (rows) and length (columns) """
    full = ingest.load(n_words=max_words)
    rows = []
    for n in lengths:
        df = full.assign(text=full["text"].str.split().str[:n].str.join(" "))
        train, test = model.build_data_split(df, seed=seed)
        grid = model.sweep(train, test, "lr", LogisticRegression(max_iter=1000))
        grid["transfer"] = [model.transfer_type(a, b) for a, b in zip(grid["train_gen"], grid["test_gen"])]
        means = grid.groupby("transfer")[["acc", "auroc"]].mean().reset_index()
        rows.append(means.assign(words=n))
    return pd.concat(rows).pivot(index="transfer", columns="words", values=["acc", "auroc"]).round(3)
