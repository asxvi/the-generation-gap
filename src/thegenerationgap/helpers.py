from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold


def check_leak(df):
    ''' 
        check if df(using global QUERY query) leaks using LogisticRegression and DecisionTreeClassifier
        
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

