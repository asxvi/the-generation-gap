import pandas as pd


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit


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



train, test = build_data_split()
xt, yt, xte, yte = build_datasets(train, test, 'gpt3', 'gpt4')