from pathlib import Path
import urllib.request

import duckdb

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DB_PATH = DATA_DIR / "raid.db"
CSV_PATH = DATA_DIR / "train_none.csv"
CSV_URL = "https://dataset.raid-bench.xyz/train_none.csv"

GENERATORS = {"gpt2": "2019", "gpt3": "2022", "chatgpt": "2022", "gpt4": "2023"}   # RAID gpt3 is text-davinci-002


# number of words for the corpus can be a give away when trainig the model as showed thru deciesion tree and linreg.
# we must select a valid bound of words that does not lead to this leakage 
# texts shorter than N_WORDS are dropped, longer ones are cut, so every text is exactly N_WORDS
N_WORDS = 100

# filter on only GPT and human models where source_id is present in all of them, so we have the same prompts
# then store only N_WORDS from the corpus to use as our text
def query(n_words=N_WORDS):
  return f"""
with base as (
  select *, list_filter(regexp_split_to_array(regexp_replace(generation, '<[^>]+>', ' ', 'g'), '\\s+'), lambda x: x <> '') as words   -- drop html tags, only human imdb reviews have them 
  from raid
  where 
    model = 'human'
    or (model in ('gpt2', 'gpt3', 'chatgpt', 'gpt4')
    and decoding = 'sampling' and repetition_penalty = false)
  qualify count(*) over (partition by generation) = 1
)
select
  id, source_id, model, domain,
  coalesce(map_extract(map {GENERATORS}, model)[1], 'human') as year,
  (model <> 'human')::int as is_ai,
  array_to_string(words[1:{n_words}], ' ') as text,
  least(len(words), {n_words}) as n_words
from base
where len(words) >= {n_words}
qualify count(*) over (partition by source_id) = 5
order by source_id, model   -- fixed row order, the MLP depends on it
"""


def connect(db=DB_PATH, read_only=False):
  ''' get duckdb connection'''
  return duckdb.connect(db, read_only=read_only)


def build_db():
  '''downloads RAID (800 MB) and builds data/raid.db'''
  
  DATA_DIR.mkdir(exist_ok=True)
  if not CSV_PATH.exists():
    urllib.request.urlretrieve(CSV_URL, CSV_PATH)
  with duckdb.connect(str(DB_PATH)) as con:
    con.sql(f"create or replace table raid as select * from read_csv('{CSV_PATH}')")


def load(db=DB_PATH, n_words=N_WORDS):
  ''' creates and loads our dataset, every text cut to exactly n_words '''
  with duckdb.connect(db, read_only=True) as con:
      return con.sql(query(n_words)).df()


def get(tablename, db=DB_PATH):
  with duckdb.connect(db, read_only=True) as con:
    return con.sql(f"SELECT * FROM {tablename}").df() 


def df_to_table(df, tablename, db=DB_PATH, drop=False):
  '''convert in memory df into duckdb table with inside of db'''
  with duckdb.connect(db) as con:
    if drop:
      con.sql(f"DROP TABLE IF EXISTS {tablename};")  
    con.sql(f"CREATE TABLE IF NOT EXISTS {tablename} AS SELECT * FROM df;")


if __name__ == "__main__":
    build_db()
