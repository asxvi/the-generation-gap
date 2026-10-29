from pathlib import Path
import urllib.request

import duckdb

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DB_PATH = DATA_DIR / "raid.db"
CSV_PATH = DATA_DIR / "train_none.csv"
CSV_URL = "https://dataset.raid-bench.xyz/train_none.csv"

ERA = {"gpt2": "2019", "gpt3": "2020", "chatgpt": "2022", "gpt4": "2023"}

QUERY = f"""
with base as (
  select *, regexp_split_to_array(trim(generation), '\\s+') as words
  from raid
  where model = 'human'
     or (model in ('gpt2', 'gpt3', 'chatgpt', 'gpt4')
         and decoding = 'sampling' and repetition_penalty = false)
  qualify count(*) over (partition by generation) = 1
)
select
  id, source_id, model, domain,
  coalesce(map_extract(map {ERA}, model)[1], 'human') as era,
  (model <> 'human')::int as is_ai,
  array_to_string(words[1:300], ' ') as text,
  least(len(words), 300) as n_words
from base
where len(words) >= 50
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


def load(db=DB_PATH):
  ''' creates and loads our dataset based on QUERY global from ingest.py '''
  with duckdb.connect(db, read_only=True) as con:
      return con.sql(QUERY).df()


def get(tablename, db=DB_PATH):
  with duckdb.connect(db, read_only=True) as con:
    return con.sql(f"SELECT * FROM {tablename}").df() 


def df_to_table(df, tablename, db=DB_PATH):
  '''convert in memory df into duckdb table with inside of db'''
  with duckdb.connect(db) as con:
    con.sql(f"CREATE TABLE IF NOT EXISTS {tablename} AS SELECT * FROM df")


if __name__ == "__main__":
    build_db()
