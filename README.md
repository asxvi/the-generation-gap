# The Generation Gap

Do AI text detectors trained on one generator work on others? This study trains Naive Bayes, logistic regression, an MLP (TF-IDF), and a fine tuned RoBERTa on one generator and tests each on every other, across seven OpenAI generators from GPT-2 (2019) to GPT-6.1 Terra (2026) and eleven RAID generators from five vendors.

Transfer follows the generation paradigm (completion or chat) more than release year or vendor. The gap is largest for simple detectors and scarce training data. RoBERTa with enough data bridges most of it, except for GPT-2.

- [Final report](./docs/CS412-alex-stanson-final.pdf)
- [RAID data source](https://github.com/liamdugan/raid)

## Getting Started

```sh
uv sync
uv run thegenerationgap
```

The first run downloads RAID (800 MB) and builds `data/raid.db`. Every run writes the TF-IDF results and figures to `report/figures/`.

## RoBERTa (GPU)

`src/thegenerationgap/roberta.py` runs alone on a GPU, for example a Colab T4 (see `notebooks/roberta-colab.ipynb`).

```sh
uv run python -m thegenerationgap.roberta export   # writes data/roberta/main.csv and extension.csv
# on the GPU, with roberta.py and the two csvs
python roberta.py extension.csv roberta_extension.csv
python roberta.py main.csv roberta_main.csv
```

Results are in `report/figures/roberta_*.csv`.

## Data

- `data/raid.db`: RAID human text and the eleven RAID generators.
- `data/generated/`: gpt-4o, gpt-5, and gpt-6.1-terra replies to 1,400 RAID prompts, made by `generate.py`. Committed, so no API key is needed. Rerunning `generate.py` costs money and needs `OPENAI_API_KEY` in `.env`.
