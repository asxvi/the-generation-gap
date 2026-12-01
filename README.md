# The Generation Gap

Do AI text detectors trained on one GPT generator work on the others? This project trains Naive Bayes, logistic regression, and an MLP on TF-IDF features and tests each detector on every GPT generator, from GPT-2 (2019) to GPT-6.1 Terra (2026).

- [Initial proposal](./docs/project-proposal-412.pdf)
- [RAID data source](https://github.com/liamdugan/raid)

## Getting Started

```sh
uv sync
uv run thegenerationgap
```

The first run downloads RAID (800 MB) and builds `data/raid.db`. Every run writes the figures and tables to `report/figures/`.

## Data

- `data/raid.db`: RAID human text and GPT-2, GPT-3 (`text-davinci-002`), ChatGPT, GPT-4.
- `data/generated/`: gpt-4o, gpt-5, and gpt-6.1-terra replies to 1400 RAID prompts, made by `generate.py`. Committed, so no API key is needed. Rerunning `generate.py` costs money and needs `OPENAI_API_KEY` in `.env`.

## Sources and References

- [lessons learned](./docs/lessons-learned.md)
- [papers](./docs/papers/)
- [etc](./docs/sources.md)
