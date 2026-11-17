# The Generation Gap

Do AI text detectors trained on one GPT generator work on the others? This project trains Naive Bayes, logistic regression, and an MLP on TF-IDF features and tests each detector on every GPT generator.

- [Initial proposal](./docs/project-proposal-412.pdf)
- [RAID data source](https://github.com/liamdugan/raid)

## Getting Started

```sh
uv sync
uv run python -m thegenerationgap.ingest   # one time, downloads RAID (800 MB) and builds data/raid.db

uv run thegenerationgap
```

## Sources and References

- [lessons learned](./docs/lessons-learned.md)
- [papers](./docs/papers/)
- [etc](./docs/sources.md)
