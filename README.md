# The Generation Gap
Detecting AI Generated Text Across Model Generations:  A Comparative Study of Classifier Robustness Over Time 

[Initial Proposal](./docs/proposal-cs412.pdf)

[RAID Data Source](https://github.com/liamdugan/raid)

---

## Getting Started
```sh
uv sync
uv run python -m thegenerationgap.ingest   # *ONETIME* downloads RAID (800 MB) and builds data/raid.db

uv run thegenerationgap
```