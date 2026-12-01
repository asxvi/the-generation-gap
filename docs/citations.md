# Citations

Ten total, six already in `references.bib` and four new below. Each one backs a decision in the code or a claim in the report.

## Decisions and their citations

| Decision | Code | Citation |
|---|---|---|
| RAID as the data source, human and AI text answering the same prompts | `ingest.query`, `generate.prompts` | `dugan2024raid` |
| TF-IDF with LR as the detector baseline | `model.DETECTORS` | `solaiman2019release` |
| NB and LR as a generative and discriminative pair, learning curve to compare them | `model.DETECTORS`, `model.run_learning_curve` | `ng2002discriminative` |
| Every text cut to the same length, plus the length test | `ingest.N_WORDS`, `helpers.length_test` | `ippolito2020automatic` (longer text is easier to detect) |
| Only sampled decoding and no repetition penalty | `ingest.query` | `ippolito2020automatic` (decoding changes detectability), `dugan2024raid` (repetition penalty evades detectors) |
| Train on one generator, test on every other, also per domain | `model.sweep`, `model.run_domains` | `wang2024m4` |
| Bag of words limitation, fluency features left as future work | report limitations | `gehrmann2019gltr`, `mitchell2023detectgpt` |

Related work only, no code decision behind them: `dugan2023realorfake`, `kirchenbauer2023watermark`, `allam2025textclassification`. The last is the only broad ML survey, so it is the first to cut if a slot is needed.

## New BibTeX

For `references.bib`. Written from memory, so check authors, venue, and year against each paper before submitting.

```bibtex
@techreport{solaiman2019release,
  author      = {Irene Solaiman and Miles Brundage and Jack Clark and Amanda Askell and Ariel Herbert-Voss and Jeff Wu and Alec Radford and others},
  title       = {Release Strategies and the Social Impacts of Language Models},
  institution = {OpenAI},
  year        = {2019},
  eprint      = {1908.09203},
  archivePrefix = {arXiv},
}

@inproceedings{ng2002discriminative,
  author    = {Andrew Y. Ng and Michael I. Jordan},
  title     = {On Discriminative vs. Generative Classifiers: A Comparison of Logistic Regression and Naive {Bayes}},
  booktitle = {Advances in Neural Information Processing Systems 14 (NIPS)},
  year      = {2002},
}

@inproceedings{ippolito2020automatic,
  author    = {Daphne Ippolito and Daniel Duckworth and Chris Callison-Burch and Douglas Eck},
  title     = {Automatic Detection of Generated Text is Easiest when Humans are Fooled},
  booktitle = {Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year      = {2020},
}

@inproceedings{wang2024m4,
  author    = {Yuxia Wang and Jonibek Mansurov and Petar Ivanov and Jinyan Su and Artem Shelmanov and Akim Tsvigun and others},
  title     = {{M4}: Multi-generator, Multi-domain, and Multi-lingual Black-Box Machine-Generated Text Detection},
  booktitle = {Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  year      = {2024},
}
```
