# Sentiment in Indian Election Manifestos

How much does the choice of sentiment method change the conclusions we draw about political parties? This extension of my 2024 text-mining study compares four methods on **21 English Lok Sabha manifestos from six parties, covering 2009–2024**.

[Original project](https://github.com/Sukrit0210/indian-manifesto-text-mining) · [Full report](REPORT.md) · [References and method notes](REFERENCES.md)

## Main findings

- **The dictionary choice affects coverage and labels.** The pilot's 43 words matched 28.2% of passages. Lexicoder matched 77.9%. The two dictionaries agreed on 46.4% of passage labels.
- **The two transformers were closely aligned in score rankings.** Twitter-RoBERTa and ParlaSent had a passage-level Spearman correlation of 0.852, with 62.0% exact label agreement.
- **Party comparisons can change direction.** With at least 10 weighted passages per party within an election and topic, the pilot and RoBERTa reversed 145 of 415 orderings (34.9%). RoBERTa and ParlaSent reversed 80 of the same 415 (19.3%). For this pair, 4 of 176 orderings reversed when each method had to show a gap of at least five percentage points. Across all 2,490 exploratory page tests, none had a pooled adjusted p-value at or below 0.05.
- **The behavioural checks use manifesto passages.** The methods scored 1,319 cases covering party-name swaps, simulated OCR and three direct negation edits. The evaluation measures agreement and sensitivity within the corpus. Accuracy remains open without independent sentiment labels.

![Sentiment shares for four methods on passages and short statements](outputs/comparison/figures/sentiment_shares.png)

## Dataset

| Party | Elections covered |
|---|---|
| BJP, Congress, CPI(M) | 2009, 2014, 2019, 2024 |
| AIADMK | 2009, 2014, 2019 |
| DMK, TMC | 2014, 2019, 2024 |

The PDFs yield **9,572 passages** and **15,376 short statements**. ManifestoBERTa assigned the statements to 56 policy categories, covering **9,493 passages**. The remaining 79 passages contribute to all-passage sentiment results. Passage and statement IDs track the PDF page and edition. The project uses existing English editions. [Master passages](data/processed/master_passages.csv) · [Source inventory](data/sources.csv) · [Edition notes](data/edition_notes.md)

## Methods

| Method | Role |
|---|---|
| Original 43-word lexicon | Reproduces the pilot's sentiment baseline |
| Lexicoder LSD2015 | Adds a published dictionary for political text, including negated phrases |
| CardiffNLP Twitter-RoBERTa | Predicts three sentiment probabilities |
| XLM-R-ParlaSent | Supplies a continuous sentiment score, six rounded categories and a shared three-category label |
| ManifestoBERTa | Assigns policy categories to short statements |
| BART-MNLI | Tests sensitivity to the wording of a neutral hypothesis on a 1,050-passage sample |

The comparison evaluates all four main sentiment methods on the same text at each level. The 540 sensitivity settings vary the text unit, aggregation, topic coverage, minimum party gap and ParlaSent cutoffs.

## Run locally

Use 64-bit Python 3.14 on Windows. Put the English PDFs in `data/raw/` using the filenames in the source inventory. From the repository root, run the following or open `run_all.py` in VS Code and select **Run Python File**.

```powershell
py -3.14 run_all.py
```

The runner creates `.venv314/` and checks the CUDA setup when it installs dependencies. Internet access is needed for the first run to fetch models and Lexicoder. ParlaSent's weight file is about 2.24 GB. For PDFs in another folder, pass `--pdf-dir "PATH_TO_PDFS"`.

| Stage | Task |
|---|---|
| 1–3 | Build passages from the PDFs, reproduce pilot and RoBERTa scores, and assign policy topics |
| 4–7 | Generate the original figures and run the disagreement, perturbation and BART audits |
| 8–9 | Score passages and statements with the four methods, then compare labels, scores and coverage |
| 10 | Vary analysis choices and run manifesto resampling and page tests |
| 11 | Test all four methods on controlled edits to manifesto passages |
| 12 | Render nine comparison figures in PNG and SVG |

To regenerate the four-method outputs after a successful run, use `py -3.14 run_all.py --start 8`. This reuses stages 1–7, including the statement topics and saved perturbations. To regenerate figures from saved comparison tables, use `py -3.14 run_all.py --start 12`. The `--no-third-model` option skips BART inference in stage 7.

## Results and figures

| Question | Files |
|---|---|
| How often do methods agree? | [Agreement and correlations](outputs/comparison/agreement.csv) · [Agreement figure](outputs/comparison/figures/agreement.png) · [Dictionary coverage](outputs/comparison/coverage.csv) |
| What did each method say about the same text? | [108 source-linked examples](outputs/comparison/source_examples.csv) with all four predictions, dictionary match counts and PDF pages |
| What changes by party, election or topic? | [Party and election](outputs/comparison/party_year.csv) · [Policy topics](outputs/comparison/party_year_topic.csv) · [ParlaSent's six categories](outputs/comparison/parlasent_six.csv) |
| How sensitive are the party comparisons? | [Party gaps](outputs/comparison/party_gaps.csv) · [Specification curve](outputs/comparison/figures/specification_curve.png) · [Gap thresholds](outputs/comparison/figures/gap_sensitivity.png) |
| How much does document composition matter? | [Bootstrap intervals](outputs/comparison/manifesto_bootstrap.csv) · [Manifesto omissions](outputs/comparison/leave_one_manifesto_out.csv) · [Page tests](outputs/comparison/page_tests.csv) |
| How do the methods respond to controlled edits and prompt changes? | [Behavioural tests](outputs/comparison/behavior_summary.csv) · [BART prompt comparison](outputs/sensitivity/expanded/bart_agreement.csv) |

The [reference folder](reference/) contains an earlier snapshot for reproduction checks. In this run, the master passage file matched it byte for byte and both original sentiment labels matched on all 9,572 passage IDs. See the [report](REPORT.md) for the new conclusions and limitations.
