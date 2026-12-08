# Sentiment in Indian Election Manifestos

**Comparing sentiment measurements across Indian Lok Sabha manifestos, 2009–2024**

[Reproduce the study](README.md) · [References and method notes](REFERENCES.md) · [Comparison outputs](outputs/comparison/)

## 1. Summary

This study extends my 2024 manifesto analysis to 21 English manifestos from six parties. It compares an original 43-word lexicon, Lexicoder, Twitter-RoBERTa and XLM-R-ParlaSent on 9,572 passages and 15,376 short statements. ManifestoBERTa supplies a shared policy vocabulary for comparisons within issues.

The methods disagree about how much text is neutral and, in some cases, which party uses more negative language. RoBERTa and ParlaSent gave similar rankings of individual passages by continuous score, with a Spearman correlation of 0.852, while assigning the same discrete label to 62.0%. Within the same election and policy topic, their negative shares reversed the ordering in 80 of 415 party comparisons with at least 10 weighted passages per party. Requiring a five-percentage-point gap under both methods left 4 reversals among 176 eligible comparisons. None of the 2,490 exploratory page tests met the pooled Benjamini–Hochberg threshold of 0.05. The reversals describe differences in measurement within the corpus.

## 2. Data

| Party | Elections included | Manifestos |
|---|---|---:|
| BJP | 2009, 2014, 2019, 2024 | 4 |
| Congress | 2009, 2014, 2019, 2024 | 4 |
| CPI(M) | 2009, 2014, 2019, 2024 | 4 |
| AIADMK | 2009, 2014, 2019 | 3 |
| DMK | 2014, 2019, 2024 | 3 |
| TMC | 2014, 2019, 2024 | 3 |

The corpus uses existing English editions. AIADMK 2024 is absent because a full English edition could not be verified. The source inventory documents edition and extraction decisions. Each passage includes its stable ID, document ID, party, election year, PDF page, extraction method and source link. The builder verifies the PDF hashes, extracts text with PyMuPDF, applies English OCR where needed and cleans page furniture and duplicate passages within a document. There are 8,724 passages extracted directly from PDF text and 848 from English OCR. [Sources](data/sources.csv) · [Edition notes](data/edition_notes.md) · [Source counts](data/processed/source_counts.csv)

The new run reproduced the archived master CSV byte for byte and matched the archived pilot and RoBERTa labels on all 9,572 passage IDs. Sentence segmentation and selected clause splits produced 15,376 retained statements from 9,493 passages. The other 79 passages still contribute to the whole-corpus passage results. Each retained statement has a policy label from ManifestoBERTa. All 56 categories occur in the assignments. The category names can contain stance labels such as *Agriculture and Farmers: Positive*. The four sentiment methods measure tone independently. [Master passages](data/processed/master_passages.csv) · [Archived master passages](reference/master_passages.csv) · [Statement topics](outputs/topic_segments.csv)

## 3. Methods

### Sentiment scoring

| Method | Score and label |
|---|---|
| Pilot lexicon | Counts exact matches to 22 positive and 21 negative words. The score is `(P − N) / (P + N + 1)`. Values above +0.05 are positive and values below −0.05 are negative. The middle range is neutral. |
| Lexicoder LSD2015 | Matches words, prefixes and phrases from the published dictionary. Its negated entries contribute to the opposite polarity count. It uses the pilot's score and thresholds so the comparison holds the scoring formula fixed. |
| Twitter-RoBERTa | Assigns three probabilities and chooses the largest for its label. The continuous score is positive probability minus negative probability. |
| XLM-R-ParlaSent | Predicts a scalar trained on parliamentary sentences. The raw output supplies the continuous score. Rounding and clipping gives six bins. Bins 0–1 are negative, 2–3 neutral and 4–5 positive. This gives default raw-score boundaries at 1.5 and 3.5. |

Both transformers use pretrained weights. Long inputs use token-weighted windows of up to 256 tokens. ParlaSent undergoes the same three-label comparison as the other methods, and its six-bin predictions provide a finer description of the short statements. The two contextual models were trained in different domains. Twitter-RoBERTa uses social media data, while ParlaSent uses parliamentary speech. [Pinned checkpoints](data/models.json) · [Scoring code](src/four_methods.py) · [References and mapping](REFERENCES.md)

### Policy topics, rankings and sensitivity

The primary topic comparison scores each full passage. Its weight is split across the assigned topics in proportion to the number of statements in each topic. If three out of four statements have the same topic, the passage contributes 0.75 to that topic. For each election and topic, the analysis compares every eligible pair of parties by the difference in their weighted negative shares. Opposite signs indicate a reversal. If either gap is zero within numerical tolerance, it counts as a tie.

The sensitivity analysis compares five views of the text.

| View | How the sentiment scores and topics enter the comparison |
|---|---|
| Direct passages | Score each passage and use its fractional topic weights |
| Statements, equal weight | Score each statement in its own topic and give retained statements equal weight within a passage |
| Statements, word-count weight | Score each statement in its own topic and weight it by its share of the passage's retained words |
| Pooled statements, equal weight | Average statement scores or probabilities, label the passage and apply its original topic weights |
| Pooled statements, word-count weight | Apply the same pooling with word-count weights |

The grid varies minimum topic weight per party (5, 10, 20), the minimum absolute party gap under **both** methods (0, 2, 5 percentage points) and the ParlaSent boundaries (1.25/3.75, 1.5/3.5, 1.75/3.25). Pairs involving ParlaSent use all three cutoff settings. Pairs involving the other methods use their defaults. This gives 540 settings across the six method pairs. Each compares parts of the same corpus. The separate continuous-score analysis compares party ranks within an election and topic when at least three parties meet the coverage threshold. [Sensitivity code](src/10_robustness.py) · [Settings and denominators](outputs/comparison/specifications.csv)

### Validation and uncertainty

All evaluations use the Indian manifesto corpus. The behavioural checks start with recorded source passages and apply direct negation edits, party-name swaps or simulated OCR. The BART-MNLI audit compares two prompts on the same 1,050 manifesto passages.

For corpus-wide agreement and negative-share differences, 5,000 paired resamples draw whole manifestos with replacement. A separate omission analysis removes each manifesto in turn. At the primary topic coverage threshold of ten, an exploratory permutation test swaps the two methods within each PDF page as a block and tests the difference between their party gaps. The analysis reports Benjamini–Hochberg adjustments within method pairs and across all 2,490 tests. The test assumes exchangeable method labels and independent page blocks under its null. [Validation code](src/11_validation.py) · [Uncertainty code](src/uncertainty.py)

## 4. Label distribution and agreement

| Method | Negative passages | Neutral passages | Positive passages | Negative statements |
|---|---:|---:|---:|---:|
| Pilot lexicon | 408 (4.3%) | 6,979 (72.9%) | 2,185 (22.8%) | 567 (3.7%) |
| Lexicoder | 1,455 (15.2%) | 2,802 (29.3%) | 5,315 (55.5%) | 2,593 (16.9%) |
| RoBERTa | 913 (9.5%) | 6,366 (66.5%) | 2,293 (24.0%) | 2,149 (14.0%) |
| ParlaSent | 1,426 (14.9%) | 2,980 (31.1%) | 5,166 (54.0%) | 3,001 (19.5%) |

The pilot and RoBERTa assigned neutral most often. Lexicoder and ParlaSent assigned positive most often. Lexicoder and ParlaSent had similar corpus-wide negative shares, with a difference of 0.3 percentage points. Resampling whole manifestos gave a 95% interval of −1.7 to +2.1 points for that difference. Their 63.0% passage agreement still leaves 3,542 passages with different labels. [Full distributions](outputs/comparison/label_distribution.csv) · [Bootstrap estimates](outputs/comparison/manifesto_bootstrap.csv)

![Sentiment label distribution across methods and text units](outputs/comparison/figures/sentiment_shares.png)

| Pair | Passage agreement | Passage κ | Passage score ρ | Statement agreement | Statement κ | Statement score ρ |
|---|---:|---:|---:|---:|---:|---:|
| Pilot / Lexicoder | 46.4% | 0.179 | 0.335 | 45.4% | 0.148 | 0.314 |
| Pilot / RoBERTa | 64.8% | 0.228 | 0.324 | 62.5% | 0.168 | 0.300 |
| Pilot / ParlaSent | 45.2% | 0.148 | 0.283 | 40.6% | 0.118 | 0.270 |
| Lexicoder / RoBERTa | 52.0% | 0.270 | 0.599 | 53.5% | 0.284 | 0.596 |
| Lexicoder / ParlaSent | 63.0% | 0.369 | 0.552 | 61.6% | 0.378 | 0.566 |
| RoBERTa / ParlaSent | 62.0% | 0.416 | 0.852 | 62.8% | 0.446 | 0.867 |

κ adjusts agreement for the two methods' label frequencies. Spearman ρ compares the ranks of their continuous scores. RoBERTa and ParlaSent gave the highest κ and ρ at both levels. The pilot and RoBERTa had higher raw passage agreement, which includes 5,064 passages where both chose neutral. The 95% manifesto-resampling intervals for passage agreement were 61.4–68.1% for the pilot and RoBERTa and 60.0–64.0% for RoBERTa and ParlaSent. [Agreement](outputs/comparison/agreement.csv) · [Label cross-tabulations](outputs/comparison/confusion.csv) · [Agreement intervals](outputs/comparison/figures/agreement_intervals.png)

### Dictionary coverage and problem words

The pilot matched a term in 2,698 passages (28.2%) and 3,243 statements (21.1%). Lexicoder matched 7,452 passages (77.9%) and 11,206 statements (72.9%). Of the 5,246 passage disagreements between the pilot and ParlaSent, 4,360 (83.1%) occurred when the pilot had no matches. [Coverage table](outputs/comparison/coverage.csv)

Removing *poverty* and *unemployment* from the pilot's negative counts changed 105 passage labels and brought the negative total from 408 to 328. In the existing cue audit, pilot–RoBERTa disagreement was 35.2% overall, 48.3% among the 811 passages with a negation cue and 72.5% among the 51 passages with both a commitment and a problem cue. For example, passage `BJP-2009-p017-b008-i001` proposes food security and the elimination of hunger. The pilot labelled it negative. Lexicoder, RoBERTa and ParlaSent labelled it positive. The audit highlights the difference between words naming a problem and the tone of a proposed response. [Issue-word check](outputs/comparison/issue_words.csv) · [Cue audit](outputs/disagreement_by_cue.csv) · [Passage scores](outputs/comparison/passages.csv)

### Examples from the manifestos

The local run generated 108 example rows across six method pairs, two text units and three relationships. Each group contains three examples from different manifestos, selected with a fixed seed. A statement can appear for more than one pair. The statements below show full agreement, a neutral label alongside a polar label, and opposite polarities. The scores in parentheses are rounded to two decimal places and use each method's own scale. The agreement table above gives the corpus-wide frequencies. [Source-linked examples with full text and PDF URLs](outputs/comparison/source_examples.csv)

| Statement or excerpt | PDF page and statement ID | Pilot | Lexicoder | RoBERTa | ParlaSent |
|---|---|---|---|---|---|
| “… Scheme will be created for Skill Development and Educational Opportunities for the Children of the Farmers of our nation …” | p. 10 · `TMC-2014-p010-g005-s001` | Positive (+0.50) | Positive (+0.83) | Positive (+0.72) | Positive (4.86) |
| “India can achieve this goal provided the people seriously set to this task.” | p. 5 · `BJP-2009-p005-b005-i001-s001` | Neutral (0.00) | Positive (+0.50) | Positive (+0.75) | Positive (4.77) |
| “The BJP government is hindering development by not properly allocating funds to Tamil Nadu.” | p. 17 · `DMK-2024-p017-b028-i001-s001` | Positive (+0.50) | Negative (−0.67) | Negative (−0.86) | Negative (−0.03) |
| “This is a blot on the modern face of India.” | p. 31 · `AIADMK-2009-p031-g002-s002` | Neutral (0.00) | Neutral (0.00) | Negative (−0.92) | Positive (4.10) |

All four methods labelled the TMC statement about skills and education positive. In the BJP example, the pilot found zero matches and returned neutral. Lexicoder found one positive match, and both transformers also assigned positive. In the DMK example, the pilot counted *development* as one positive match and found no negative matches. Lexicoder counted two negative matches, and both transformers labelled the statement negative. The AIADMK example produced no matches in either dictionary. RoBERTa scored it negatively, while ParlaSent placed it in the *mixed positive* bin, which maps to positive in the three-label comparison. The examples illustrate model decisions on the same text. Their correctness would require independent sentiment labels.

### What the six ParlaSent categories show

| Statement category | Count | Share |
|---|---:|---:|
| Negative | 2,250 | 14.6% |
| Mixed negative | 751 | 4.9% |
| Neutral negative | 872 | 5.7% |
| Neutral positive | 3,626 | 23.6% |
| Mixed positive | 4,448 | 28.9% |
| Positive | 3,429 | 22.3% |

The combined mixed categories contain 5,199 statements (33.8%). These are model predictions, with the six-way accuracy on manifesto text still to be measured. Equal-weight pooling changed 569 out of the 9,493 ParlaSent passage labels with retained statements (6.0%) relative to direct scoring. Word-count pooling changed 527 (5.6%). [Six-category counts](outputs/comparison/parlasent_six.csv) · [Pooling comparison](outputs/comparison/parlasent_pooling.csv)

![Six-category statement shares by manifesto](outputs/comparison/figures/six_categories.png)

## 5. Party comparisons and robustness

### Reversals in negative sentiment rankings

The table uses direct passage scoring and at least 10 weighted passages for each party. The gap is measured in percentage points. At zero minimum gap, the denominator includes ties. Increasing the gap threshold selects a different set of comparisons for each method pair.

| Method pair | Reversals, all 415 comparisons | Ties at zero minimum | Reversals with a 2-point minimum | Reversals with a 5-point minimum |
|---|---:|---:|---:|---:|
| Pilot / Lexicoder | 130/415 (31.3%) | 65 | 49/194 (25.3%) | 14/95 (14.7%) |
| Pilot / RoBERTa | 145/415 (34.9%) | 78 | 70/181 (38.7%) | 22/70 (31.4%) |
| Pilot / ParlaSent | 151/415 (36.4%) | 68 | 77/191 (40.3%) | 30/85 (35.3%) |
| Lexicoder / RoBERTa | 104/415 (25.1%) | 21 | 58/270 (21.5%) | 23/154 (14.9%) |
| Lexicoder / ParlaSent | 128/415 (30.8%) | 8 | 78/311 (25.1%) | 41/199 (20.6%) |
| RoBERTa / ParlaSent | 80/415 (19.3%) | 19 | 31/282 (11.0%) | 4/176 (2.3%) |

The two transformers had the fewest reversals under the primary setting. The pilot still reversed 34.9% of orderings against RoBERTa and 36.4% against ParlaSent. Comparing RoBERTa with the broader Lexicoder dictionary reduced the rate to 25.1%. The comparison changes both the dictionary and the matching rules. It cannot isolate the effect of coverage on its own. [All party gaps](outputs/comparison/party_gaps.csv) · [Gap sensitivity](outputs/comparison/figures/gap_sensitivity.png)

The original two-method breakdown also shows that the size of the disagreement varies by issue. In *Political Authority*, the pilot and RoBERTa assigned negative sentiment to 6.9% and 32.7% of weighted passages. In *Welfare State Expansion*, both reported 3.9% to one decimal place. The four-method tables retain the topic weights and passage counts so these differences can be read in context. [Original topic breakdown](outputs/by_topic.csv) · [Four-method topic breakdown](outputs/comparison/party_year_topic.csv)

In the 2024 agriculture category, Congress contributed 31.9 weighted passages and TMC contributed 54.5. The pilot's negative share was 7.8 points higher for Congress, and Lexicoder's was 5.0 points higher. For both transformers, Congress's negative share was 5.4 points lower. This illustrates how conclusions can change even when both methods show differences greater than five points. In a different comparison, the 2014 political authority category, RoBERTa placed AIADMK 9.2 points below BJP while ParlaSent placed it 11.3 points above. Individual examples describe the included documents.

![Reversal rates across the six method pairs](outputs/comparison/figures/reversal_matrix.png)

### Text units, thresholds and coverage

With a minimum weight of 10 and no gap floor, the RoBERTa–ParlaSent reversal rate moved from 19.3% on direct passage labels to 15.9% on equally weighted individual statements (66/415) and 14.9% on word-weighted statements (61/409). The equal- and word-weighted pooled views gave 14.9% (62/415) and 17.3% (72/415). Across all settings for this pair, reversal rates ranged from 0% to 19.8%, with a median of 10.1%. The pilot–ParlaSent pair ranged from 24.0% to 47.1%, with a median of 36.0%. The ranges capture sensitivity to the choices in the grid and to which comparisons qualify under each setting.

In the 56 direct-passage election–topic groups with at least three eligible parties and a topic weight of 10, the median continuous-score rank correlation was 0.900 for RoBERTa and ParlaSent. It was 0.500 for the pilot and RoBERTa. The six-category decomposition records how statements in each ParlaSent bin contribute to observed differences in the party gaps. Its signed contributions add up to the total gap difference, giving a way to trace individual reversals back to subsets of the text. [Specification grid](outputs/comparison/specifications.csv) · [Continuous ranks](outputs/comparison/continuous_rank_correlations.csv) · [Six-bin decomposition](outputs/comparison/reversal_components.csv)

![Specification curve for each pair of sentiment methods](outputs/comparison/figures/specification_curve.png)

### Manifesto-level sensitivity and exploratory page tests

Omitting one manifesto at a time put the pilot–RoBERTa reversal rate between 33.2% (omitting TMC 2024) and 37.3% (omitting BJP 2019). No single manifesto accounted for the overall rate. The bootstrap and omission checks describe sensitivity to the documents represented in the sample. Each party–year comparison still relies on one manifesto per party.

Across the six pairs and 415 comparisons per pair, 150 of 2,490 tests had an unadjusted p-value at or below 0.05. Five passed the within-pair Benjamini–Hochberg threshold, all from comparisons whose two methods gave the same ordering. **No reversal passed either correction, and no comparison passed the pooled correction.** The test evaluates a difference between two estimated party gaps under a page-level exchangeability assumption. It provides exploratory evidence about measurement differences in these PDFs. The checks do not establish a population-level ordering or confirm the significance of both constituent party gaps. [Manifesto omissions](outputs/comparison/leave_one_manifesto_out.csv) · [Page-test results](outputs/comparison/page_tests.csv)

## 6. Behavioural checks on manifesto passages

The four methods scored the same 1,319 passage-derived cases. These include 296 party-name swaps, 340 simulated OCR cases at each of three rates and three direct negation edits. A score can move in the expected direction while the categorical label stays fixed.

| Test and outcome | Cases | Pilot | Lexicoder | RoBERTa | ParlaSent |
|---|---:|---:|---:|---:|---:|
| Negation in a directly edited source clause, expected score direction | 3 | 0 | 3 | 3 | 2 |
| BJP–Congress name swap, label changes | 296 | 0 | 0 | 9 | 13 |
| Simulated OCR at 5% per eligible character, label changes | 340 | 16 | 30 | 17 | 22 |

At the 5% OCR setting, 287 of the 340 input texts changed. The reported case counts include unchanged texts at each rate. The negation rule found three eligible passages. That small sample supports a case-by-case reading. [All controlled cases](outputs/comparison/behavior_cases.csv) · [Summary by test and rate](outputs/comparison/behavior_summary.csv)

BART-MNLI's prompt audit used 50 passages per manifesto. Rewriting only the neutral hypothesis changed 867 of 1,050 predictions. The number of neutral predictions increased from 20 to 887. Agreement with RoBERTa rose from 34.2% to 73.7%. The size of that shift makes prompt wording an important measurement choice in this zero-shot comparison. [BART label counts](outputs/sensitivity/expanded/bart_label_counts.csv) · [BART agreement](outputs/sensitivity/expanded/bart_agreement.csv)

## 7. Limitations and future work

- **Domain and labelling.** The four sentiment methods encode different definitions and training contexts. The comparisons measure agreement and sensitivity on the manifesto corpus. A future study could evaluate classification accuracy using independent annotations from these same Indian manifestos.
- **Document coverage.** Incomplete English-edition coverage and unequal manifesto lengths affect the available comparisons. Each party–year is represented by a single document, and topic weights can be small.
- **Extraction and automatic topic coding.** OCR or segmentation errors affect which words and statements reach the models. Topic probabilities are summarized through hard statement labels. The project uses the automatic assignments as a shared basis for the sentiment comparisons.
- **Inference.** Topic and party comparisons reuse passages and documents. The page tests depend on exchangeability and independence assumptions. The 540 settings measure sensitivity across choices on the same corpus, and the bootstrap intervals describe changes under resampling of the included documents.
- **Fine sentiment categories.** ParlaSent uses a regression score trained on short parliamentary text. Mean pooling and the boundaries between bins can change the resulting labels. The categories provide descriptive predictions for inspection with their source passages.

## 8. Conclusion

Expanding the dictionary changes the amount of text that receives a sentiment match and alters how much language is counted as positive or negative. The two transformers rank passages similarly on continuous scores and produce the lowest reversal rate in the primary comparison. Requiring a five-point gap under both leaves only four transformer reversals among 176 eligible comparisons. The pooled page tests give no adjusted evidence at the 0.05 level.

The main finding is that reported political sentiment depends on both the instrument and the analysis choices. Report the topic and election, the eligible comparison count, the magnitude of the gaps and the corresponding uncertainty together. This makes clear which claims describe the included manifestos and which would require independent Indian labels or additional documents.

[Theoretical references, model documentation and evaluation details](REFERENCES.md)
