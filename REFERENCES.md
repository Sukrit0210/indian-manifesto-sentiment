# References and method notes

The [source inventory](data/sources.csv) records the English editions, URLs and PDF checksums. The [edition notes](data/edition_notes.md) describe the coverage of the Indian corpus. The analysis uses the text of 21 manifestos from 2009–2024. Party and election coverage varies with the availability of English editions.

## Sentiment, language and policy

- **Liu, B. (2020). [Sentiment Analysis: Mining Opinions, Sentiments, and Emotions](https://doi.org/10.1017/9781108639286), 2nd ed. Cambridge University Press.** A sentence can describe a problem and support a proposed remedy at the same time. The check that removes *poverty* and *unemployment* from the pilot's negative count examines one consequence of this distinction.
- **[Original manifesto text-mining study](https://github.com/Sukrit0210/indian-manifesto-text-mining).** The project author selected 22 positive and 21 negative terms. Both dictionaries use the pilot score `(P − N) / (P + N + 1)`, with neutral scores between −0.05 and +0.05 inclusive. A passage with no matches receives zero. The coverage tables distinguish these cases from passages with matches.
- **Young, L., & Soroka, S. (2012). [Affective News: The Automated Coding of Sentiment in Political Texts](https://doi.org/10.1080/10584609.2012.671234). Political Communication, 29(2), 205–231.** The [August 2015 Lexicoder Sentiment Dictionary](https://www.snsoroka.com/data-lexicoder) supplies base and negated entries. The [reader](src/lexicoder.py) counts the longest matching span once and reverses polarity for negated entries. Punctuation, contractions and scoring use project-specific rules. Keep the original archive local under the [non-commercial academic use terms](https://quanteda.io/reference/data_dictionary_LSD2015.html).
- **Barbieri et al. (2020). [TweetEval](https://aclanthology.org/2020.findings-emnlp.148/).** [CardiffNLP Twitter-RoBERTa](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) provides three probabilities. The largest determines the label. The continuous score is P(positive) minus P(negative). Long inputs use token-weighted windows.
- **Burst et al. (2023). [ManifestoBERTa, version 56topics.sentence.2023.1.1](https://doi.org/10.25522/manifesto.manifestoberta.56topics.sentence.2023.1.1).** Each short statement receives one policy category. Polarity in a policy category name describes a policy stance. The sentiment instruments measure tone separately. The [segmentation rules](src/03_assign_topics.py) use sentence boundaries and selected clause splits. These are automatic approximations to policy statements.
- **Mochtak, M., Rupnik, P., & Ljubešić, N. (2024). [The ParlaSent Multilingual Training Dataset for Sentiment Identification in Parliamentary Proceedings](https://aclanthology.org/2024.lrec-main.1393/). LREC-COLING, 16024–16036.** The annotation scheme uses six ordered categories. The [XLM-R-ParlaSent checkpoint](https://huggingface.co/classla/xlm-r-parlasent) estimates one continuous value from a parliamentary language model. The [model registry](data/models.json) fixes the exact revision and checksums.
- **[BART large MNLI](https://huggingface.co/facebook/bart-large-mnli).** Stage 7 compares two ways of expressing the neutral hypothesis in a zero-shot entailment task. This prompt sensitivity check uses a common sample.

## ParlaSent scoring

The six categories come from rounding the raw prediction to the nearest integer with NumPy and clipping that integer to 0–5. Retain the raw score for rank analysis.

| Bin | Descriptive label | Shared label |
| ---: | --- | --- |
| 0 | Negative | Negative |
| 1 | Mixed negative | Negative |
| 2 | Neutral negative | Neutral |
| 3 | Neutral positive | Neutral |
| 4 | Mixed positive | Positive |
| 5 | Positive | Positive |

The default three-way cutoffs are 1.5 and 3.5. The negative range ends just below 1.5, and the positive range starts at 3.5. The middle categories describe factual language with a directional lean. A mixed prediction can reflect ambiguity. The six-bin analysis estimates how often the model selects each category.

All evaluation inputs come from the Indian manifesto corpus or from controlled edits to its passages. ParlaSent is used as a pretrained sentiment model. Agreement and sensitivity describe model behaviour on the corpus. Independent human labels would be needed to estimate classification accuracy.

## Agreement, sensitivity and inference

- **Cohen (1960). [A Coefficient of Agreement for Nominal Scales](https://doi.org/10.1177/001316446002000104).** Pairwise κ adjusts three-label agreement for marginal label frequencies. [Spearman (1904)](https://doi.org/10.2307/1412159) motivates the comparison of ranks across instruments with different numerical scales. Constant scores give undefined correlations.
- **Steegen et al. (2016). [Increasing Transparency Through a Multiverse Analysis](https://doi.org/10.1177/1745691616658637)** and **Simonsohn, Simmons & Nelson (2020). [Specification curve analysis](https://www.nature.com/articles/s41562-020-0912-z).** Stage 10 varies the text unit, aggregation rule, minimum weight per party (5, 10, 20), minimum gap under both methods (0, 2, 5 percentage points) and ParlaSent cutoffs (1.25/3.75, 1.5/3.5, 1.75/3.25). The settings are sensitivity analyses chosen for this study.
- **Ribeiro et al. (2020). [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/).** The behavioural checks modify manifesto passages through name swaps, simulated OCR and direct negation. Their expectations are hypotheses about model behaviour. Each case records the source passage ID and its edited text.
- **Benjamini & Hochberg (1995). [Controlling the False Discovery Rate](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).** The project reports adjusted p-values within each method pair and across all pairs. Comparisons share documents and topics. Dependence and the exchangeability assumptions limit interpretation.

### Reading the comparisons

The direct passage view assigns a passage's label to its topics in proportion to the number of statements. The two statement views use each statement's own topic and sentiment, with equal or word-count weights normalized within the parent passage. The two pooled views average statement scores or RoBERTa probabilities first, then label the parent passage and apply its original topic weights. Passages without retained statements contribute to the all-passage summaries only.

The five views give 540 rows in the specification table. Each of the three pairs involving ParlaSent has three cutoff settings and each other pair has one. Each combination uses nine coverage and gap settings. At zero minimum gap, ties remain in the denominator. Blank reversal shares indicate zero eligible comparisons. Within a given view, only the lower cutoff changes the negative share. The threshold table also tracks neutral and positive shares.

The continuous analyses compare party ranks within the same year and topic. Correlations require at least three eligible parties. The reversal decomposition uses equally weighted statements and a minimum of ten weighted passages per party. Its signed contributions across ParlaSent bins sum to the difference between the two methods' party gaps in percentage points. This is a descriptive accounting of differences.

### Scope of uncertainty estimates

The [uncertainty code](src/uncertainty.py) resamples entire manifestos in 5,000 paired draws for corpus-wide agreement and negative-share differences. The intervals describe sensitivity to document composition. A leave-one-manifesto-out calculation shows how the reversal rate depends on individual documents.

For the primary passage comparison, a conditional randomization test exchanges the two methods' negative indicators together within each source page. It uses 9,999 random sign draws, a two-sided absolute statistic and a plus-one correction. Its null assumes that the two methods are exchangeable in independent page blocks. Each test concerns the **difference between two methods' party gaps**. One manifesto represents each party-year, so these checks cannot establish a population-level difference between parties or statistical significance of both individual gaps. Use the reported page counts and adjusted values as exploratory diagnostics.
