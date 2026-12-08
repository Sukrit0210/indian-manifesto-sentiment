"""Describe coverage, agreement, topic shares and the six ParlaSent categories."""

import numpy as np
import pandas as pd

from common import DATA, OUTPUTS
from four_methods import LABELS, METHODS, OUT, PAIRS, SIX, rank_correlation, save

KEYS = ["year", "party", "topic_label"]


def agreement(frame, unit):
    results, cells = [], []
    for a, b in PAIRS:
        x, y = frame[a + "_label"], frame[b + "_label"]
        observed = (x == y).mean()
        expected = (x.value_counts(normalize=True) * y.value_counts(normalize=True)).sum()
        kappa = (observed - expected) / (1 - expected) if expected < 1 else np.nan
        results.append(dict(unit=unit, method_a=a, method_b=b, n=len(frame),
                            agreed=(x == y).sum(), agreement=observed, kappa=kappa,
                            spearman=rank_correlation(frame[a + "_score"], frame[b + "_score"])))
        counts = pd.crosstab(x, y).reindex(index=LABELS, columns=LABELS, fill_value=0)
        for first in LABELS:
            for second in LABELS:
                cells.append(dict(unit=unit, method_a=a, method_b=b, label_a=first,
                                  label_b=second, count=counts.loc[first, second]))
    return results, cells


def source_examples(passages, statements, source):
    """Select up to three examples per relationship, from different manifestos."""
    passage_text = source[["passage_id", "text"]]
    passages = passages.merge(passage_text, on="passage_id", validate="one_to_one")
    fields = ["passage_id", "segment_id", "document_id", "party", "year", "page",
              "source_url", "topic_label", "text", "lexicon_positive", "lexicon_negative",
              "lsd_positive", "lsd_negative", "parlasent_six"]
    for method in METHODS:
        fields.extend([method + "_label", method + "_score"])
    examples = []
    for unit, frame in [("passage", passages), ("statement", statements)]:
        frame = frame.reindex(columns=fields).sample(frac=1, random_state=42)
        for first, second in PAIRS:
            left, right = frame[first + "_label"], frame[second + "_label"]
            opposite = ((left == "positive") & (right == "negative")) | (
                (left == "negative") & (right == "positive")
            )
            for relation, mask in [
                ("same label", left == right),
                ("neutral and polar", (left != right) & ~opposite),
                ("opposite polarity", opposite),
            ]:
                group = frame.loc[mask].drop_duplicates("document_id").head(3)
                examples.append(group.assign(unit=unit, method_a=first, method_b=second,
                                             relationship=relation, eligible=int(mask.sum())))
    return pd.concat(examples, ignore_index=True)


def dictionary_checks(frame, unit):
    rows = []
    for method in ["lexicon", "lsd"]:
        covered = frame[method + "_positive"] + frame[method + "_negative"] > 0
        for name, part in [("all", frame), ("matched", frame[covered]), ("unmatched", frame[~covered])]:
            rows.append(dict(unit=unit, method=method, subset=name, n=len(part),
                             share=len(part) / len(frame),
                             disagree_roberta=(part[method + "_label"] != part.roberta_label).sum(),
                             disagree_parlasent=(part[method + "_label"] != part.parlasent_label).sum()))
    return rows


def summarize(frame, keys):
    """All method shares in a row use exactly the same denominator."""
    weighted = frame[keys + ["weight"]].copy()
    for method in METHODS:
        weighted[method + "_mean"] = frame[method + "_score"] * frame.weight
        for label in LABELS:
            weighted[method + "_" + label] = frame.weight * (frame[method + "_label"] == label)
    sums = weighted.groupby(keys).sum()
    result = sums.drop(columns="weight").div(sums.weight, axis=0)
    result["weight"] = sums.weight
    result["passages"] = frame.groupby(keys).passage_id.nunique()
    return result.reset_index()


def party_ranks(frame, unit):
    table = summarize(frame.assign(weight=1.0), ["year", "party"])
    table["unit"] = unit
    correlations = []
    for m in METHODS:
        table[m + "_rank"] = table.groupby("year")[m + "_mean"].rank(ascending=False)
    for year, group in table.groupby("year"):
        for a, b in PAIRS:
            correlations.append(dict(unit=unit, year=year, parties=len(group), method_a=a, method_b=b,
                                     spearman=rank_correlation(group[a + "_mean"], group[b + "_mean"])))
    return table, correlations


def main():
    passages = pd.read_csv(OUT / "passages.csv")
    statements = pd.read_csv(OUT / "statements.csv")
    source = pd.read_csv(DATA / "master_passages.csv")
    save(source_examples(passages, statements, source), "source_examples.csv")
    results, cells, coverage, ranks, correlations, issues, distribution = [], [], [], [], [], [], []
    for unit, frame in [("passage", passages), ("statement", statements)]:
        metrics, counts = agreement(frame, unit)
        results.extend(metrics)
        cells.extend(counts)
        coverage.extend(dictionary_checks(frame, unit))
        table, rho = party_ranks(frame, unit)
        ranks.append(table)
        correlations.extend(rho)
        for method in METHODS:
            for label in LABELS:
                mask = frame[method + "_label"] == label
                distribution.append(dict(unit=unit, method=method, label=label, count=mask.sum(), share=mask.mean()))
        for doc, group in frame.groupby("document_id"):
            issues.append(dict(unit=unit, document_id=doc, n=len(group), hits=group.issue_hits.sum(),
                               changed=(group.lexicon_label != group.without_issues_label).sum(),
                               negative_before=(group.lexicon_label == "negative").sum(),
                               negative_after=(group.without_issues_label == "negative").sum()))
    save(pd.DataFrame(results), "agreement.csv")
    save(pd.DataFrame(cells), "confusion.csv")
    save(pd.DataFrame(coverage), "coverage.csv")
    save(pd.DataFrame(issues), "issue_words.csv")
    save(pd.DataFrame(distribution), "label_distribution.csv")
    save(pd.concat(ranks), "party_year.csv")
    save(pd.DataFrame(correlations), "rank_correlations.csv")

    # Each passage has one total unit of weight across its assigned topics.
    topics = pd.read_csv(OUTPUTS / "passage_topics.csv")
    linked = topics.merge(passages, on="passage_id", validate="many_to_one")
    save(summarize(linked, KEYS), "party_year_topic.csv")
    six = []
    for keys in [["year", "party"], KEYS]:
        counts = statements.groupby(keys + ["parlasent_six"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=SIX, fill_value=0)
        counts["statements"] = counts.sum(axis=1)
        counts["mixed_share"] = (counts["mixed negative"] + counts["mixed positive"]) / counts.statements
        for label in SIX:
            counts[label + "_share"] = counts[label] / counts.statements
        six.append(counts.reset_index().assign(scope="topic" if len(keys) == 3 else "manifesto"))
    save(pd.concat(six), "parlasent_six.csv")
    valid = passages[passages.segment_count > 0]
    pooling = []
    for label in ["equal_parlasent_label", "length_parlasent_label"]:
        for doc, group in valid.groupby("document_id"):
            pooling.append(dict(document_id=doc, aggregation=label, n=len(group),
                                changed_from_direct=(group[label] != group.parlasent_label).sum(),
                                negative_share=(group[label] == "negative").mean()))
    save(pd.DataFrame(pooling), "parlasent_pooling.csv")
    print("Saved four-method agreement, coverage, rankings and topic summaries.")


if __name__ == "__main__":
    main()
