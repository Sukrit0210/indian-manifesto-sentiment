"""Vary the text unit, weighting, coverage, cutoffs and required party gaps."""

from itertools import product

import numpy as np
import pandas as pd

from common import OUTPUTS
from four_methods import METHODS, OUT, PAIRS, polarity, rank_correlation, save
from uncertainty import document_checks, page_checks

KEYS = ["year", "topic_label", "party"]
CUTOFFS = [(1.5, 3.5), (1.25, 3.75), (1.75, 3.25)]


def pooled(statements, weight):
    # Combine probabilities before argmax and scalar scores before thresholding.
    columns = ["p_negative", "p_neutral", "p_positive", "lexicon_score", "lsd_score", "parlasent_score"]
    scores = statements[columns].mul(weight, axis=0).groupby(statements.passage_id).sum()
    for m in ["lexicon", "lsd"]:
        scores[m + "_label"] = polarity(scores[m + "_score"])
    scores["roberta_score"] = scores.p_positive - scores.p_negative
    scores["roberta_label"] = scores[columns[:3]].idxmax(axis=1).str.removeprefix("p_")
    return scores


def representations(passages, statements, topics):
    linked = topics.merge(passages, on="passage_id", validate="many_to_one")
    yield "passage", linked
    group = statements.groupby("passage_id")
    for name, weight in [("equal", 1 / group.words.transform("size")),
                         ("length", statements.words / group.words.transform("sum"))]:
        yield "statement_" + name, statements.assign(weight=weight)
        averages = pooled(statements, weight)
        table = linked[KEYS + ["passage_id", "weight"]].join(averages, on="passage_id")
        if table.parlasent_score.isna().any():
            raise ValueError("Missing statement scores. Rebuild stage 3 and stages 8 onward.")
        yield "pooled_" + name, table


def topic_gaps(frame, cutoff):
    # Topic weights remain fractions of passages in every specification.
    table = frame[KEYS + ["weight"]].copy()
    for method in METHODS:
        if method == "parlasent":
            negative = frame.parlasent_score < cutoff
        else:
            negative = frame[method + "_label"] == "negative"
        table[method] = frame.weight * negative
    sums = table.groupby(KEYS).sum()
    shares = sums[METHODS].div(sums.weight, axis=0)
    shares["weight"] = sums.weight
    shares = shares.reset_index()
    both = shares.merge(shares, on=["year", "topic_label"], suffixes=("_a", "_b"))
    both = both[both.party_a < both.party_b].copy()
    for m in METHODS:
        both[m + "_gap"] = both[m + "_a"] - both[m + "_b"]
    both["min_weight"] = both[["weight_a", "weight_b"]].min(axis=1)
    return both.reset_index(drop=True)


def order(gap_a, gap_b):
    ties = np.minimum(abs(gap_a), abs(gap_b)) < 1e-10
    return np.where(ties, "tie", np.where(gap_a * gap_b < 0, "reversed", "same"))


def specifications(view, frame, low, high):
    gaps = topic_gaps(frame, low)
    for a, b in PAIRS:
        if low != 1.5 and b != "parlasent":
            continue
        x, y = gaps[a + "_gap"], gaps[b + "_gap"]
        labels = order(x, y)
        for minimum, points in product([5, 10, 20], [0, 2, 5]):
            covered = gaps.min_weight >= minimum
            keep = covered & (np.minimum(abs(x), abs(y)) >= points / 100 - 1e-10)
            n = keep.sum()
            reversals = (labels[keep] == "reversed").sum()
            yield dict(view=view, method_a=a, method_b=b, minimum_weight=minimum,
                       gap_points=points, lower=low if b == "parlasent" else None,
                       upper=high if b == "parlasent" else None, covered=covered.sum(),
                       eligible=n, ties=(labels[keep] == "tie").sum(), reversed=reversals,
                       same=(labels[keep] == "same").sum(),
                       reversal_share=reversals / n if n else np.nan)


def continuous_ranks(frame, view):
    """Rank party means within each year and topic on each instrument's own scale."""
    columns = [method + "_score" for method in METHODS]
    weighted = frame[columns].mul(frame.weight, axis=0)
    sums = pd.concat([frame[KEYS + ["weight"]], weighted], axis=1).groupby(KEYS).sum()
    means = sums[columns].div(sums.weight, axis=0)
    means["weight"] = sums.weight
    means = means.reset_index()
    ranks = means.groupby(["year", "topic_label"])[columns].rank(ascending=False)
    for m in METHODS:
        means[m + "_rank"] = ranks[m + "_score"]
    means["view"] = view
    return means


def rank_summary(ranks):
    # Re-rank after applying coverage. Require three parties for a correlation.
    for minimum in [5, 10, 20]:
        keep = ranks[ranks.weight >= minimum]
        for (view, year, topic), group in keep.groupby(["view", "year", "topic_label"]):
            if len(group) < 3:
                continue
            for a, b in PAIRS:
                yield dict(view=view, year=year, topic_label=topic, minimum_weight=minimum,
                           method_a=a, method_b=b, parties=len(group),
                           spearman=rank_correlation(group[a + "_score"], group[b + "_score"]))


def reversal_components(frame, gaps):
    """Decompose each gap difference into signed contributions by ParlaSent bin."""
    # Each topic denominator includes all six bins, so contributions add up.
    totals = frame.groupby(KEYS).weight.transform("sum")
    shares = frame[KEYS + ["parlasent_six"]].copy()
    for method in METHODS:
        shares[method] = frame.weight * (frame[method + "_label"] == "negative") / totals
    parts = shares.groupby(KEYS + ["parlasent_six"])[METHODS].sum().unstack(fill_value=0)
    rows = []
    for pair in gaps[gaps.min_weight >= 10].itertuples(index=False):
        left = parts.loc[(pair.year, pair.topic_label, pair.party_a)]
        right = parts.loc[(pair.year, pair.topic_label, pair.party_b)]
        difference = left - right
        for a, b in PAIRS:
            x, y = getattr(pair, a + "_gap"), getattr(pair, b + "_gap")
            if min(abs(x), abs(y)) < 1e-10 or x * y >= 0:
                continue
            contributions = (difference[a] - difference[b]) * 100
            if not np.isclose(contributions.sum(), (x - y) * 100):
                raise ValueError("Reversal contributions do not sum to the observed gap difference.")
            for label, value in contributions.items():
                rows.append(dict(year=pair.year, topic_label=pair.topic_label, party_a=pair.party_a,
                                 party_b=pair.party_b, method_a=a, method_b=b, parlasent_six=label,
                                 contribution_points=value, gap_difference_points=(x - y) * 100))
    return pd.DataFrame(rows, columns=["year", "topic_label", "party_a", "party_b", "method_a",
                                       "method_b", "parlasent_six", "contribution_points", "gap_difference_points"])


def main():
    passages = pd.read_csv(OUT / "passages.csv")
    statements = pd.read_csv(OUT / "statements.csv")
    topics = pd.read_csv(OUTPUTS / "passage_topics.csv", float_precision="round_trip")
    specs, thresholds, omissions, tests = [], [], [], []
    random = np.random.default_rng(42)
    ranks = []
    for view, frame in representations(passages, statements, topics):
        print("Comparing", view, flush=True)
        ranks.append(continuous_ranks(frame, view))
        if view == "statement_equal":
            save(reversal_components(frame, topic_gaps(frame, 1.5)), "reversal_components.csv")
        for low, high in CUTOFFS:
            specs.extend(specifications(view, frame, low, high))
            x = frame.parlasent_score
            for label, mask in [("negative", x < low), ("neutral", (x >= low) & (x < high)),
                                ("positive", x >= high)]:
                thresholds.append(dict(view=view, lower=low, upper=high, label=label,
                                       share=frame.loc[mask, "weight"].sum() / frame.weight.sum()))
        if view == "passage":
            gaps = topic_gaps(frame, 1.5)
            for a, b in PAIRS:
                gaps[a + "_vs_" + b] = order(gaps[a + "_gap"], gaps[b + "_gap"])
            save(gaps, "party_gaps.csv")
            primary = gaps[gaps.min_weight >= 10].copy()
            omissions = document_checks(passages, primary, random)
            tests = page_checks(frame, primary, random)
    ranks = pd.concat(ranks, ignore_index=True)
    save(ranks, "continuous_topic_ranks.csv")
    save(pd.DataFrame(rank_summary(ranks)), "continuous_rank_correlations.csv")
    save(pd.DataFrame(specs), "specifications.csv")
    save(pd.DataFrame(thresholds), "thresholds.csv")
    save(omissions, "leave_one_manifesto_out.csv")
    save(tests, "page_tests.csv")
    print(f"Saved {len(specs)} specifications and {len(tests)} paired page tests.")


if __name__ == "__main__":
    main()
