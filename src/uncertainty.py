"""Document-level resampling and conditional, paired page randomization checks."""

import numpy as np
import pandas as pd

from four_methods import METHODS, PAIRS, save


def document_checks(passages, gaps, rng):
    docs = passages[["document_id", "party", "year"]].drop_duplicates()
    if not docs.document_id.is_unique or docs.duplicated(["party", "year"]).any():
        raise ValueError("Expected one document per party and election.")
    # One draw resamples the same entire manifestos for every method.
    weights = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=5000)
    summary, omitted = [], []
    for a, b in PAIRS:
        x, y = passages[a + "_label"], passages[b + "_label"]
        values = pd.DataFrame({"agreement": (x == y).astype(float),
                               "negative_share_difference": (x == "negative").astype(float)
                               - (y == "negative").astype(float)})
        totals = values.groupby(passages.document_id).sum().reindex(docs.document_id)
        sizes = passages.document_id.value_counts().reindex(docs.document_id).to_numpy()
        for metric in totals:
            sample = (weights @ totals[metric].to_numpy()) / (weights @ sizes)
            lo, hi = np.quantile(sample, [0.025, 0.975])
            summary.append(dict(method_a=a, method_b=b, metric=metric, estimate=values[metric].mean(),
                                lower=lo, upper=hi, documents=len(docs), draws=len(sample)))
        for doc in docs.itertuples():
            involved = (gaps.year == doc.year) & ((gaps.party_a == doc.party) | (gaps.party_b == doc.party))
            other = gaps.loc[~involved, a + "_vs_" + b]
            omitted.append(dict(document_id=doc.document_id, method_a=a, method_b=b,
                                comparisons=len(other), reversed=(other == "reversed").sum(),
                                reversal_share=(other == "reversed").mean()))
    save(pd.DataFrame(summary), "manifesto_bootstrap.csv")
    return pd.DataFrame(omitted)


def benjamini_hochberg(p):
    order = np.argsort(p)
    ranked = np.asarray(p)[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    return adjusted[np.argsort(order)]


def page_checks(frame, gaps, rng):
    # Swap method labels for entire pages, keeping each party and topic fixed.
    # This tests a difference between two methods' party gaps within these PDFs.
    keys = ["year", "topic_label", "party"]
    table = frame[keys + ["page", "weight"]].copy()
    for method in METHODS:
        table[method] = (frame[method + "_label"] == "negative") * table.weight
    pages = table.groupby(keys + ["page"]).sum().reset_index()
    pages[METHODS] = pages[METHODS].div(pages.groupby(keys).weight.transform("sum"), axis=0)
    blocks = {key: group[METHODS].to_numpy() for key, group in pages.groupby(keys)}
    tests = []
    for row in gaps.itertuples(index=False):
        left = blocks[row.year, row.topic_label, row.party_a]
        right = blocks[row.year, row.topic_label, row.party_b]
        contributions = np.vstack([left, -right])
        for a, b in PAIRS:
            diff = contributions[:, METHODS.index(a)] - contributions[:, METHODS.index(b)]
            active = diff[abs(diff) > 1e-12]
            observed = diff.sum()
            p = 1.0
            if abs(observed) > 1e-10:
                signs = rng.integers(0, 2, size=(9999, len(active)), dtype=np.int8) * 2 - 1
                simulated = np.sum(signs * active, axis=1)
                p = (1 + np.count_nonzero(abs(simulated) >= abs(observed) - 1e-10)) / 10000
            tests.append(dict(year=row.year, topic_label=row.topic_label, party_a=row.party_a,
                              party_b=row.party_b, method_a=a, method_b=b, pages_a=len(left),
                              pages_b=len(right), informative_pages=len(active),
                              ordering=getattr(row, a + "_vs_" + b),
                              gap_difference_points=observed * 100, p_value=p))
    result = pd.DataFrame(tests)
    if len(result):
        result["q_pair"] = result.groupby(["method_a", "method_b"]).p_value.transform(benjamini_hochberg)
        result["q_all"] = benjamini_hochberg(result.p_value)
    return result
