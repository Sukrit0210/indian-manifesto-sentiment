"""Compare four fixed methods on controlled edits to the manifesto corpus."""

import pandas as pd

from common import DATA, OUTPUTS
from four_methods import METHODS, save, score_texts


def behavior_cases():
    base = OUTPUTS / "sensitivity"
    source = pd.read_csv(DATA / "master_passages.csv").set_index("passage_id")
    if not source.index.is_unique:
        raise ValueError("Expected unique manifesto passage IDs.")
    cases = []
    for path, test_column, allowed in [
        (base / "perturbation_cases.csv", "test", {"party_name_swap", "simulated_ocr"}),
        (base / "expanded/negation_cases.csv", "case_type", {"direct_source_edit"}),
    ]:
        frame = pd.read_csv(path)
        frame = frame[(frame.method == "lexicon") & frame[test_column].isin(allowed)]
        for row in frame.to_dict("records"):
            passage_id = row["passage_id"]
            if passage_id not in source.index or row["original"] != source.at[passage_id, "text"]:
                raise ValueError(f"Source text does not match the manifesto corpus for {passage_id}")
            cases.append(dict(test=row[test_column], passage_id=passage_id,
                              original=row["original"], altered=row["altered"],
                              expectation=row.get("expected_direction", "same_label"),
                              rate=row.get("rate_per_eligible_character", 0)))
    return cases


def behavior(cases, scores):
    results = []
    for r in cases:
        first, last = scores[r["original"]], scores[r["altered"]]
        for method in METHODS:
            before, after = first[method + "_label"], last[method + "_label"]
            delta = last[method + "_score"] - first[method + "_score"]
            checks = {"same_label": before == after, "less_positive": delta < -1e-8,
                      "more_positive": delta > 1e-8}
            results.append(dict(r, method=method, original_label=before, altered_label=after,
                                score_change=delta, flipped=before != after,
                                text_changed=r["original"] != r["altered"], passed=checks[r["expectation"]]))
    data = pd.DataFrame(results)
    save(data, "behavior_cases.csv")
    summary = data.groupby(["test", "rate", "method"]).agg(
        cases=("passed", "size"), passed=("passed", "sum"), pass_share=("passed", "mean"),
        texts_changed=("text_changed", "sum"), flips=("flipped", "sum"), flip_share=("flipped", "mean"))
    save(summary.reset_index(), "behavior_summary.csv")


def main():
    cases = behavior_cases()
    texts = list(dict.fromkeys(text for row in cases for text in (row["original"], row["altered"])))
    scores = score_texts(texts)
    behavior(cases, dict(zip(texts, scores.to_dict("records"), strict=True)))
    print(f"Evaluated {len(cases):,} controlled edits to manifesto passages.")


if __name__ == "__main__":
    main()
