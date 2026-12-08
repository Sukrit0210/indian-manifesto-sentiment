"""Score identical passages and policy statements with four methods."""

import numpy as np
import pandas as pd

from common import DATA, OUTPUTS
from four_methods import META, add_parlasent, save, score_texts


def main():
    passages = pd.read_csv(DATA / "master_passages.csv")
    saved = pd.read_csv(OUTPUTS / "scores.csv").set_index("passage_id", verify_integrity=True)
    segments = pd.read_csv(OUTPUTS / "topic_segments.csv")
    if segments.segment_id.duplicated().any() or not passages.passage_id.is_unique:
        raise ValueError("Passage and segment IDs must be unique at their respective levels.")
    if set(saved.index) != set(passages.passage_id) or not segments.passage_id.isin(saved.index).all():
        raise ValueError("Mismatched passage IDs. Rerun stages 1 to 3.")
    saved = saved.loc[passages.passage_id]
    segments = segments.merge(passages[META], on="passage_id", validate="many_to_one")
    passage_scores = score_texts(passages.text.tolist(), saved)
    if not np.array_equal(passage_scores.roberta_label, saved.contextual_label):
        raise ValueError("Check RoBERTa label order against stage 2.")
    passage_scores = pd.concat([passages[META + ["word_count", "extraction"]], passage_scores], axis=1)
    statements = score_texts(segments.text.tolist())
    statements = pd.concat([segments, statements], axis=1)
    # Keep raw predictions for standalone passages and the two pooling alternatives.
    grouped = statements.groupby("passage_id")
    pooled = grouped.size().rename("segment_count").to_frame()
    weighted = statements.parlasent_score * statements.words
    for name, score in [
        ("equal", grouped.parlasent_score.mean()),
        ("length", weighted.groupby(statements.passage_id).sum() / grouped.words.sum()),
    ]:
        extra = pd.DataFrame(index=pooled.index)
        add_parlasent(extra, score)
        pooled = pooled.join(extra.add_prefix(name + "_"))
    passage_scores = passage_scores.join(pooled, on="passage_id")
    passage_scores["segment_count"] = passage_scores.segment_count.fillna(0).astype(int)
    save(passage_scores, "passages.csv")
    save(statements, "statements.csv")
    print(f"Scored {len(passages):,} passages and {len(segments):,} statements.")


if __name__ == "__main__":
    main()
