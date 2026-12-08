"""Common sentiment scores and labels for passages, statements and checks."""

from itertools import combinations

import numpy as np
import pandas as pd

from common import OUTPUTS
from lexicoder import count_matches, load_dictionary
from lexicon import sentiment_score, tokenize

OUT = OUTPUTS / "comparison"
METHODS = ["lexicon", "lsd", "roberta", "parlasent"]
PAIRS = list(combinations(METHODS, 2))
LABELS = np.array(["negative", "neutral", "positive"])
SIX = np.array(["negative", "mixed negative", "neutral negative",
                "neutral positive", "mixed positive", "positive"])
META = ["passage_id", "document_id", "party", "year", "page", "source_url"]


def polarity(scores):
    return np.select([scores < -0.05, scores > 0.05], ["negative", "positive"], default="neutral")


def add_parlasent(frame, raw):
    frame["parlasent_score"] = raw
    bins = np.clip(np.rint(np.asarray(raw)), 0, 5).astype(int)
    frame["parlasent_six"] = SIX[bins]
    frame["parlasent_label"] = LABELS[bins // 2]


def score_texts(texts, saved=None):
    from torch_inference import infer_sentiment
    from topic_model import predict_windows

    dictionary = load_dictionary()
    rows = []
    for text in texts:
        positive, negative, score, label = sentiment_score(text)
        hits, _ = count_matches(text, dictionary)
        pos = hits["positive"] + hits["neg_negative"]
        neg = hits["negative"] + hits["neg_positive"]
        issues = sum(w in {"poverty", "unemployment"} for w in tokenize(text))
        rows.append(dict(lexicon_positive=positive, lexicon_negative=negative,
                         lexicon_score=score, lexicon_label=label, issue_hits=issues,
                         without_issues_score=(positive - negative + issues) / (positive + negative - issues + 1),
                         lsd_positive=pos, lsd_negative=neg,
                         lsd_negated_positive=hits["neg_positive"], lsd_negated_negative=hits["neg_negative"],
                         lsd_score=(pos - neg) / (pos + neg + 1)))
    frame = pd.DataFrame(rows)
    frame["lsd_label"] = polarity(frame.lsd_score)
    frame["without_issues_label"] = polarity(frame.without_issues_score)
    columns = ["p_negative", "p_neutral", "p_positive"]
    if saved is None:
        probs = infer_sentiment(texts)
    else:
        probs = saved[columns].to_numpy()
    frame[columns] = probs
    frame["roberta_label"] = LABELS[probs.argmax(axis=1)]
    frame["roberta_score"] = probs[:, 2] - probs[:, 0]
    print(f"Scoring {len(texts):,} inputs with ParlaSent", flush=True)
    raw = predict_windows([{"text": text} for text in texts], "parlasent")
    add_parlasent(frame, raw)
    return frame


def rank_correlation(x, y):
    # Pearson correlation of average ranks handles ties without extra packages.
    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    return x.rank().corr(y.rank())


def save(frame, filename):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / filename
    temp = target.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(target)
