"""Create figures for the four-method comparison using the saved CSVs."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from four_methods import METHODS, OUT, SIX

FIG = OUT / "figures"
NAMES = dict(lexicon="Pilot", lsd="Lexicoder", roberta="RoBERTa", parlasent="ParlaSent")
COLORS = ["#ae482d", "#899aa6", "#187663"]


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def finish(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "svg"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def comparison():
    distribution = read("label_distribution")
    pairs = read("agreement")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, unit in zip(axes, ["passage", "statement"]):
        part = distribution[distribution.unit == unit]
        shares = part.pivot(index="method", columns="label", values="share")
        shares = shares.loc[METHODS, ["negative", "neutral", "positive"]].rename(index=NAMES)
        (100 * shares).plot.barh(stacked=True, color=COLORS, ax=ax, legend=False)
        ax.set(title=unit.capitalize() + " labels", xlabel="Share (%)", ylabel="", xlim=(0, 100))
        ax.invert_yaxis()
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=3, frameon=False)
    finish(fig, "sentiment_shares")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, unit in zip(axes, ["passage", "statement"]):
        matrix = pd.DataFrame(np.eye(4), index=METHODS, columns=METHODS)
        for row in pairs[pairs.unit == unit].itertuples():
            matrix.loc[row.method_a, row.method_b] = row.agreement
            matrix.loc[row.method_b, row.method_a] = row.agreement
        ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        for i, j in np.ndindex(matrix.shape):
            value = matrix.iloc[i, j]
            ax.text(j, i, f"{value:.1%}", ha="center", va="center",
                    color="white" if value > 0.65 else "#162230")
        ax.set_xticks(range(4), labels=NAMES.values(), rotation=25)
        ax.set_yticks(range(4), labels=NAMES.values())
        ax.set_title(unit.capitalize() + " agreement")
    finish(fig, "agreement")

    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    covered = read("coverage").query("subset == 'matched'")
    table = covered.pivot(index="unit", columns="method", values="share").rename(columns=NAMES)
    (100 * table).plot.barh(ax=ax, color=["#245476", "#c06433"])
    ax.set(xlabel="Units with at least one match (%)", xlim=(0, 100), ylabel="",
           title="Dictionary coverage")
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    finish(fig, "dictionary_coverage")


def six_categories():
    data = read("parlasent_six").query("scope == 'manifesto'").sort_values(["party", "year"])
    data.index = data.party + " " + data.year.astype(str)
    shares = data[list(SIX)].div(data.statements, axis=0) * 100
    fig, ax = plt.subplots(figsize=(11, 8), layout="constrained")
    shares.plot.barh(ax=ax, stacked=True, width=0.82,
                     color=["#983620", "#d88155", "#cbc2b1", "#afcbd2", "#459a99", "#115c56"])
    ax.invert_yaxis()
    ax.set(title="ParlaSent predictions by manifesto", xlabel="Share of short statements (%)", xlim=(0, 100))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False)
    finish(fig, "six_categories")


def reversals():
    specs = read("specifications")
    specs["pair"] = specs.method_a.map(NAMES) + " / " + specs.method_b.map(NAMES)
    default = specs[(specs.lower.isna() | specs.lower.eq(1.5)) & specs.minimum_weight.eq(10)]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    direct = default[default.view == "passage"]
    matrix = np.full((len(METHODS), len(METHODS)), np.nan)
    for row in direct[direct.gap_points == 0].itertuples():
        i, j = METHODS.index(row.method_a), METHODS.index(row.method_b)
        matrix[i, j] = matrix[j, i] = row.reversal_share
    heat, panel = plt.subplots(figsize=(6, 5), layout="constrained")
    panel.imshow(matrix, vmin=0, vmax=1, cmap="Oranges")
    for i, j in np.ndindex(matrix.shape):
        value = matrix[i, j]
        if np.isfinite(value):
            panel.text(j, i, f"{value:.1%}", ha="center", va="center",
                       color="white" if value > 0.6 else "#32271f")
    panel.set_xticks(range(4), labels=NAMES.values(), rotation=20)
    panel.set_yticks(range(4), labels=NAMES.values())
    panel.set_title("Reversals in negative sentiment ordering\nAt least 10 weighted passages per party")
    finish(heat, "reversal_matrix")
    for pair, rows in direct.groupby("pair"):
        ax.plot(rows.gap_points, 100 * rows.reversal_share, "o-", label=pair)
    ax.set(xticks=[0, 2, 5], xlabel="Minimum absolute gap under both methods (percentage points)",
           ylabel="Reversals among eligible comparisons (%)", title="Party orderings within an election and topic")
    ax.legend(bbox_to_anchor=(1, 1), frameon=False)
    finish(fig, "gap_sensitivity")

    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharey=True, layout="constrained")
    colors = ["#254864", "#b64823", "#14816c", "#835696", "#bd831c"]
    views = list(specs.view.unique())
    for ax, (pair, rows) in zip(axes.flat, specs.groupby("pair")):
        ranked = rows.dropna(subset=["reversal_share"]).sort_values("reversal_share").reset_index(drop=True)
        for view, color in zip(views, colors):
            part = ranked[ranked.view == view]
            ax.scatter(part.index + 1, 100 * part.reversal_share, color=color, s=14, label=view.replace("_", " "))
        ax.set_title(pair, fontsize=11)
        ax.grid(axis="y", alpha=0.2)
    fig.supylabel("Party comparisons reversed (%)")
    fig.supxlabel("Specifications ordered by reversal share within each method pair")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 0), frameon=False)
    finish(fig, "specification_curve")


def diagnostics():
    ci = read("manifesto_bootstrap").query("metric == 'agreement'")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    labels = ci.method_a.map(NAMES) + " / " + ci.method_b.map(NAMES)
    ax.hlines(labels, ci.lower * 100, ci.upper * 100, color="#326481", linewidth=3)
    ax.scatter(ci.estimate * 100, labels, color="#132e40", zorder=3)
    ax.set(title="Passage agreement with 95% manifesto bootstrap intervals", xlabel="Agreement (%)")
    finish(fig, "agreement_intervals")

    corpus_behavior()


def corpus_behavior():
    checks = read("behavior_summary")
    checks["test"] = checks.test.replace({"direct_source_edit": "Negation edit",
                                         "party_name_swap": "Party name swap"})
    ocr = checks.test == "simulated_ocr"
    checks.loc[ocr, "test"] = checks.loc[ocr, "rate"].map(lambda x: f"OCR {x:.0%}")
    table = checks.pivot(index="test", columns="method", values="pass_share")[METHODS]
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    (table.rename(columns=NAMES) * 100).plot.barh(ax=ax, width=0.83, color=["#254864","#b64823","#14816c","#835696"])
    ax.set(title="Controlled edits to manifesto passages", xlabel="Cases meeting each test's expectation (%)", ylabel="")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=False)
    finish(fig, "behavior")

if __name__ == "__main__":
    comparison()
    six_categories()
    reversals()
    diagnostics()
    print("Saved comparison figures to", FIG)
