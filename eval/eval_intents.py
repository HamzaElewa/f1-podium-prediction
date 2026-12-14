"""Intent classification evaluation: rule-based vs embedding similarity vs the deployed hybrid.

  python -m eval.eval_intents            # accuracy + confusion matrices on eval/intent_testset.csv
  python -m eval.eval_intents --tune     # choose MIN_SCORE / MARGIN by leave-one-out on the classifier's own examples

Each test question is classified on its own (no conversation context). A classifier that returns no intent (None) would
ask the user to rephrase; it is counted as wrong in accuracy and reported separately as "no decision".
Outputs: eval/results/intent_summary.json, intent_predictions.csv, intent_confusion_<method>.csv/.png
"""
import argparse
import json
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

from f1rag.entities import EntityExtractor           # noqa: E402
from f1rag.intents import EXAMPLES, INTENTS, EmbeddingClassifier, rule_classify   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
NONE = "(no decision)"


def tune(emb, E):
    """Leave-one-out over the example phrasings: each example is classified with itself removed.
    Utility = correct - wrong (a 'no decision' costs nothing but a clarification question)."""
    rows = []
    items = [(i, intent, t) for i, (intent, t) in enumerate((k, t) for k, v in EXAMPLES.items() for t in v)]
    cache = {}
    for i, intent, t in items:
        ex = E.extract(t)
        cache[i] = (emb.scores(t, ex, exclude_index=i), intent)
    for ms in np.arange(0.70, 0.881, 0.01):
        for mg in [0.0, 0.004, 0.008, 0.012, 0.016, 0.02, 0.03, 0.04]:
            c = w = n = 0
            for i, (sc, gold) in cache.items():
                (b, s1), (_, s2) = list(sc.items())[:2]
                if s1 < ms or s1 - s2 < mg:
                    n += 1
                elif b == gold:
                    c += 1
                else:
                    w += 1
            rows.append({"min_score": round(ms, 2), "margin": mg, "correct": c, "wrong": w, "no_decision": n, "utility": c - w})
    df = pd.DataFrame(rows).sort_values(["utility", "correct", "min_score"], ascending=[False, False, True])
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "intent_tuning_loo.csv"), index=False)
    print("Leave-one-out tuning on the", len(cache), "example phrasings (top 10):")
    print(df.head(10).to_string(index=False))
    return df.iloc[0]


def confusion(df, col, path_base, title):
    labels = INTENTS + [NONE]
    cm = pd.crosstab(pd.Categorical(df["intent"], categories=INTENTS), pd.Categorical(df[col], categories=labels),
                     rownames=["true"], colnames=["predicted"], dropna=False)
    cm.to_csv(path_base + ".csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(INTENTS)), INTENTS, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > 3 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path_base + ".png", dpi=120)
    plt.close(fig)
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    E = EntityExtractor()
    emb = EmbeddingClassifier(E)
    if args.tune:
        best = tune(emb, E)
        print(f"\nChosen: MIN_SCORE={best['min_score']}, MARGIN={best['margin']} "
              f"(current values in f1rag/intents.py: {emb.MIN_SCORE}, {emb.MARGIN})")
        return

    test = pd.read_csv(os.path.join(HERE, "intent_testset.csv"))
    overlap = set(test.question.str.lower()) & {t.lower() for v in EXAMPLES.values() for t in v}
    assert not overlap, f"test questions copied from the classifier examples: {overlap}"
    preds = {"rules": [], "embedding": [], "hybrid": []}
    details = []
    for q in test.question:
        ex = E.extract(q)
        r = rule_classify(q, ex)
        e, info = emb.classify(q, ex)
        h = r if r is not None else e
        preds["rules"].append(r or NONE)
        preds["embedding"].append(e or NONE)
        preds["hybrid"].append(h or NONE)
        details.append({"emb_best": info.get("best"), "emb_score": info.get("best_score"), "emb_margin": info.get("margin"),
                        "emb_decision": info.get("decision")})
    for k, v in preds.items():
        test[k] = v
    test = pd.concat([test, pd.DataFrame(details)], axis=1)
    os.makedirs(OUT, exist_ok=True)
    test.to_csv(os.path.join(OUT, "intent_predictions.csv"), index=False)

    summary = {"n_questions": len(test), "per_intent": test.intent.value_counts().to_dict(),
               "embedding_thresholds": {"min_score": emb.MIN_SCORE, "margin": emb.MARGIN}, "methods": {}}
    for m in preds:
        correct = (test[m] == test.intent)
        decided = test[m] != NONE
        oos = test.intent == "out_of_scope"
        per_intent = test.assign(c=correct).groupby("intent")["c"].mean().round(3).to_dict()
        # macro F1 over the 13 intents (no decision counts as a miss)
        f1s = []
        for lab in INTENTS:
            tp = ((test[m] == lab) & (test.intent == lab)).sum()
            fp = ((test[m] == lab) & (test.intent != lab)).sum()
            fn = ((test[m] != lab) & (test.intent == lab)).sum()
            f1s.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        summary["methods"][m] = {
            "accuracy": round(correct.mean(), 3), "macro_f1": round(float(np.mean(f1s)), 3),
            "no_decision": int((~decided).sum()), "accuracy_when_decided": round(correct[decided].mean(), 3),
            "oos_recall": round(correct[oos].mean(), 3),
            "false_refusals": int(((test[m] == "out_of_scope") & ~oos).sum()),
            "per_intent_accuracy": per_intent}
        confusion(test, m, os.path.join(OUT, f"intent_confusion_{m}"), f"Intent confusion matrix - {m} ({len(test)} questions)")
    with open(os.path.join(OUT, "intent_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{len(test)} test questions, {test.intent.nunique()} intents, min {test.intent.value_counts().min()} per intent\n")
    print(pd.DataFrame({m: {k: v for k, v in s.items() if k != "per_intent_accuracy"} for m, s in summary["methods"].items()}).T.to_string())
    print("\nPer-intent accuracy:")
    print(pd.DataFrame({m: s["per_intent_accuracy"] for m, s in summary["methods"].items()}).to_string())
    print("\nErrors of the deployed hybrid:")
    err = test[test.hybrid != test.intent][["id", "question", "intent", "rules", "embedding", "hybrid"]]
    print(err.to_string(index=False))


if __name__ == "__main__":
    main()
