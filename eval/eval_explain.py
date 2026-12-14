"""Prediction-explanation evaluation on driver-race cases (at least one predicted podium and one predicted non-podium).

  python -m eval.eval_explain --prompt e1     # before: the first explanation prompt
  python -m eval.eval_explain --prompt e2     # after: pre-computed totals, no self-made sums
  python -m eval.eval_explain --compare       # prints the e1 vs e2 table from the two saved summaries

Per case and model: the probability and class (Milestone 1 model, loaded from file), live SHAP, the explanation prompt
(feature values, top +/- contributions, M1 global SHAP findings, pre-race graph facts), and the LLM explanation.
Fidelity checks:
  numbers_faithful  - every number in the explanation is in the context (tolerance 0.05; a whole number within 0.5 = rounding)
  top3_coverage     - share of the 3 largest |SHAP| inputs the explanation mentions
  probability_ok    - the stated probability matches the model's (if one is stated)
  causal_flag       - causal language about the inputs (should be False)
Output: eval/results/explain_cases_<prompt>.csv, explain_summary_<prompt>.csv
"""
import argparse
import os
import re
import warnings

warnings.filterwarnings("ignore")

import pandas as pd                                         # noqa: E402

from f1rag import llm, prediction as P                      # noqa: E402
from f1rag.config import LLM_MODELS                          # noqa: E402
from eval.metrics import unsupported_numbers, numbers_in, causal_flag   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

CASES = [  # (driverId, raceId) - pre-race rows from the Milestone 1 feature table
    (830, 1110),   # Max Verstappen, 2023 Belgian GP (the Milestone 1 example)
    (846, 1126),   # Lando Norris, 2024 Miami GP
    (832, 1126),   # Carlos Sainz, 2024 Miami GP
    (847, 1132),   # George Russell, 2024 British GP
    (4, 1126),     # Fernando Alonso, 2024 Miami GP
    (807, 1110),   # Nico Hulkenberg, 2023 Belgian GP
]

KEYWORDS = {
    "grid_pos": ["grid", "start"], "grid_pct": ["grid", "start"], "quali_position": ["qualif"],
    "quali_gap_pct": ["gap", "q1", "lap time", "slower"], "grid_penalty": ["penalt", "slots lost", "lost"],
    "drv_pts_share_before": ["points", "leader"], "drv_rank_before": ["championship position", "standings", "championship"],
    "drv_win_share_before": ["win"], "con_pts_share_before": ["team", "constructor"], "con_rank_before": ["team", "constructor"],
    "con_win_share_before": ["team", "constructor"], "drv_podium_rate_last5": ["podium rate", "recent podium", "last five", "last 5", "podiums in"],
    "drv_avg_finish_last5": ["average finish", "recent finish", "finishing", "last five", "last 5"],
    "con_podium_rate_last5": ["team", "constructor"], "con_avg_finish_last5": ["team", "constructor"],
    "con_mech_rate_last10": ["mechanical", "reliab", "failure"], "driver_age": ["age", "years old"],
    "experience": ["experience", "starts", "races"],
}


def mentions(text, feature):
    t = text.lower()
    return any(k in t for k in KEYWORDS[feature])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(LLM_MODELS))
    ap.add_argument("--prompt", default="e2", choices=["e1", "e2"], help="e1 = before, e2 = after (default)")
    ap.add_argument("--compare", action="store_true", help="only print e1 vs e2 from the saved summaries")
    args = ap.parse_args()
    if args.compare:
        return compare()
    rows = []
    for d, r in CASES:
        pf = P.prefill({"driver_id": d, "race_id": r})
        rec = pf["record"]
        who = f"{rec['driver_name']} ({rec['constructor_name']}), {int(rec['year'])} {rec['race_name']}"
        row, notes = P.validate(pf["values"], pf["quali_recorded"], pf["debutant"], pf["pit_lane"])
        pred = P.predict(row)
        expl = P.explain(row, lime=False)
        facts, _ = P.pre_race_facts(d, r)
        ctx, pos, neg = P.explanation_context(who, pred, expl, facts, notes, version=args.prompt)
        top3 = expl["contributions"].reindex(expl["contributions"]["shap"].abs().sort_values(ascending=False).index).head(3)
        summary = {**pred, "top_positive": pos, "top_negative": neg}
        print(f"{who}: p={pred['probability']:.3f} -> {'PODIUM' if pred['podium'] else 'no podium'} "
              f"(actual {rec['actual_position_text']})", flush=True)
        for m in args.models.split(","):
            e = llm.explain_prediction(ctx, summary, m, use_cache=True, version=args.prompt)
            ok = e["error"] is None
            text = e["text"]
            stated = [x for x in numbers_in(text) if abs(x - pred["probability"] * 100) < 15 and "%" in text]
            pct = re.findall(r"(\d+(?:\.\d+)?)\s?%", text)
            prob_ok = None
            if pct:
                prob_ok = any(abs(float(x) - pred["probability"] * 100) <= 0.6 for x in pct)
            rows.append({"prompt": args.prompt, "case": who, "driverId": d, "raceId": r, "probability": round(pred["probability"], 3),
                         "predicted_podium": pred["podium"], "actual": rec["actual_position_text"], "model": m, "api_ok": ok,
                         "numbers_faithful": ok and not unsupported_numbers(text, ctx, allow_rounding=True),
                         "unsupported": unsupported_numbers(text, ctx, allow_rounding=True) if ok else None,
                         "top3_coverage": round(sum(mentions(text, f) for f in top3.feature) / 3, 3) if ok else None,
                         "probability_ok": prob_ok if ok else None, "causal_flag": causal_flag(text) if ok else None,
                         "latency_s": e["latency_s"], "input_tokens": e["input_tokens"], "output_tokens": e["output_tokens"],
                         "explanation": text})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"explain_cases_{args.prompt}.csv"), index=False)
    assert df.predicted_podium.any() and (~df.predicted_podium).any(), "need a predicted podium and a predicted non-podium"
    ok = df[df.api_ok]
    if len(ok):
        s = ok.groupby("model").agg(cases=("case", "size"), numbers_faithful=("numbers_faithful", "mean"),
                                    top3_coverage=("top3_coverage", "mean"), probability_ok=("probability_ok", "mean"),
                                    causal_rate=("causal_flag", "mean"), mean_latency_s=("latency_s", "mean"),
                                    mean_input_tokens=("input_tokens", "mean"), mean_output_tokens=("output_tokens", "mean")).round(3)
        s.reset_index().to_csv(os.path.join(OUT, f"explain_summary_{args.prompt}.csv"), index=False)
        print(f"\nExplanation fidelity (prompt {args.prompt}):")
        print(s.to_string())
    else:
        print("\nNo API key / API error: only the predictions were computed (explanations are the fallback text).")


def compare():
    paths = {v: os.path.join(OUT, f"explain_summary_{v}.csv") for v in ("e1", "e2")}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        print("Run both first: python -m eval.eval_explain --prompt e1, then --prompt e2. Missing:", *missing, sep="\n  ")
        return
    a, b = (pd.read_csv(paths[v]).set_index("model") for v in ("e1", "e2"))
    cols = ["numbers_faithful", "top3_coverage", "probability_ok", "causal_rate"]
    t = pd.concat({"e1 (before)": a[cols], "e2 (after)": b[cols]}, axis=1).swaplevel(axis=1).sort_index(axis=1, level=0)
    print("Per model:\n" + t.round(3).to_string())
    print("\nMean over models:")
    print(pd.DataFrame({"e1 (before)": a[cols].mean(), "e2 (after)": b[cols].mean()}).round(3).to_string())


if __name__ == "__main__":
    main()
