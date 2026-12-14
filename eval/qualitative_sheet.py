"""Qualitative rating sheet: 4 questions per intent x every model, to be rated by two people.

  python -m eval.qualitative_sheet                 # build + print the sheet -> eval/results/qualitative_sheet.csv
  python -m eval.qualitative_sheet --score FILE    # after rating: mean fluency per model / intent, rater agreement,
                                                   # causal-flag rate

Columns to fill: fluency_rater1, fluency_rater2 (1 = hard to read / wrong register ... 5 = natural, clear, concise),
causal_rater (1 if the text presents a correlation as a cause, else 0). causal_auto is the automatic regex flag.
Answers come from the same cached calls as eval_qa / eval_explain (.cache/llm), so building the sheet is cheap.
"""
import argparse
import os
import textwrap
import warnings

warnings.filterwarnings("ignore")

import pandas as pd                                     # noqa: E402

from f1rag import llm, prediction as P                  # noqa: E402
from f1rag.config import LLM_MODELS                     # noqa: E402
from f1rag.session import Assistant                     # noqa: E402
from eval.metrics import causal_flag                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

QUESTIONS = {
    "driver_performance": ["How many podiums did Leclerc get in 2022?", "How many wins did Hamilton have at Silverstone before 2020?",
                           "What was Daniel Ricciardo's average result at Baku?", "How many points did Sebastian Vettel score with Ferrari?"],
    "constructor_performance": ["How reliable was Williams between 2014 and 2021?", "How many wins did redbull get in 2023?",
                                "What's Ferrari's win count for 2004?", "How dependable were Haas cars in 2019?"],
    "head_to_head": ["Compare Norris and Ricciardo as teammates at McLaren", "Did Sainz outscore Leclerc in 2021?",
                     "Rosberg or Hamilton: who finished in front more in 2016?", "Webber and Vettel at Red Bull, who did better?"],
    "race_result": ["Who won the 2019 German Grand Prix?", "Who was the victor of the 1988 Monaco Grand Prix?",
                    "In what position did Norris end the 2024 Miami Grand Prix?", "Which team won the 2022 Japanese Grand Prix?"],
    "circuit_info": ["Tell me about Suzuka", "Who has won the most races at Monza?", "Give me some facts about Interlagos",
                     "How many races has Melbourne hosted?"],
    "qualifying": ["Who took pole at the 2021 Italian Grand Prix?", "How many poles did Verstappen get in 2023?",
                   "Which driver had the most pole positions in 2015?", "How did Hamilton qualify at the 2020 British Grand Prix?"],
    "grid_gains": ["Who gained the most places at Monza 2021?", "How many positions did Perez lose at the 2022 Monaco Grand Prix?",
                   "Which driver made up the most places in 2019?", "Average positions gained by Hulkenberg per race"],
    "pit_stops": ["What was the fastest pit stop at the 2023 Qatar Grand Prix?", "How many pit stops did Hamilton make in 2021?",
                  "Average pit stop duration for Bottas in 2019", "Who had the quickest stop in the 2021 Dutch Grand Prix?"],
    "season_standings": ["Who won the 2008 championship?", "Who was world champion in 1994?",
                         "Which constructor topped the table in 2010?", "How many rounds were there in the 2023 season?"],
    "team_changes": ["Which drivers changed teams between 2020 and 2021?", "Which teams did Alonso drive for?",
                     "Who moved constructors between 2018 and 2019?", "Name the teams Sebastian Vettel drove for"],
    "driver_profile": ["When was Alonso born?", "Where is Kimi Raikkonen from?", "What number does Lewis Hamilton race with?",
                       "Tell me about Nico Hulkenberg"],
}
EXPLAIN_CASES = [(830, 1110), (846, 1126), (4, 1126), (807, 1110)]   # predict_podium: 4 driver-race explanations


def build(models, fewshot, prompt_version):
    a = Assistant()
    rows = []
    for intent, qs in QUESTIONS.items():
        for q in qs:
            turn = a.new_session().process(q)
            for m in models:
                if turn["type"] == "answer":
                    ans = llm.answer_turn(turn, m, fewshot=fewshot, prompt_version=prompt_version, use_cache=True)
                    text, err = ans["text"], ans["error"]
                else:
                    text, err = turn.get("reply"), f"pipeline returned '{turn['type']}' (no LLM call)"
                rows.append({"intent": intent, "question": q, "model": m, "answer": text, "note": err or "",
                             "fluency_rater1": "", "fluency_rater2": "", "causal_rater": "", "causal_auto": int(causal_flag(text or ""))})
    for d, r in EXPLAIN_CASES:
        pf = P.prefill({"driver_id": d, "race_id": r})
        rec = pf["record"]
        who = f"{rec['driver_name']} ({rec['constructor_name']}), {int(rec['year'])} {rec['race_name']}"
        row, notes = P.validate(pf["values"], pf["quali_recorded"], pf["debutant"], pf["pit_lane"])
        pred = P.predict(row)
        expl = P.explain(row, lime=False)
        facts, _ = P.pre_race_facts(d, r)
        ctx, pos, neg = P.explanation_context(who, pred, expl, facts, notes)
        for m in models:
            e = llm.explain_prediction(ctx, {**pred, "top_positive": pos, "top_negative": neg}, m, use_cache=True)
            rows.append({"intent": "predict_podium", "question": f"Explain the prediction for {who}", "model": m,
                         "answer": e["text"], "note": e["error"] or "", "fluency_rater1": "", "fluency_rater2": "",
                         "causal_rater": "", "causal_auto": int(causal_flag(e["text"]))})
    return pd.DataFrame(rows)


def score(path):
    df = pd.read_csv(path)
    for c in ["fluency_rater1", "fluency_rater2", "causal_rater"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["fluency_mean"] = df[["fluency_rater1", "fluency_rater2"]].mean(axis=1)
    print("Mean fluency (1-5) and causal rate per model:")
    print(df.groupby("model").agg(fluency=("fluency_mean", "mean"), causal_rater=("causal_rater", "mean"),
                                  causal_auto=("causal_auto", "mean"), n=("answer", "size")).round(2).to_string())
    print("\nMean fluency per intent and model:")
    print(df.pivot_table(index="intent", columns="model", values="fluency_mean", aggfunc="mean").round(2).to_string())
    both = df.dropna(subset=["fluency_rater1", "fluency_rater2"])
    if len(both):
        exact = (both.fluency_rater1 == both.fluency_rater2).mean()
        within1 = ((both.fluency_rater1 - both.fluency_rater2).abs() <= 1).mean()
        print(f"\nRater agreement on {len(both)} items: exact {exact:.2f}, within one point {within1:.2f}")
        try:
            from sklearn.metrics import cohen_kappa_score
            print(f"Quadratic-weighted Cohen's kappa: "
                  f"{cohen_kappa_score(both.fluency_rater1.astype(int), both.fluency_rater2.astype(int), weights='quadratic'):.2f}")
        except Exception:                                # noqa: BLE001
            pass
    rated = df.dropna(subset=["causal_rater"])
    if len(rated):
        print(f"Causal flag: raters {rated.causal_rater.mean():.2f}, regex {rated.causal_auto.mean():.2f}, "
              f"agreement {(rated.causal_rater == rated.causal_auto).mean():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(LLM_MODELS))
    ap.add_argument("--zero-shot", action="store_true", help="use the zero-shot prompt (default: few-shot)")
    ap.add_argument("--prompt", default="v2", choices=["v1", "v2"])
    ap.add_argument("--score", help="a filled-in sheet to summarise")
    args = ap.parse_args()
    if args.score:
        score(args.score)
        return
    df = build(args.models.split(","), fewshot=not args.zero_shot, prompt_version=args.prompt)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "qualitative_sheet.csv")
    df.to_csv(path, index=False)
    print(f"QUALITATIVE RATING SHEET - {df.question.nunique()} questions x {df.model.nunique()} models = {len(df)} rows")
    print("Rate fluency 1-5 (1 = hard to read, 5 = natural and concise) and causal 0/1 (1 = correlation stated as a cause).\n")
    for (intent, q), g in df.groupby(["intent", "question"], sort=False):
        print("=" * 100)
        print(f"[{intent}] {q}")
        for r in g.itertuples():
            print(f"  -- {r.model}{'  (' + r.note + ')' if r.note else ''}")
            print(textwrap.indent(textwrap.fill(str(r.answer), 95), "     "))
            print("     fluency rater 1: ___   fluency rater 2: ___   causal (0/1): ___   "
                  f"[auto causal flag: {r.causal_auto}]")
    print(f"\nSaved {path}: fill the rater columns, then run  python -m eval.qualitative_sheet --score {path}")


if __name__ == "__main__":
    main()
