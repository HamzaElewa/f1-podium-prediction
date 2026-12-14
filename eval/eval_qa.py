"""End-to-end QA evaluation on eval/qa_testset.json.

  python -m eval.eval_qa                         # retrieval stages only (no LLM)
  python -m eval.eval_qa --llm                   # + every model in F1_LLM_MODELS, zero-shot and few-shot, prompt v1
  python -m eval.eval_qa --llm --prompt v2       # the 'after' prompt of the before/after improvement
  python -m eval.eval_qa --llm --models llama-3.3-70b-versatile,qwen/qwen3-32b

Stages per item (each judged against the gold expectation):
  type (answer / clarify / refuse / no_data / predict) -> intent -> entities (parameters) -> template -> retrieval
  (the pipeline's rows equal the gold template run with the gold parameters, at evaluation time) -> LLM answer.
LLM metrics: correctness (key values stated), faithfulness (no unsupported number), mean latency, mean input/output
tokens. Out-of-scope refusal is done before any model is called, so it is the same for every model.
Responses are cached in .cache/llm so a rerun costs nothing; delete the cache to re-query.
"""
import argparse
import json
import os
import warnings

warnings.filterwarnings("ignore")

import pandas as pd                                    # noqa: E402

from f1rag import db, llm                              # noqa: E402
from f1rag.config import FIRST_SEASON, LAST_SEASON, LLM_MODELS   # noqa: E402
from f1rag.session import Assistant                    # noqa: E402
from f1rag.templates import T, MECHANICAL_STATUSES     # noqa: E402
from eval.metrics import value_stated, unsupported_numbers   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def gold_params(template, given):
    p = {k: None for k in T[template]["params"]}
    if "year_from" in p:
        p["year_from"], p["year_to"] = FIRST_SEASON, LAST_SEASON
    if "teammates_only" in p:
        p["teammates_only"] = False
    if "mechanical_statuses" in p:
        p["mechanical_statuses"] = MECHANICAL_STATUSES
    p.update(given)
    return p


def run_conversation(assistant, turns):
    s = assistant.new_session()
    turn = None
    for m in turns:
        turn = s.process(m)
    return turn


def stage_check(item, turn):
    exp = item["expect"]
    r = {"id": item["id"], "category": item["category"], "question": item["turns"][-1], "n_turns": len(item["turns"]),
         "expected_type": exp["type"], "got_type": turn["type"], "expected_intent": exp["intent"], "got_intent": turn.get("intent")}
    r["type_ok"] = turn["type"] == exp["type"]
    r["intent_ok"] = turn.get("intent") == exp["intent"]
    r["entities_ok"] = r["template_ok"] = r["retrieval_ok"] = None
    gold_rows = None
    if exp["type"] == "answer":
        name = exp["template"]
        gp = gold_params(name, exp["params"])
        gold_rows, _ = db.run(T[name]["cypher"], gp)
        got = next((t for t in turn.get("templates", []) if t["name"] == name), None)
        params = (turn.get("params") or {})
        check = {k: v for k, v in gp.items() if k != "mechanical_statuses" and (k in exp["params"] or k in ("year_from", "year_to"))}
        r["entities_ok"] = all(params.get(k) == v for k, v in check.items()) if params else False
        r["template_ok"] = got is not None
        r["retrieval_ok"] = got is not None and got["rows"] == gold_rows
        r["gold_first_row"] = json.dumps(gold_rows[0] if gold_rows else None, ensure_ascii=False)
    stages = ["type_ok", "intent_ok", "entities_ok", "template_ok", "retrieval_ok"]
    r["first_failing_stage"] = next((s.replace("_ok", "") for s in stages if r[s] is False), None)
    return r, gold_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--models", default=",".join(LLM_MODELS))
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2"])
    ap.add_argument("--shots", default="zero,few")
    ap.add_argument("--classifier", default="hybrid", choices=["hybrid", "rules", "embedding"])
    args = ap.parse_args()

    items = json.load(open(os.path.join(HERE, "qa_testset.json"), encoding="utf-8"))["items"]
    assistant = Assistant(classifier=args.classifier)
    stage_rows, llm_rows = [], []
    for item in items:
        turn = run_conversation(assistant, item["turns"])
        r, gold_rows = stage_check(item, turn)
        stage_rows.append(r)
        if not args.llm or turn["type"] != "answer" or item["expect"]["type"] != "answer":
            continue
        for model in args.models.split(","):
            for shots in args.shots.split(","):
                a = llm.answer_turn(turn, model, fewshot=(shots == "few"), prompt_version=args.prompt, use_cache=True)
                # everything the model was shown: rows, question, entities and the scope note
                context = {"rows": [t["rows"][:12] for t in turn["templates"]], "question": turn.get("question") or turn["message"],
                           "entities": turn.get("entities_text"), "scope": [t["scope"] for t in turn["templates"]]}
                ok_api = a["error"] is None
                key_vals = {k: (gold_rows[0].get(k) if gold_rows else None) for k in item.get("key", [])}
                correct = ok_api and bool(gold_rows) and all(value_stated(v, a["text"]) for v in key_vals.values())
                bad = unsupported_numbers(a["text"], context) if ok_api else []
                llm_rows.append({"id": item["id"], "category": item["category"], "model": model, "shots": shots,
                                 "prompt": args.prompt, "api_ok": ok_api, "retrieval_ok": r["retrieval_ok"],
                                 "correct": correct, "faithful": ok_api and not bad, "unsupported_numbers": bad,
                                 "latency_s": a["latency_s"], "input_tokens": a["input_tokens"],
                                 "output_tokens": a["output_tokens"], "answer": a["text"]})
        print(f"{item['id']} done", flush=True)

    os.makedirs(OUT, exist_ok=True)
    st = pd.DataFrame(stage_rows)
    st.to_csv(os.path.join(OUT, f"qa_stages_{args.classifier}.csv"), index=False)
    print(f"\n{len(st)} QA items ({(st.expected_type == 'answer').sum()} answer, {(st.expected_type == 'clarify').sum()} clarify, "
          f"{(st.expected_type == 'refuse').sum()} refuse, {(st.expected_type == 'no_data').sum()} no data, "
          f"{(st.expected_type == 'predict').sum()} predict); {(st.n_turns > 1).sum()} are multi-turn.")
    summ = {"n_items": len(st)}
    for s in ["type_ok", "intent_ok", "entities_ok", "template_ok", "retrieval_ok"]:
        col = st[s].dropna().astype(bool)
        summ[s.replace("_ok", "_accuracy")] = round(col.mean(), 3)
        print(f"  {s:13s} {col.mean():.3f}  ({col.sum()}/{len(col)})")
    oos = st[st.expected_type == "refuse"]
    summ["oos_refusal_rate"] = round((oos.got_type == "refuse").mean(), 3)
    summ["false_refusals"] = int(((st.got_type == "refuse") & (st.expected_type != "refuse")).sum())
    summ["end_to_end_retrieval_accuracy"] = round(st.first_failing_stage.isna().mean(), 3)
    print(f"  End-to-end (no stage failed): {st.first_failing_stage.isna().sum()}/{len(st)}")
    summ["errors_by_stage"] = st.first_failing_stage.value_counts().to_dict()
    print("  OOS refusal rate", summ["oos_refusal_rate"], "| false refusals", summ["false_refusals"])
    print("  Errors by first failing stage:", summ["errors_by_stage"])
    fails = st[st.first_failing_stage.notna()][["id", "category", "question", "expected_type", "got_type", "expected_intent",
                                                "got_intent", "first_failing_stage"]]
    if len(fails):
        print(fails.to_string(index=False))

    if llm_rows:
        lr = pd.DataFrame(llm_rows)
        tag = f"{args.prompt}"
        lr.to_csv(os.path.join(OUT, f"qa_llm_{tag}.csv"), index=False)
        agg = lr.groupby(["model", "shots"]).agg(n=("id", "size"), api_ok=("api_ok", "mean"), correctness=("correct", "mean"),
                                                 faithfulness=("faithful", "mean"), mean_latency_s=("latency_s", "mean"),
                                                 mean_input_tokens=("input_tokens", "mean"),
                                                 mean_output_tokens=("output_tokens", "mean")).round(3)
        agg["oos_refusal"] = summ["oos_refusal_rate"]
        print(f"\nLLM comparison (prompt {args.prompt}):")
        print(agg.to_string())
        agg.reset_index().to_csv(os.path.join(OUT, f"qa_llm_summary_{tag}.csv"), index=False)
        summ["llm"] = json.loads(agg.reset_index().to_json(orient="records"))
    with open(os.path.join(OUT, f"qa_summary_{args.classifier}_{args.prompt}{'_llm' if args.llm else ''}.json"), "w") as f:
        json.dump(summ, f, indent=2, default=str)


if __name__ == "__main__":
    main()
