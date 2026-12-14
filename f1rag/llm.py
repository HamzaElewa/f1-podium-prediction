"""LLM layer: grounded-answer prompt (persona / context / task), zero-shot and few-shot variants, the prediction
explanation prompt, a Groq client with latency + token accounting, and the deterministic fallback.

The language model never sees anything but the retrieved rows; it does not write Cypher and it is told not to use
its own knowledge. If a call fails, callers show only "API connection error" and the fallback text.
"""
import hashlib
import json
import os
import re
import time

from .config import CACHE_DIR, groq_api_key

API_ERROR = "API connection error"

# ---------------------------------------------------------------------------------------------- prompt parts
PERSONA = ("You are Pit Wall, the data analyst on a Formula 1 team's pit wall. Fans ask you questions and you answer from "
           "the team's Formula 1 knowledge graph (a Neo4j database of every championship race 1950-2024). You are "
           "friendly and concise, and you are known for never stating a number you cannot point to in the data.")

TASK_V1 = """Task:
- Answer the question using ONLY the retrieved results in the context. Do not use your own knowledge of Formula 1.
- Quote every number exactly as it appears in the results (no rounding, no new totals or differences).
- Do not add any count, name, date or number that is not in the results.
- If the results do not contain what the question asks, say that the knowledge graph data does not show it.
- In one short clause, state the scope of the figures (what the data covers or excludes), using the scope note.
- Write 1-3 conversational sentences. No bullet lists, no tables, no Cypher, do not mention "rows", "JSON" or "templates"."""

# v2 = the "after" prompt of the before-and-after improvement (see report). The v1 run's weakest metric was
# correctness with few-shot prompting: the small model listed other rows, answered a different question or borrowed
# from the worked examples. v2 makes the model answer the exact question first and keeps the faithfulness rules.
TASK_V2 = """Task (follow every rule):
1. Your FIRST sentence answers exactly what the question asks (who, how many, when, which) with the value from the
   matching result column, e.g. "wins" for "how many wins", the finish_position 1 row for "who won", the first row of
   a ranked list for "the most". Then add at most one or two supporting facts from the same results.
2. Use ONLY the retrieved results below. Your own Formula 1 knowledge is not allowed, even when you are sure it is true.
   Worked examples (if any) are different questions: never take a name or number from them.
3. Copy numbers exactly as written in the results (e.g. 388.5 stays 388.5). Never round, add up, subtract or compute
   percentages yourself.
4. Only mention drivers, teams, circuits and races that appear in the results or in the entities.
5. If something the question asks is not in the results, say plainly "the knowledge graph data does not show" that part.
6. Add the scope in one short clause taken from the scope note (e.g. "counting Grand Prix results only").
7. Answer in 1-3 friendly sentences. No lists, no tables, no Cypher, do not mention rows, JSON or templates."""

# Worked examples. None of these questions is in the intent test set, the QA set or the qualitative sheet, and every
# number was copied from the graph's actual template output (driver_performance, race_result, constructor_performance).
FEWSHOT = [
    {"question": "How many podiums did Sainz get in 2023?",
     "intent": "driver_performance", "entities": "driver = Carlos Sainz (driverId 832); seasons = 2023-2023",
     "scope": "Points are Grand Prix points only (sprint points are not in the graph). A podium is a finish in positions 1-3.",
     "results": [{"driver": "Carlos Sainz", "circuit_filter": "all circuits", "team_filter": "all teams", "first_season": 2023,
                  "last_season": 2023, "race_entries": 22, "points": 178.0, "wins": 1, "podiums": 3, "starts_from_pole": 2,
                  "avg_finish_position": 7.5, "best_finish": 1, "classified_finishes": 19, "teams": ["Ferrari"]}],
     "answer": "Carlos Sainz finished on the podium 3 times in 2023, from 22 race entries with Ferrari, and one of those was a win. "
               "That counts Grand Prix results only, so sprint races are not included."},
    {"question": "Who won the 2016 Spanish Grand Prix?",
     "intent": "race_result", "entities": "race = 2016 Spanish Grand Prix (raceId 952)",
     "scope": "A win is finishing position 1.",
     "results": [{"race": "Spanish Grand Prix", "season": 2016, "date": "2016-05-15", "circuit": "Circuit de Barcelona-Catalunya",
                  "finish_position": 1, "driver": "Max Verstappen", "constructor": "Red Bull", "grid": 4, "points": 25.0, "status": "Finished"},
                 {"race": "Spanish Grand Prix", "season": 2016, "date": "2016-05-15", "circuit": "Circuit de Barcelona-Catalunya",
                  "finish_position": 2, "driver": "Kimi Räikkönen", "constructor": "Ferrari", "grid": 5, "points": 18.0, "status": "Finished"},
                 {"race": "Spanish Grand Prix", "season": 2016, "date": "2016-05-15", "circuit": "Circuit de Barcelona-Catalunya",
                  "finish_position": 3, "driver": "Sebastian Vettel", "constructor": "Ferrari", "grid": 6, "points": 15.0, "status": "Finished"}],
     "answer": "Max Verstappen won the 2016 Spanish Grand Prix at the Circuit de Barcelona-Catalunya for Red Bull, starting from grid slot 4. "
               "Kimi Räikkönen (Ferrari) was second from grid 5 and Sebastian Vettel (Ferrari) third from grid 6, according to the race results in the graph."},
    {"question": "How many points did Aston Martin score in 2023, and how much did they spend?",
     "intent": "constructor_performance", "entities": "constructor = Aston Martin (constructorId 117); seasons = 2023-2023",
     "scope": "Points are Grand Prix points only; sprint points are not in the graph.",
     "results": [{"constructor": "Aston Martin", "first_season": 2023, "last_season": 2023, "races": 22, "car_entries": 44,
                  "points": 266.0, "wins": 0, "podiums": 8, "classified_finishes": 37, "finish_rate": 0.841,
                  "mechanical_retirements": 1, "mechanical_retirement_rate": 0.023, "drivers": ["Lance Stroll", "Fernando Alonso"]}],
     "answer": "Aston Martin scored 266.0 points in 2023 from 44 car entries, with 8 podiums and no wins (Grand Prix results only, sprint points excluded). "
               "The knowledge graph data does not show how much the team spent."},
]


def results_block(templates, max_rows=12):
    parts = []
    for t in templates:
        rows = t["rows"][:max_rows]
        parts.append(f"[{t['name']}] " + ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) if rows else "(no rows)"))
    return "\n".join(parts)


def context_message(question, intent, entities_text, results_text, scope):
    return (f"Context:\nQuestion: {question}\nDetected intent: {intent}\nExtracted entities: {entities_text}\n"
            f"Retrieved results from the knowledge graph:\n{results_text}\nScope note: {scope}")


def grounded_messages(turn, fewshot=False, prompt_version="v1"):
    """Three-part prompt: persona + task in the system message, the context in the user message.
    Few-shot adds worked example answers as earlier user/assistant turns."""
    task = TASK_V2 if prompt_version == "v2" else TASK_V1
    system = PERSONA + "\n\n" + task
    if fewshot:
        # The worked examples sit in the system message, marked as separate questions. As earlier chat turns, a
        # follow-up such as "And in 2020?" was read as a follow-up to the last example (found in the first v1 run).
        parts = []
        for i, ex in enumerate(FEWSHOT, 1):
            rows = "\n".join(json.dumps(r, ensure_ascii=False) for r in ex["results"])
            parts.append(f"--- Example {i} ---\n" + context_message(ex["question"], ex["intent"], ex["entities"], rows, ex["scope"])
                         + "\nAnswer: " + ex["answer"])
        system += ("\n\nWorked examples (separate questions, NOT part of the user's conversation; they only show the "
                   "expected style):\n\n" + "\n\n".join(parts))
    msgs = [{"role": "system", "content": system}]
    question = turn.get("question") or turn["message"]
    if (turn.get("intent_info") or {}).get("followup"):
        question += "  [a follow-up question: what it refers to is given by the extracted entities]"
    scope = " ".join(dict.fromkeys(t["scope"] for t in turn["templates"]))
    msgs.append({"role": "user", "content": context_message(question, turn["intent"], turn["entities_text"],
                                                             results_block(turn["templates"]), scope) + "\nAnswer:"})
    return msgs


def fallback_answer(turn, max_rows=5):
    """Direct reading of the retrieved rows, used when the API key is missing or a call fails."""
    def fmt(k, v):
        return f"{k.replace('_', ' ')}: {', '.join(map(str, v)) if isinstance(v, list) else v}"

    parts = []
    for t in turn["templates"]:
        rows = t["rows"][:max_rows]
        if not rows:
            continue
        # values shared by every row are stated once, then what differs per row
        common = [k for k in rows[0] if len(rows) > 1 and all(r.get(k) == rows[0][k] for r in rows)]
        text = "; ".join(fmt(k, rows[0][k]) for k in common)
        per_row = ["; ".join(fmt(k, v) for k, v in r.items() if k not in common) for r in rows]
        parts.append((text + ". " if text else "") + " | ".join(per_row))
    if not parts:
        return "The knowledge graph has no data for that question."
    return "From the knowledge graph: " + " || ".join(parts)


# ---------------------------------------------------------------------------------------------- explanation prompt
EXPLAIN_PERSONA = ("You are Pit Wall, the race-strategy analyst of a Formula 1 team. You explain what the team's podium "
                   "prediction model said to fans who are not data scientists.")
EXPLAIN_TASK = """Task:
- In 4-6 plain sentences, explain the prediction for this driver and race.
- Say which inputs pushed the podium probability UP and which pushed it DOWN, and by roughly how much
  (use the percentage-point contributions given, e.g. "about +12 points").
- These contributions show what the model RELIES ON for this prediction. They are not causes: never say a feature
  "caused", "led to", "made" or "guarantees" a podium. Use words like "the model counts this in the driver's favour" or "weighs against".
- You may mention the general importance findings and the pre-race facts from the knowledge graph, but only those given.
- Use only the features, values and facts in the context. Do not invent any feature, value, result or fact.
- Translate feature names into fan language (e.g. "grid slot", "points share of the championship leader")."""


# e2: the "after" explanation prompt. Targets the weakest first-run metric (numbers faithful, 0.33-0.83): the models
# added contributions up or merged inputs themselves. e2 forbids that and points them at the pre-computed totals.
EXPLAIN_TASK_E2 = EXPLAIN_TASK + """
- Quote each contribution exactly as one input, as given (e.g. "about +12 points"). Never add, subtract or combine
  contributions yourself. For an overall figure, use only the totals given in the context.
- Do not predict the race result ("will finish on the podium"); say what the model estimates.
- An average finish of 0 means the driver or team won all of those races; describe it that way, never as "zero"."""

EXPLAIN_VERSIONS = {"e1": EXPLAIN_TASK, "e2": EXPLAIN_TASK_E2}


def explanation_messages(ctx, version="e2"):
    return [{"role": "system", "content": EXPLAIN_PERSONA + "\n\n" + EXPLAIN_VERSIONS[version]},
            {"role": "user", "content": "Context:\n" + ctx + "\nExplanation:"}]


def explanation_fallback(pred):
    up = ", ".join(f"{c['label']} ({c['pp']:+.1f} pts)" for c in pred["top_positive"][:3]) or "none"
    down = ", ".join(f"{c['label']} ({c['pp']:+.1f} pts)" for c in pred["top_negative"][:3]) or "none"
    return (f"The model gives a podium probability of {pred['probability']:.1%} "
            f"({'podium' if pred['podium'] else 'no podium'} at the {pred['threshold']:.3f} threshold). "
            f"Inputs it counts in favour: {up}. Inputs that weigh against: {down}. "
            "These are what the model relies on, not causes of the result.")


# ---------------------------------------------------------------------------------------------- Groq client
class LLMError(Exception):
    pass


_client = None


def _get_client():
    global _client
    key = groq_api_key()
    if not key:
        raise LLMError("missing GROQ_API_KEY")
    if _client is None:
        from groq import Groq
        _client = Groq(api_key=key, max_retries=2, timeout=60)
    return _client


def _extra_args(model):
    if model.startswith("qwen/"):
        return {"reasoning_format": "hidden"}
    if model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": "low", "include_reasoning": False}
    return {}


def _clean(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return text.strip()


def chat(model, messages, max_tokens=350, temperature=0.0, use_cache=False):
    """One completion. Returns dict(text, latency_s, input_tokens, output_tokens, model). Raises LLMError on failure."""
    key = hashlib.md5(json.dumps([model, messages, max_tokens, temperature]).encode()).hexdigest()
    path = os.path.join(CACHE_DIR, "llm", key + ".json")
    if use_cache and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return {**json.load(f), "cached": True}
    client = _get_client()
    extra = _extra_args(model)
    last_err = None
    for attempt in range(4):
        try:
            t0 = time.time()
            r = client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens + (600 if extra else 0),
                                               temperature=temperature, **extra)
            out = {"text": _clean(r.choices[0].message.content), "latency_s": round(time.time() - t0, 3),
                   "input_tokens": getattr(r.usage, "prompt_tokens", None), "output_tokens": getattr(r.usage, "completion_tokens", None),
                   "model": model}
            if use_cache:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(out, f)
            return out
        except Exception as e:                      # noqa: BLE001 - every failure is reported the same way
            last_err = e
            msg = str(e)
            if extra and ("reasoning" in msg or "include_reasoning" in msg) and "400" in msg:
                extra = {}                          # model does not accept the reasoning switches: retry without them
                continue
            if "429" in msg or "rate" in msg.lower():
                wait = 8 * (attempt + 1)
                m = re.search(r"try again in ([\d.]+)s", msg)
                if m:
                    wait = float(m.group(1)) + 1
                time.sleep(min(wait, 60))
                continue
            break
    raise LLMError(str(last_err))


def available():
    return bool(groq_api_key())


def answer_turn(turn, model, fewshot=False, prompt_version="v1", use_cache=False):
    """Grounded answer for one retrieved turn. On any API failure: error = API_ERROR and text = the direct reading of
    the results (fallback). Returns dict(model, text, error, latency_s, input_tokens, output_tokens, prompt)."""
    msgs = grounded_messages(turn, fewshot=fewshot, prompt_version=prompt_version)
    try:
        r = chat(model, msgs, use_cache=use_cache)
        return {"model": model, "text": r["text"], "error": None, "latency_s": r["latency_s"],
                "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"], "prompt": msgs,
                "fewshot": fewshot, "prompt_version": prompt_version}
    except Exception as e:                                  # noqa: BLE001
        return {"model": model, "text": fallback_answer(turn), "error": API_ERROR, "detail": str(e)[:200],
                "latency_s": None, "input_tokens": None, "output_tokens": None, "prompt": msgs,
                "fewshot": fewshot, "prompt_version": prompt_version}


def explain_prediction(ctx, pred_summary, model, use_cache=False, version="e2"):
    msgs = explanation_messages(ctx, version)
    try:
        r = chat(model, msgs, max_tokens=400, use_cache=use_cache)
        return {"model": model, "text": r["text"], "error": None, "latency_s": r["latency_s"],
                "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"], "prompt": msgs}
    except Exception as e:                                  # noqa: BLE001
        return {"model": model, "text": explanation_fallback(pred_summary), "error": API_ERROR, "detail": str(e)[:200],
                "latency_s": None, "input_tokens": None, "output_tokens": None, "prompt": msgs}
