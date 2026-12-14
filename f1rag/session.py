"""Session state and the question-answering pipeline:

  message -> entity extraction -> intent classification -> follow-up / cache merge -> clarification if needed
          -> template selection -> parameterised Cypher -> retrieved rows (+ subgraph) -> (LLM answer done by the caller)

The entity cache holds the last identified entities. A follow-up reuses it and replaces only the slot the new message
names ("And in 2020?" replaces the season, "What about Norris?" replaces the driver). An out-of-scope message does not
clear the cache. Clarification questions (ambiguous name, missing entity, several races) are kept as a pending state
that the next message can answer.
"""
import copy
import datetime as _dt
import json
import re
import time

from . import db
from .config import FIRST_SEASON, LAST_SEASON, LOG_DIR
from .entities import EntityExtractor, normalize
from .intents import (EmbeddingClassifier, rule_classify, is_followup_shape, has_f1_cue, INTENTS)
from .templates import T, select_templates, MECHANICAL_STATUSES

REFUSAL = ("I don't have the knowledge to answer that. I can only answer questions that the Formula 1 knowledge graph "
           "covers (race results, drivers, teams, circuits, qualifying, pit stops and seasons 1950-2024), or run the podium prediction.")
REPHRASE = ("I'm not sure what you would like to know. Could you rephrase? For example: \"How many wins did Hamilton have at "
            "Silverstone before 2020?\" or \"Who won the 2019 German Grand Prix?\"")

SLOT_KEYS = ["driver", "driver2", "constructor", "circuit", "gp", "race", "year_from", "year_to", "top_n"]
REQUIRED = {
    "driver_performance": ["driver"], "constructor_performance": ["constructor"], "head_to_head": ["driver", "driver2"],
    "race_result": ["race"], "circuit_info": ["circuit"], "season_standings": ["season"], "driver_profile": ["driver"],
    "qualifying": ["race|driver|season"], "grid_gains": ["race|driver|season"], "pit_stops": ["race|driver|season"],
    "team_changes": ["driver|season"], "predict_podium": ["driver"],
}
RACE_LEVEL = {"race_result", "qualifying", "grid_gains", "pit_stops", "predict_podium"}
ORDINAL_WORDS = {"first": 0, "1": 0, "one": 0, "second": 1, "2": 1, "two": 1, "third": 2, "3": 2, "three": 2,
                 "fourth": 3, "4": 3, "four": 3, "fifth": 4, "5": 4, "five": 4}


def empty_cache():
    return {"intent": None, **{k: None for k in SLOT_KEYS}}


def rows_empty(rows):
    if not rows:
        return True

    def blank(v):
        return v is None or v == 0 or v == [] or v == "" or v == "all circuits" or v == "all teams"
    return all(all(blank(v) for v in r.values()) for r in rows)


class Assistant:
    """Holds the shared, read-only parts: entity extractor, classifiers."""

    def __init__(self, classifier="hybrid", load_embedder=True):
        self.extractor = EntityExtractor()
        self.embedder = EmbeddingClassifier(self.extractor) if load_embedder else None
        self.classifier = classifier

    def new_session(self):
        return Session(self)


class Session:
    def __init__(self, assistant):
        self.a = assistant
        self.E = assistant.extractor
        self.cache = empty_cache()
        self.pending = None
        self.turns = []

    # ------------------------------------------------------------------ classification
    def classify(self, message, ex):
        mode = self.a.classifier
        follow = is_followup_shape(message, ex)
        r = rule_classify(message, ex) if mode in ("hybrid", "rules") else None
        info = {"method": mode}
        if r is not None:
            return r, {**info, "decided_by": "rules", "followup_shape": follow}
        if mode in ("hybrid", "rules") and follow and self.cache["intent"]:
            return None, {**info, "decided_by": "follow-up (no new intent named)", "followup_shape": True}
        if mode in ("hybrid", "embedding") and self.a.embedder is not None:
            if mode == "embedding" and follow and self.cache["intent"]:
                # same follow-up rule for the neural classifier: a message shaped like a follow-up only keeps the
                # cached intent unless it is confidently about another intent
                e, einfo = self.a.embedder.classify(message, ex)
                if e is None or einfo.get("margin", 0) < 0.05:
                    return None, {**info, "decided_by": "follow-up (no new intent named)", "embedding": einfo}
                return e, {**info, "decided_by": "embedding", "embedding": einfo}
            e, einfo = self.a.embedder.classify(message, ex)
            return e, {**info, "decided_by": "embedding", "embedding": einfo}
        if mode == "rules" and not has_f1_cue(message, ex):
            return "out_of_scope", {**info, "decided_by": "rules"}
        return None, {**info, "decided_by": "none"}

    # ------------------------------------------------------------------ entity slots from one message
    def _resolve_kind(self, matches, kind, yf, yt, ambiguous):
        out = []
        for m in matches:
            _id, cands = self.E.resolve(m, kind, yf, yt)
            if _id is None:
                ambiguous.append((kind, m.text, cands))
            elif _id not in out:
                out.append(_id)
        return out

    def message_slots(self, ex, year_context=(None, None)):
        """Slots named by this message. Ambiguous names are returned separately for a clarification question."""
        s = {}
        if ex.all_time:
            s["year_from"], s["year_to"] = FIRST_SEASON, LAST_SEASON
        if ex.year_from is not None:
            s["year_from"], s["year_to"] = ex.year_from, ex.year_to
        yf = s.get("year_from", year_context[0])
        yt = s.get("year_to", year_context[1])
        amb = []
        drivers = self._resolve_kind(ex.drivers, "driver", yf, yt, amb)
        if drivers:
            s["driver"] = drivers[0]
        if len(drivers) > 1:
            s["driver2"] = drivers[1]
        cons = self._resolve_kind(ex.constructors, "constructor", yf, yt, amb)
        if cons:
            s["constructor"] = cons[0]
        circs = self._resolve_kind(ex.circuits, "circuit", yf, yt, amb)
        if circs:
            s["circuit"] = circs[0]
        if ex.gps:
            s["gp"] = ex.gps[0].ids[0]
        if ex.top_n:
            s["top_n"] = ex.top_n
        return s, amb

    # ------------------------------------------------------------------ main entry
    def process(self, message):
        t0 = time.time()
        ex = self.E.extract(message)
        base = {"message": message, "question": message, "cache_before": copy.deepcopy(self.cache), "templates": [], "graph": None}

        # 1) a pending clarification may be answered by this message
        if self.pending:
            resumed = self._resume_pending(message, ex)
            if resumed is not None:
                return self._finish(resumed, t0)

        # 2) intent
        intent, info = self.classify(message, ex)
        followup = intent is None and self.cache["intent"] is not None and (is_followup_shape(message, ex) or ex.has_entities)
        if intent is None and followup:
            intent = self.cache["intent"]
            info = {**info, "followup": True}
        if intent is None:
            return self._finish({**base, "type": "rephrase", "intent": None, "intent_info": info, "reply": REPHRASE}, t0)
        if intent == "out_of_scope":
            # refusal, no retrieval trace, cache untouched
            return self._finish({**base, "type": "refuse", "intent": intent, "intent_info": info, "reply": REFUSAL}, t0)

        # 3) slots: this message, merged with the cache
        is_follow = bool(info.get("followup"))
        year_ctx = (self.cache["year_from"], self.cache["year_to"]) if (is_follow or ex.anaphora) else (None, None)
        new, amb = self.message_slots(ex, year_ctx)
        slots = self._merge(intent, new, ex, is_follow)

        if amb:
            kind, text, cands = amb[0]
            slot = "driver" if kind == "driver" else kind
            if kind == "driver" and slots.get("driver") is not None and len(ex.drivers) > 1:
                slot = "driver2"
            self.pending = {"type": "ambiguous", "kind": kind, "slot": slot, "candidates": cands, "intent": intent,
                            "slots": slots, "message": message, "ex_numbers": self._numbers(ex)}
            opts = "; ".join(f"{i + 1}. {self.E.describe_candidate(kind, c)}" for i, c in enumerate(cands))
            reply = f"\"{text.title()}\" matches more than one {kind} in the knowledge graph. Which one do you mean? {opts}"
            return self._finish({**base, "type": "clarify", "intent": intent, "intent_info": info, "reply": reply,
                                 "slots": slots}, t0)
        return self._finish(self._complete(intent, info, slots, message, base, ex), t0)

    # ------------------------------------------------------------------ merge with cache
    def _merge(self, intent, new, ex, is_follow):
        c = self.cache
        if is_follow:
            slots = {k: c[k] for k in SLOT_KEYS}
            slots.pop("race", None)
            if intent == "head_to_head" and "driver" in new and "driver2" not in new:
                # "What about Russell?" in a head-to-head replaces the second driver
                new = {**{k: v for k, v in new.items() if k != "driver"}, "driver2": new["driver"]}
            if ("gp" in new or "circuit" in new):
                slots["gp"], slots["circuit"] = None, None
            slots.update(new)
        else:
            slots = {k: new.get(k) for k in SLOT_KEYS}
            slots.pop("race", None)
            needs = REQUIRED.get(intent, [])
            # a required slot the message does not name comes from the cache ("How many points did he score in 2019?")
            for req in needs:
                for k in req.split("|"):
                    k2 = {"season": "year_from"}.get(k, k)
                    if k2 == "race":
                        continue
                    if slots.get(k2) is None and c.get(k2) is not None and (ex.anaphora or "|" not in req):
                        if k2 == "year_from":
                            slots["year_from"], slots["year_to"] = c["year_from"], c["year_to"]
                        else:
                            slots[k2] = c[k2]
                        break
            if intent == "head_to_head" and slots.get("driver") and not slots.get("driver2") and c.get("driver") \
                    and c["driver"] != slots["driver"]:
                slots["driver2"] = c["driver"]
            # an optional slot carries over only when a pronoun points at it: "there"/"that race" -> the place,
            # "that team"/"they" -> the team, "then"/"that season" (or "he" with no season named) -> the seasons.
            kinds = set(getattr(ex, "anaphora_kinds", ()))
            if "place" in kinds and not slots.get("gp") and not slots.get("circuit"):
                slots["gp"], slots["circuit"] = c.get("gp"), c.get("circuit")
            if "team" in kinds and slots.get("constructor") is None:
                slots["constructor"] = c.get("constructor")
            if (kinds & {"time", "person", "team"}) and slots.get("year_from") is None and c.get("year_from") is not None:
                slots["year_from"], slots["year_to"] = c["year_from"], c["year_to"]
        return slots

    # ------------------------------------------------------------------ clarification answers
    def _resume_pending(self, message, ex):
        p = self.pending
        norm = normalize(message)
        chosen = None
        if p["type"] in ("ambiguous", "race_choice"):
            cands = p["candidates"]
            kind = p.get("kind", "race")
            for m in ex.drivers + ex.constructors + ex.circuits:
                hit = [i for i in m.ids if i in cands]
                if len(hit) == 1:
                    chosen = hit[0]
            if chosen is None:
                if len(norm.split()) <= 4:
                    hits = [(w, idx) for w, idx in ORDINAL_WORDS.items() if re.search(rf"\b{w}\b", norm) and idx < len(cands)]
                    if len(hits) > 1:                       # "the second one": "one" is a filler word, not option 1
                        hits = [h for h in hits if h[0] != "one"] or hits
                    if hits:
                        chosen = cands[hits[0][1]]
            if chosen is None:
                for cand in cands:
                    label = normalize(self.E.label(kind, cand))
                    first = label.split()[0]
                    if label in norm or (len(norm.split()) <= 3 and first in norm.split()):
                        chosen = cand
                        break
            if chosen is None:
                self.pending = None
                return None
            slots = dict(p["slots"])
            if p["type"] == "race_choice":
                slots["race"] = chosen
            else:
                slots[p["slot"]] = chosen
            self.pending = None
            # the clarification answer ("the second one") is not the question: the LLM gets the original question
            base = {"message": message, "question": p["message"], "cache_before": copy.deepcopy(self.cache),
                    "templates": [], "graph": None}
            return self._complete(p["intent"], {"method": self.a.classifier, "decided_by": "clarification answer"},
                                  slots, p["message"], base, None, numbers=p.get("ex_numbers"))
        if p["type"] == "missing":
            new, amb = self.message_slots(ex, (p["slots"].get("year_from"), p["slots"].get("year_to")))
            if not new and not amb:
                self.pending = None
                return None
            if amb:
                self.pending = None
                return None
            slots = dict(p["slots"])
            for k, v in new.items():
                if v is not None and (slots.get(k) is None or k in ("year_from", "year_to", "gp", "circuit")):
                    slots[k] = v
            if p["slot"] == "driver2" and "driver" in new and slots.get("driver") == new["driver"] and p["slots"].get("driver") != new["driver"]:
                slots["driver2"] = new["driver"]
                slots["driver"] = p["slots"].get("driver")
            self.pending = None
            # the clarification answer ("the second one") is not the question: the LLM gets the original question
            base = {"message": message, "question": p["message"], "cache_before": copy.deepcopy(self.cache),
                    "templates": [], "graph": None}
            return self._complete(p["intent"], {"method": self.a.classifier, "decided_by": "clarification answer"},
                                  slots, p["message"], base, None, numbers=p.get("ex_numbers"))
        self.pending = None
        return None

    @staticmethod
    def _numbers(ex):
        return {"grid": ex.grid, "quali": ex.quali, "field_size": ex.field_size, "pit_lane": ex.pit_lane} if ex else {}

    # ------------------------------------------------------------------ required slots, race resolution, retrieval
    def _ask_missing(self, intent, info, slots, message, base, slot, question, numbers):
        self.pending = {"type": "missing", "slot": slot, "intent": intent, "slots": slots, "message": message, "ex_numbers": numbers}
        return {**base, "type": "clarify", "intent": intent, "intent_info": info, "reply": question, "slots": slots}

    def _complete(self, intent, info, slots, message, base, ex, numbers=None):
        numbers = numbers if numbers is not None else self._numbers(ex)
        s = dict(slots)
        single_year = s.get("year_from") is not None and s.get("year_from") == s.get("year_to")

        # circuit from a Grand Prix name when the intent is about a circuit
        if intent == "circuit_info" and s.get("circuit") is None and s.get("gp"):
            s["circuit"] = self.E.circuit_of_gp(s["gp"])

        # race resolution (Grand Prix name or circuit + one season)
        wants_race = intent in RACE_LEVEL and (s.get("gp") or (s.get("circuit") and intent != "predict_podium" and single_year)
                                               or (s.get("circuit") and intent == "predict_podium"))
        if intent == "race_result" and not (s.get("gp") or s.get("circuit")):
            return self._ask_missing(intent, info, s, message, base, "gp", "Which race do you mean? Please give the Grand Prix "
                                     "name and the season, e.g. \"the 2019 German Grand Prix\".", numbers)
        if wants_race and s.get("race") is None:
            if not single_year:
                if intent == "predict_podium" and s.get("year_from") is None:
                    pass                                    # prediction without a season: manual view with defaults
                else:
                    what = self.E.label("circuit", s["circuit"]) if not s.get("gp") else s["gp"]
                    return self._ask_missing(intent, info, s, message, base, "year_from",
                                             f"Which season of the {what} do you mean?", numbers)
            else:
                races = self.E.find_races(gp_name=s.get("gp"), circuit_id=None if s.get("gp") else s.get("circuit"), year=s["year_from"])
                if len(races) == 1:
                    s["race"] = races[0]["id"]
                elif len(races) > 1:
                    cands = [r["id"] for r in races]
                    self.pending = {"type": "race_choice", "candidates": cands, "intent": intent, "slots": s,
                                    "message": message, "ex_numbers": numbers}
                    opts = "; ".join(f"{i + 1}. {self.E.label('race', c)}" for i, c in enumerate(cands))
                    return {**base, "type": "clarify", "intent": intent, "intent_info": info, "slots": s,
                            "reply": f"There were {len(cands)} races there that season. Which one? {opts}"}
                else:
                    s["race"] = -1                            # no such race in the graph -> templates return no rows

        # required slots
        for req in REQUIRED.get(intent, []):
            opts = req.split("|")
            present = any((s.get("year_from") is not None) if o == "season" else (s.get(o) is not None) for o in opts)
            if not present:
                q = {"driver": "Which driver do you mean?", "driver2": "Which driver should I compare with?",
                     "constructor": "Which team (constructor) do you mean?", "circuit": "Which circuit do you mean?",
                     "season": "Which season do you mean?", "race": "Which race (Grand Prix and season) do you mean?",
                     "race|driver|season": "Which race, driver or season should I look at?",
                     "driver|season": "Which seasons should I compare (e.g. between 2020 and 2021), or which driver's teams?"}[req]
                slot = opts[0] if opts[0] != "season" else "year_from"
                return self._ask_missing(intent, info, s, message, base, slot, q, numbers)
        if intent == "head_to_head" and s.get("driver") == s.get("driver2"):
            return self._ask_missing(intent, info, {**s, "driver2": None}, message, base, "driver2",
                                     "Which other driver should I compare with?", numbers)

        # update the cache with the slots this answer used (out-of-scope turns never reach here)
        self.cache = {"intent": intent, **{k: s.get(k) for k in SLOT_KEYS}}

        if intent == "predict_podium":
            return {**base, "type": "predict", "intent": intent, "intent_info": info, "slots": s,
                    "entities": self.entity_labels(s), "entities_text": self.entities_text(s),
                    "prefill": {"driver_id": s.get("driver"), "race_id": s.get("race") if s.get("race", -1) != -1 else None,
                                "gp": s.get("gp"), "circuit_id": s.get("circuit"), "year": s.get("year_from"), **numbers},
                    "reply": "Opening the prediction view with the details from your message."}

        params = self.build_params(intent, s, message)
        runs = []
        graph = {"nodes": [], "edges": []}
        for name in select_templates(intent, params):
            t = T[name]
            p = {k: params.get(k) for k in t["params"]}
            rows, g = db.run(t["cypher"], p)
            runs.append({"name": name, "cypher": t["cypher"], "params": p, "rows": rows, "scope": t["scope"],
                         "graph": g, "description": t["description"]})
            if g:
                known = {n["id"] for n in graph["nodes"]}
                graph["nodes"] += [n for n in g["nodes"] if n["id"] not in known]
                graph["edges"] += g["edges"]
        turn = {**base, "intent": intent, "intent_info": info, "slots": s, "params": params, "templates": runs,
                "graph": graph if graph["nodes"] else None, "entities": self.entity_labels(s), "entities_text": self.entities_text(s)}
        if all(rows_empty(r["rows"]) for r in runs):
            turn["type"] = "no_data"
            turn["reply"] = ("The knowledge graph has no data for that question (" + self.entities_text(s) +
                             "). It covers championship races from 1950 to 2024; qualifying from 1994 and pit stops from 2011.")
        else:
            turn["type"] = "answer"
        return turn

    def build_params(self, intent, s, message):
        yf = s.get("year_from") if s.get("year_from") is not None else FIRST_SEASON
        yt = s.get("year_to") if s.get("year_to") is not None else LAST_SEASON
        two = s.get("year_from") is not None and s.get("year_to") is not None and s["year_from"] != s["year_to"]
        if intent == "team_changes" and s.get("driver") is None and not two and s.get("year_from") is not None:
            yf, yt = s["year_from"] - 1, s["year_from"]             # "who changed teams in 2021" = 2020 -> 2021
            two = True
        top_default = {"race_result": 3, "qualifying": 3, "season_standings": 5}.get(intent, 3)
        return {"driver_id": s.get("driver"), "driver2_id": s.get("driver2"), "constructor_id": s.get("constructor"),
                "circuit_id": s.get("circuit") if not s.get("race") else s.get("circuit"),
                "race_id": s.get("race"), "year_from": yf, "year_to": yt, "top_n": s.get("top_n") or top_default,
                "teammates_only": bool(re.search(r"\bteam-?mates?\b", message.lower())),
                "mechanical_statuses": MECHANICAL_STATUSES,
                "two_seasons": bool(two and intent == "team_changes" and (s.get("driver") is None or re.search(r"\bbetween\b|\bfrom\b", message.lower())))}

    # ------------------------------------------------------------------ display helpers
    def entity_labels(self, s):
        out = {}
        for k, kind in [("driver", "driver"), ("driver2", "driver"), ("constructor", "constructor"), ("circuit", "circuit")]:
            if s.get(k) is not None:
                out[k] = f"{self.E.label(kind, s[k])} (id {s[k]})"
        if s.get("gp"):
            out["grand_prix"] = s["gp"]
        if s.get("race") not in (None, -1):
            out["race"] = f"{self.E.label('race', s['race'])} (raceId {s['race']})"
        elif s.get("race") == -1:
            out["race"] = "not found in the graph"
        if s.get("year_from") is not None:
            out["seasons"] = f"{s['year_from']}" if s["year_from"] == s["year_to"] else f"{s['year_from']}-{s['year_to']}"
        if s.get("top_n"):
            out["top_n"] = s["top_n"]
        return out

    def entities_text(self, s):
        lab = self.entity_labels(s)
        return "; ".join(f"{k} = {v}" for k, v in lab.items()) or "none"

    def cache_view(self):
        c = self.cache
        view = {"intent": c["intent"]}
        view.update(self.entity_labels(c))
        return view

    # ------------------------------------------------------------------ logging
    def _finish(self, turn, t0):
        turn["retrieval_latency_s"] = round(time.time() - t0, 3)
        turn["cache_after"] = copy.deepcopy(self.cache)
        turn["pending"] = self.pending is not None
        self.turns.append(turn)
        return turn


def log_turn(turn, answers=None, prompts=None, path=None):
    """Append one turn to logs/turns.jsonl: message, intent, entities, template, Cypher, results, prompt, answers,
    model, latency and token counts."""
    path = path or f"{LOG_DIR}/turns.jsonl"
    rec = {"time": _dt.datetime.now().isoformat(timespec="seconds"), "message": turn.get("message"), "type": turn.get("type"),
           "intent": turn.get("intent"), "intent_info": turn.get("intent_info"), "entities": turn.get("entities"),
           "cache_after": turn.get("cache_after"),
           "templates": [{"name": t["name"], "cypher": t["cypher"],
                          "params": {k: v for k, v in t["params"].items() if k != "mechanical_statuses"},
                          "results": t["rows"]} for t in turn.get("templates", [])],
           "prompt": prompts, "answers": answers, "reply": turn.get("reply"),
           "retrieval_latency_s": turn.get("retrieval_latency_s")}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
