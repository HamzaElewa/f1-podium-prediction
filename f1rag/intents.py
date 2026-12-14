"""Intent classification: a rule-based classifier and a neural (embedding-similarity) classifier on the same labels.

Labels: the 11 question types of Section 2 plus the podium-prediction intent and the out-of-scope intent.

Both classifiers may answer None ("no intent named"). The session layer then treats the message as a follow-up
(keeps the cached intent) when there is a cached intent, otherwise it asks the user to rephrase.
Out of scope is never decided by embedding similarity alone: it needs the domain check (no F1 entity / F1 word) or an
explicit unanswerable-topic pattern.
"""
import hashlib
import json
import os
import re

import numpy as np

from .config import CACHE_DIR, EMBED_MODEL

INTENTS = ["driver_performance", "constructor_performance", "head_to_head", "race_result", "circuit_info", "qualifying",
           "grid_gains", "pit_stops", "season_standings", "team_changes", "driver_profile", "predict_podium", "out_of_scope"]

INTENT_DESCRIPTIONS = {
    "driver_performance": "A driver's points, wins, podiums, average finish or results, optionally per season, circuit or team.",
    "constructor_performance": "A team's points, wins, podiums or reliability (finish rate, mechanical retirements) over a period.",
    "head_to_head": "Two drivers compared in the races they shared (who finished ahead, points), e.g. as teammates.",
    "race_result": "The winner, podium, top-N or one driver's finishing position in a specific race.",
    "circuit_info": "Where a circuit is, how many races it hosted, its most successful drivers, recent winners.",
    "qualifying": "Pole positions, qualifying order, Q3 appearances.",
    "grid_gains": "Places gained or lost between the starting grid and the finish.",
    "pit_stops": "Fastest pit stops, number of stops, stop durations.",
    "season_standings": "Championship points leader / standings, number of races, drivers or teams in a season.",
    "team_changes": "Drivers who changed teams between seasons, or the teams a driver raced for.",
    "driver_profile": "Personal facts about a driver: nationality, birth date, code, number, debut and last race.",
    "predict_podium": "Predict whether a driver will finish on the podium in a race (uses the Milestone 1 model).",
    "out_of_scope": "Anything the knowledge graph cannot answer or that is not about Formula 1 results.",
}

# ----------------------------------------------------------------------------------------- rule-based
P = lambda s: re.compile(s, re.I)
PREDICT = P(r"\bpredict\w*|\bforecast\w*|\b(chance|chances|probability|odds|likelihood)\b.*\bpodium|\bpodium\b.*\b(chance|chances|probability|odds)\b|"
            r"\bwill\b.*\b(podium|finish (on|in) the (podium|top 3|top three))\b|\b(likely|expected) to (finish on the |get a |make the )?podium|"
            r"\bwhat are .* chances\b|\bpodium prediction\b|\bpodium model\b|\brun the (podium )?model\b|\bcan .* (make|reach|get) (the |a )?podium\b")
OOS = P(r"\b(weather|rain(ed|ing|fall)?|temperature|salary|salaries|earn(s|ed|ings)?|paid|net worth|contract|wife|girlfriend|married|"
        r"tyre|tire|compound|engine supplier|horsepower|top speed|ticket|tickets|stream|broadcast|tv channel|budget|cost cap|sponsor\w*|livery|"
        r"helmet|instagram|twitter|movie|netflix|drive to survive|favou?rite|goat|greatest of all time|opinion|recipe|capital of|stock price|"
        r"football|soccer|nba|basketball|tennis|cricket|bitcoin|crypto|poem|joke|lap record|fastest lap time|sprint race|sprint points|"
        r"fuel load|downforce|aerodynamic|wind tunnel|regulation changes?|rules? change|steward|penalty points|safety car|virtual safety|"
        r"engine (mode|map)|how fast is|speed trap|g-?force|crash test|fan|fans|merch\w*|tickets?|hotel|flight|mclaren 720s|road car)\b|"
        r"\bwho will win\b|\bgoing to win\b|\bwill win the\b|\bnext (season|year)\b|\bcode\b.*\b(python|java)\b")
F1_CUE = P(r"\b(f1|formula ?1|formula one|grand prix|gp|race|races|racing|raced|driver|drivers|team|teams|constructor\w*|circuit|track|"
           r"pole|poles|podium\w*|qualif\w*|pit ?stops?|pitstops?|grid|champion\w*|season|seasons|lap|laps|win|wins|won|victor\w*|"
           r"points|standings|teammates?|q3|dnf|retire\w*|reliab\w*)\b")
H2H = P(r"\b(vs\.?|versus|against|compared?|comparison|ahead|beat|beats|head[ -]to[ -]head|h2h|outscored?|out-?scored|better|more often|"
        r"teammates?|team-?mates?|edge|on top|finished in front|stronger)\b")
PIT = P(r"\bpit[ -]?stops?\b|\bpitstops?\b|\b(how many|number of|average number of|avg number of)\s+(pit\s+)?stops\b|\bstops per\b|\bpit crew\b|\bpit lane time\b|\bstops?\b.*\b(fastest|quickest|slowest|average|how many)\b|"
        r"\b(fastest|quickest|slowest)\b.*\bstops?\b|\bservice in the pits?\b|\bin the pits\b")
GRID = P(r"\b(gain(ed|s)?|made up|make up|makes up|climb(ed)?|recover(ed)?|lost|charge|moved up|improv(ed|ement))\b.*\b(places?|positions?|spots?)\b|"
         r"\b(places?|positions?)\b.*\b(gain(ed)?|made up|make up|climb(ed)?|lost)\b|\bcomeback drives?\b|\brecovery drives?\b|\bgrid (to|vs\.?|versus) finish\b|\bfrom the grid\b.*\b(finish|gain|places?)\b|"
         r"\bbiggest (climb|charge|recovery|comeback)\b|\bstarting (spot|slot|position) (to|versus|vs) (the )?(finish|result)\b")
QUALI = P(r"\bpoles?\b|\bpole[- ]?(position|sitter|man)s?\b|\bqualif\w*\b|\bq[123]\b|\bfront row\b|\bfastest in qualifying\b|\bstarted first\b|"
          r"\btop of the timesheets? in qualifying\b|\bsaturday\b")
TEAM_CHG = P(r"\b(change[sd]?|switch(e[sd])?|swap(ped)?|mov(ed|e)|transfer\w*|join(ed)?|left)\b.*\b(teams?|constructors?|outfits?|seats?)\b|"
             r"\bteams?\b.*\b(change[sd]?|switch\w*|swap\w*)\b|\bwhich (teams?|constructors?) did\b|\b(teams?|constructors?) .* (drove|raced|driven|driving) for\b|"
             r"\bwho did .* (drive|race) for\b|\bdrove for\b|\braced for\b|\bteam history\b|\bnew teams?\b|\bdifferent teams?\b")
PROFILE = P(r"\b(born|birth\w*|birthday|age|how old|nationality|national|where is .* from|which country is .* from|code|car number|permanent number|"
            r"racing number|number does|debut\w*|first (ever )?(race|grand prix|start)|last race|profile|who is|who was|tell me about|bio\w*)\b")
CIRCUIT = P(r"\b(where is|where's|located|location|which country|what country|which city|coordinates|latitude|longitude|"
            r"how many (races|grands? prix|times|editions)|hosted|held (at|in)|host(ed|s)?|been held|first (race|grand prix) (at|held)|"
            r"tell me about|info|facts|details|most (wins|successful|victories))\b")
STAND = P(r"\b(champion\w*|title|standings|table|leader|led the|topped|top scorer|most points|points leader|who scored the most|"
          r"how many (drivers|races|teams|constructors|rounds)|drivers (raced|competed|took part)|calendar|rounds?)\b")
RACE = P(r"\bwho won\b|\bwinner\b|\bwon the\b|\bpodium\b|\bpodium finishers?\b|\btop[ -]?(3|three|5|five|10|ten)\b|\bresults? (of|for|at)\b|"
         r"\bclassification\b|\bwhere did .* finish\b|\bfinish(ing)? position\b|\bfinished (first|second|third|1st|2nd|3rd)\b|\bfinish(ed)? in\b|"
         r"\bwho (came|finished) (first|second|third)\b|\bon the podium\b|\bstood on\b")
PERF = P(r"\b(points?|wins?|won|victor\w*|podiums?|rostrums?|top[- ](3|three)|average|avg|mean|finish\w*|results?|starts?|races?|"
         r"best|score[ds]?|scoring|career|perform\w*|how did|how good|record|first[- ]place|successful|success|triumph\w*|classified)\b")
RELIAB = P(r"\b(reliab\w*|dependab\w*|finish rate|retire\w*|dnfs?|did not finish|mechanical|failures?|broke down|breakdowns?|break down|"
           r"durable|bulletproof|fragile)\b")


FOLLOWUP = P(r"^\s*(and|what about|how about|what of|same (for|but|in)|and for|and in|ok,? and|now|also)\b")


def is_followup_shape(text, ex):
    """A message that only adds or swaps a slot: starts like a follow-up, or is a few words with an entity / season."""
    words = len(re.findall(r"\w+", text))
    return bool(FOLLOWUP.search(text)) or (words <= 4 and (ex.has_entities or bool(ex.years)))


def has_f1_cue(text, ex):
    return bool(ex.drivers or ex.constructors or ex.circuits or ex.gps) or bool(F1_CUE.search(text))


def rule_classify(text, ex):
    """Keyword / paraphrase patterns + which entity types are present. Returns an intent label or None."""
    t = text.lower()
    nd = len({tuple(m.ids) for m in ex.drivers})
    if PREDICT.search(t):
        return "predict_podium"
    if OOS.search(t):
        return "out_of_scope"
    if not has_f1_cue(t, ex):
        # a bare "And in 2020?" names no intent (follow-up); anything else with no F1 word or entity is out of scope
        return None if (is_followup_shape(text, ex) and ex.years) else "out_of_scope"
    if nd >= 2 and (H2H.search(t) or not (PIT.search(t) or QUALI.search(t) or TEAM_CHG.search(t))):
        return "head_to_head"
    if nd == 1 and re.search(r"\b(teammates?|team-?mates?)\b", t) and H2H.search(t):
        return "head_to_head"
    if PIT.search(t):
        return "pit_stops"
    if GRID.search(t):
        return "grid_gains"
    if QUALI.search(t):
        return "qualifying"
    if TEAM_CHG.search(t):
        return "team_changes"
    if ex.drivers and PROFILE.search(t) and not re.search(r"\b(wins?|points|podiums?)\b", t):
        return "driver_profile"
    race_ctx = bool(ex.gps) or (bool(ex.circuits) and len(ex.years) == 1)
    if RACE.search(t) and race_ctx and not ex.all_time and not re.search(r"\bhow many\b", t):
        return "race_result"
    if (ex.circuits or ex.gps) and not ex.drivers and not ex.constructors and CIRCUIT.search(t):
        return "circuit_info"
    if STAND.search(t) and not ex.drivers and not (ex.constructors and not re.search(r"\bchampion|title|standings\b", t)):
        return "season_standings"
    if ex.drivers and (PERF.search(t) or RELIAB.search(t)):
        return "driver_performance"
    if ex.constructors and (PERF.search(t) or RELIAB.search(t)):
        return "constructor_performance"
    if (ex.circuits or ex.gps) and re.search(r"\b(wins?|won|winners?|victor\w*|successful)\b", t) and not ex.drivers and not ex.constructors:
        return "circuit_info" if not race_ctx else "race_result"
    if re.search(r"\b(who won|winner|most points|most wins)\b", t) and ex.years and not (ex.drivers or ex.constructors):
        return "season_standings"
    if ex.drivers and re.search(r"\b(who is|who was|tell me about)\b", t):
        return "driver_profile"
    if ex.constructors and re.search(r"\b(who is|tell me about|how did|how was)\b", t):
        return "constructor_performance"
    return None


# ----------------------------------------------------------------------------------------- neural: embedding similarity
# Example phrasings used to BUILD the classifier (the labelled test set in eval/ is phrased differently).
EXAMPLES = {
    "driver_performance": [
        "How many points did Hamilton score in 2019?", "How many races has Alonso won in his career?",
        "How many podiums did Leclerc get in 2022?", "What is Verstappen's average finishing position at Monza?",
        "How many wins did Vettel have with Ferrari?", "What were Norris's results in 2023?",
        "How many times did Senna win at Monaco?", "Best finish of Hulkenberg in his career",
        "How many points did Russell get between 2019 and 2021?", "How did Piastri do in 2024?",
        "How many races did Bottas finish in the top three?", "Total career points of Kimi Raikkonen"],
    "constructor_performance": [
        "How reliable was Williams between 2014 and 2021?", "How many points did Ferrari score in 2022?",
        "How many races did McLaren win in the 1980s?", "What was Haas's finish rate in 2018?",
        "How many mechanical retirements did Red Bull have in 2015?", "How many podiums did Mercedes get in 2014?",
        "What was Aston Martin's best season for points?", "How did Sauber perform in 2020?",
        "How often did Renault cars retire between 2016 and 2019?", "Total wins for Lotus"],
    "head_to_head": [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?", "Hamilton vs Rosberg head to head",
        "Compare Verstappen and Perez in 2022", "Did Leclerc beat Sainz more often as teammates?",
        "Who scored more points, Alonso or Massa at Ferrari?", "Bottas versus Hamilton at Mercedes",
        "How many times did Vettel finish ahead of Webber?", "Russell against Hamilton in 2023"],
    "race_result": [
        "Who won the 2019 German Grand Prix?", "Who was on the podium at the 2021 Abu Dhabi Grand Prix?",
        "Where did Hamilton finish in the 2016 Malaysian Grand Prix?", "Top 5 of the 2020 Turkish Grand Prix",
        "Who finished second at Silverstone in 2022?", "Results of the 2008 Brazilian Grand Prix",
        "Who came third in the 2012 European Grand Prix?", "Winner of the Monaco Grand Prix 1996"],
    "circuit_info": [
        "Where is the Suzuka circuit?", "How many Grands Prix has Monza hosted?",
        "In which country is Interlagos?", "Who has the most wins at Silverstone?",
        "When was the first race held at Spa?", "Tell me about the Hungaroring",
        "Which city is the Albert Park circuit in?", "Recent winners at Zandvoort"],
    "qualifying": [
        "How many pole positions did Senna get?", "Who took pole at the 2021 Italian Grand Prix?",
        "How many Q3 appearances did Albon have in 2022?", "Who had the most poles in 2023?",
        "What was Leclerc's average qualifying position in 2019?", "Qualifying order of the 2018 Monaco Grand Prix",
        "How many front row starts did Massa get in qualifying in 2008?", "Who qualified fastest at Spa in 2020?"],
    "grid_gains": [
        "Which driver gained the most places from the grid at Monza in 2021?", "How many places did Perez make up in the 2020 Sakhir Grand Prix?",
        "Biggest climb from the grid in 2016", "On average how many positions does Alonso gain in a race?",
        "Who lost the most places at the 2019 German Grand Prix?", "Grid versus finish for Hamilton in 2021",
        "Best comeback drive of the 2022 season", "How many positions did Verstappen gain at Interlagos in 2016?"],
    "pit_stops": [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?", "How many pit stops did Hamilton make in 2021?",
        "Average number of stops per driver at the 2022 British Grand Prix", "Quickest pit stop of the 2019 season",
        "How long was Ricciardo's fastest pit stop?", "How many stops did Sainz make at the 2023 Singapore Grand Prix?",
        "Median pit stop time for Russell in 2022", "Slowest service in the pits at Monaco 2021"],
    "season_standings": [
        "Who led the championship in 2021?", "Who won the 2008 drivers' title?",
        "Top 5 in the 2012 standings", "How many drivers raced in 2019?",
        "Which team won the constructors' championship in 2016?", "How many races were held in 2020?",
        "Who scored the most points in 1998?", "Championship table for 2005"],
    "team_changes": [
        "Which drivers changed teams between 2020 and 2021?", "Which teams did Alonso drive for?",
        "Who switched teams before the 2019 season?", "Team history of Sergio Perez",
        "Who did Ricciardo race for in 2019?", "Which drivers moved to a new team in 2024?",
        "List the constructors Raikkonen drove for", "Did any driver swap seats between 2017 and 2018?"],
    "driver_profile": [
        "When was Lewis Hamilton born?", "What nationality is Valtteri Bottas?",
        "What is Lando Norris's car number?", "Who is Oscar Piastri?",
        "When did Kimi Antonelli make his debut?", "What is Verstappen's driver code?",
        "Tell me about Nico Hulkenberg", "What was Jenson Button's last race?"],
    "predict_podium": [
        "Predict Norris at the 2024 Miami Grand Prix", "Will Leclerc finish on the podium at Monza 2023 starting from P2?",
        "What are Hamilton's chances of a podium at Silverstone 2024?", "Podium probability for Russell from P5 at the 2023 Spanish Grand Prix",
        "Is Alonso likely to get a podium at the 2023 Bahrain Grand Prix if he qualified 5th?", "Run the podium model for Piastri at the 2024 Hungarian Grand Prix",
        "Forecast Sainz at Singapore 2023 from pole", "Can Gasly make the podium in Monaco 2023?"],
    "out_of_scope": [
        "What will the weather be like in Barcelona tomorrow?", "How much does Max Verstappen earn?",
        "What tyre compound did Hamilton use in Brazil?", "Who will win the 2026 championship?",
        "Write me a poem about cars", "What is the capital of Australia?", "Who is the best footballer in the world?",
        "What is the top speed of a Formula 1 car?", "How do I buy tickets for the Silverstone race?",
        "Explain the new 2026 engine regulations", "What is the lap record at Spa?", "How many sprint points did Norris score?"],
}


def mask_entities(text, ex):
    """Replace recognised entities by placeholders so that similarity reflects the question type, not the names."""
    t = text
    for m in ex.drivers:
        t = re.sub(re.escape(m.text), "<driver>", t, flags=re.I)
    for m in ex.constructors:
        t = re.sub(re.escape(m.text), "<team>", t, flags=re.I)
    for m in ex.circuits:
        t = re.sub(re.escape(m.text), "<circuit>", t, flags=re.I)
    for m in ex.gps:
        t = re.sub(re.escape(m.text) + r"\s*(grand prix|gp)?", "<race>", t, flags=re.I)
    t = re.sub(r"\b(19[5-9]\d|20[0-4]\d)\b", "<year>", t)
    return t


class EmbeddingClassifier:
    """Nearest-intent by cosine similarity over the example phrasings (embedded once, cached on disk).

    Score of an intent = mean of its two most similar examples. Decision rule:
      best < MIN_SCORE                -> None (ask to rephrase / follow-up)
      best - second_best < MARGIN     -> None (too close to call)
    MIN_SCORE and MARGIN were chosen by leave-one-out on the example phrasings (eval/eval_intents.py --tune), not on the test set.
    """
    MIN_SCORE = 0.73                  # eval/eval_intents.py --tune (leave-one-out on EXAMPLES, utility = correct - wrong)
    MARGIN = 0.016

    def __init__(self, extractor, model_name=EMBED_MODEL):
        from fastembed import TextEmbedding
        self.extractor = extractor
        self.model = TextEmbedding(model_name=model_name, cache_dir=os.path.join(CACHE_DIR, "fastembed"))
        self.labels, texts = [], []
        for intent, exs in EXAMPLES.items():
            for e in exs:
                self.labels.append(intent)
                texts.append(mask_entities(e, extractor.extract(e)))
        self.example_texts = texts
        key = hashlib.md5((model_name + json.dumps(texts)).encode()).hexdigest()[:12]
        path = os.path.join(CACHE_DIR, f"intent_examples_{key}.npy")
        if os.path.exists(path):
            self.E = np.load(path)
        else:
            self.E = self._embed(texts)
            np.save(path, self.E)
        self.labels = np.array(self.labels)

    def _embed(self, texts):
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def scores(self, text, ex=None, exclude_index=None):
        ex = ex or self.extractor.extract(text)
        q = self._embed([mask_entities(text, ex)])[0]
        sims = self.E @ q
        if exclude_index is not None:
            sims[exclude_index] = -1
        out = {}
        for intent in EXAMPLES:
            s = np.sort(sims[self.labels == intent])[::-1]
            out[intent] = float(s[:2].mean())
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def classify(self, text, ex=None, min_score=None, margin=None, exclude_index=None):
        ex = ex or self.extractor.extract(text)
        sc = self.scores(text, ex, exclude_index)
        (best, s1), (_, s2) = list(sc.items())[:2]
        min_score = self.MIN_SCORE if min_score is None else min_score
        margin = self.MARGIN if margin is None else margin
        info = {"scores": {k: round(v, 3) for k, v in list(sc.items())[:4]}, "best": best, "best_score": round(s1, 3),
                "margin": round(s1 - s2, 3)}
        in_domain = has_f1_cue(text, ex) or (is_followup_shape(text, ex) and bool(ex.years))
        if not in_domain:
            # out of scope is decided by the domain check (no F1 entity, no F1 word), never by similarity alone
            return "out_of_scope", {**info, "decision": "domain check: no F1 entity or F1 word"}
        if s1 < min_score or (s1 - s2) < margin:
            return None, {**info, "decision": "below minimum score or margin"}
        if best == "out_of_scope":
            # similarity says out of scope, but the message is about F1 -> do not refuse on similarity alone
            return None, {**info, "decision": "nearest is out_of_scope but the message is about F1"}
        return best, {**info, "decision": "nearest intent"}


class HybridClassifier:
    """Deployed classifier: rules first (precise on their patterns), embedding similarity for messages no rule covers."""

    def __init__(self, extractor, embedder=None):
        self.extractor = extractor
        self.embedder = embedder

    def classify(self, text, ex=None):
        ex = ex or self.extractor.extract(text)
        r = rule_classify(text, ex)
        if r is not None:
            return r, {"method": "rules"}
        if self.embedder is None:
            return None, {"method": "rules", "decision": "no rule matched"}
        e, info = self.embedder.classify(text, ex)
        return e, {"method": "embedding", **info}
