"""Entity extraction: drivers, constructors, circuits, races (Grand Prix name + year), seasons / year ranges,
and the pre-race numbers used by the prediction view (grid slot, qualifying position, field size).

The gazetteer (every name the assistant can recognise) is read from the knowledge graph itself, so the extractor
only ever produces ids that exist in the graph. Matching is done on accent-free lower-case text
("Perez" matches "Pérez"), longest phrase first, so "Michael Schumacher" wins over "Schumacher".

Ambiguity rule (documented in the README): a surname that matches several drivers is first narrowed to the drivers
who raced in the season(s) named in the message. If several remain, the assistant asks the user, unless one
candidate is overwhelmingly dominant (at least 5x the race entries of every other candidate and at least 50 entries,
e.g. "Hamilton" -> Lewis Hamilton, 356 entries, vs Duncan Hamilton, 5). "Schumacher" (Michael 308 / Ralf 182 /
Mick 44) and "Verstappen" (Max 209 / Jos 107) are always asked unless a season decides.
"""
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field

from . import db
from .config import CACHE_DIR, FIRST_SEASON, LAST_SEASON

GAZ_PATH = os.path.join(CACHE_DIR, "gazetteer.json")


def normalize(text):
    t = unicodedata.normalize("NFKD", text)
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    t = t.replace("&", " and ")
    t = re.sub(r"[’'`´]s\b", "", t)            # possessive: hamilton's -> hamilton
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# Words that are also driver surnames: only treated as a driver when written with a capital letter.
COMMON_WORDS = {
    "will", "hill", "brown", "green", "white", "black", "young", "long", "short", "rose", "bell", "hunt", "miles", "may",
    "rich", "read", "ward", "wood", "stone", "field", "lane", "moss", "gay", "love", "fry", "page", "ball", "pace",
    "england", "france", "german", "mass", "force", "rush", "grand", "prix", "race", "point", "points", "most", "best",
    "fast", "faster", "fastest", "team", "teams", "first", "last", "won", "win", "wins", "pole", "poles", "top", "rank",
    "hall", "west", "south", "north", "east", "king", "parker", "baker", "hunter", "taylor", "walker", "turner",
    "marsh", "cross", "crawford", "fisher", "gardner", "giant", "brand", "sharp", "nice", "grace", "noble", "price",
    "post", "keen", "reed", "watson", "jones", "allen", "bond", "lee", "law", "ford", "bus", "grid", "pit", "stop",
    "stops", "lap", "laps", "season", "seasons", "car", "cars", "driver", "drivers", "start", "starts", "and", "or",
    "the", "who", "how", "what", "many", "much", "more", "less", "did", "does", "was", "were", "about", "with",
    "between", "before", "after", "since", "from", "average", "career", "ahead", "behind", "beat", "finish",
    "finished", "finishes", "gained", "places", "place", "lost", "him", "his", "her", "she", "they", "them",
    "their", "that", "this", "these", "those", "same", "there", "then", "time", "times", "age", "old", "new",
    "number", "code", "born", "where", "when", "which", "rate", "record", "held", "predict", "prediction",
    "chance", "chances", "podium", "podiums", "qualifying", "qualified", "championship", "leader", "leading",
    "reliable", "reliability", "teammate", "teammates", "change", "changed", "changes", "history", "profile",
    "location", "circuit", "track", "tell", "me", "us", "show", "give", "list", "name", "names", "won", "winner",
    "at", "in", "on", "for", "to", "of", "by", "a", "an", "is", "are", "be", "do", "it", "its", "as", "vs",
    "versus", "compare", "compared", "comparison", "against", "over", "under", "per", "each", "every", "all",
    "home", "away", "racing", "bull", "red", "aston", "martin", "alpine", "haas", "williams", "mclaren",
    "ferrari", "mercedes", "renault", "sauber", "lotus", "brabham", "tyrrell", "ligier", "march", "arrows",
    "minardi", "jordan", "stewart", "jaguar", "toyota", "honda", "bmw", "super", "spa", "monza", "imola",
    "monaco", "baku", "miami", "austin", "fuji", "estoril", "jerez", "suzuka", "sepang", "magny", "cours",
    "detroit", "dallas", "phoenix", "long", "beach", "watkins", "glen", "mosport", "kyalami", "zolder",
    "dijon", "anderstorp", "zeltweg", "brands", "hatch", "aintree", "pedralbes", "bremgarten", "avus",
    "reims", "rouen", "essarts", "clermont", "ferrand", "boavista", "monsanto", "ain", "diab", "riverside",
    "sebring", "indianapolis", "montjuic", "jarama", "nivelles", "zandvoort", "yas", "marina",
    "abu", "dhabi", "sakhir", "jeddah", "lusail", "losail", "vegas", "las", "mexico", "city", "sao", "paulo",
    "silverstone", "hungaroring", "catalunya", "barcelona", "melbourne", "montreal", "singapore", "shanghai",
    "sochi", "istanbul", "portimao", "mugello", "nurburgring", "hockenheim", "hockenheimring", "spielberg",
    "interlagos", "valencia", "yeongam", "buddh", "korea", "india", "ricard", "paul", "le", "castellet",
    "bahrain", "qatar", "saudi", "china", "japan", "brazil", "canada", "australia", "austria", "hungary",
    "belgium", "netherlands", "spain", "italy", "germany", "britain", "russia", "turkey", "portugal",
    "malaysia", "azerbaijan", "usa", "america", "american", "british", "italian", "french", "spanish",
}

# Hand-written aliases (all lower case, accent-free). Values are graph refs (driverRef / constructorRef / circuitRef).
DRIVER_NICKNAMES = {"checo": "perez", "kimi": "raikkonen", "schumi": "michael_schumacher", "lewis": "hamilton",
                    "nando": "alonso", "seb vettel": "vettel", "danny ric": "ricciardo", "kmag": "kevin_magnussen"}
CONSTRUCTOR_ALIASES = {
    "redbull": "red_bull", "red bull racing": "red_bull", "rbr": "red_bull", "red bull": "red_bull",
    "mercedes amg": "mercedes", "merc": "mercedes", "amg": "mercedes", "mercedes benz": "mercedes", "silver arrows": "mercedes",
    "scuderia ferrari": "ferrari", "the scuderia": "ferrari", "prancing horse": "ferrari",
    "mclaren mercedes": "mclaren", "papaya": "mclaren", "williams racing": "williams",
    "alpha tauri": "alphatauri", "alphatauri": "alphatauri", "racing bulls": "rb", "visa cash app rb": "rb", "vcarb": "rb",
    "toro rosso": "toro_rosso", "tororosso": "toro_rosso", "str": "toro_rosso",
    "kick sauber": "sauber", "stake": "sauber", "alfa": "alfa", "alfa romeo": "alfa",
    "aston": "aston_martin", "astonmartin": "aston_martin", "racing point": "racing_point", "racingpoint": "racing_point",
    "force india": "force_india", "forceindia": "force_india", "haas f1": "haas", "haas f1 team": "haas",
    "alpine f1": "alpine", "alpine f1 team": "alpine", "lotus f1": "lotus_f1", "team lotus": "lotus",
}
CIRCUIT_ALIASES = {
    "cota": "americas", "circuit of the americas": "americas", "austin": "americas", "interlagos": "interlagos",
    "sao paulo": "interlagos", "spa francorchamps": "spa", "spa": "spa", "monte carlo": "monaco", "monaco": "monaco",
    "montreal": "villeneuve", "gilles villeneuve": "villeneuve", "albert park": "albert_park", "melbourne": "albert_park",
    "yas marina": "yas_marina", "abu dhabi": "yas_marina", "marina bay": "marina_bay", "singapore": "marina_bay",
    "red bull ring": "red_bull_ring", "spielberg": "red_bull_ring", "osterreichring": "red_bull_ring",
    "hockenheim": "hockenheimring", "nurburgring": "nurburgring", "paul ricard": "ricard", "le castellet": "ricard",
    "imola": "imola", "enzo e dino ferrari": "imola", "suzuka": "suzuka", "monza": "monza", "silverstone": "silverstone",
    "hungaroring": "hungaroring", "budapest": "hungaroring", "zandvoort": "zandvoort", "catalunya": "catalunya",
    "barcelona": "catalunya", "sakhir": "bahrain", "bahrain international circuit": "bahrain", "jeddah": "jeddah",
    "losail": "losail", "lusail": "losail", "baku": "baku", "miami": "miami", "las vegas strip": "vegas",
    "shanghai": "shanghai", "sepang": "sepang", "sochi": "sochi", "istanbul park": "istanbul", "portimao": "portimao",
    "algarve": "portimao", "mugello": "mugello", "mexico city": "rodriguez", "hermanos rodriguez": "rodriguez",
    "estoril": "estoril", "kyalami": "kyalami", "magny cours": "magny_cours", "indianapolis": "indianapolis",
}
# Country / city words -> Grand Prix name (so "Brazil GP" finds "Brazilian Grand Prix").
GP_ALIASES = {
    "brazil": "Brazilian Grand Prix", "italy": "Italian Grand Prix", "britain": "British Grand Prix", "uk": "British Grand Prix",
    "england": "British Grand Prix", "silverstone": "British Grand Prix", "germany": "German Grand Prix", "japan": "Japanese Grand Prix",
    "spain": "Spanish Grand Prix", "mexico": "Mexican Grand Prix", "austria": "Austrian Grand Prix", "hungary": "Hungarian Grand Prix",
    "belgium": "Belgian Grand Prix", "spa": "Belgian Grand Prix", "australia": "Australian Grand Prix", "canada": "Canadian Grand Prix",
    "france": "French Grand Prix", "holland": "Dutch Grand Prix", "netherlands": "Dutch Grand Prix", "usa": "United States Grand Prix",
    "us": "United States Grand Prix", "united states": "United States Grand Prix", "american": "United States Grand Prix",
    "austin": "United States Grand Prix", "cota": "United States Grand Prix", "china": "Chinese Grand Prix", "russia": "Russian Grand Prix",
    "saudi": "Saudi Arabian Grand Prix", "saudi arabia": "Saudi Arabian Grand Prix", "jeddah": "Saudi Arabian Grand Prix",
    "azerbaijan": "Azerbaijan Grand Prix", "baku": "Azerbaijan Grand Prix", "turkey": "Turkish Grand Prix", "portugal": "Portuguese Grand Prix",
    "malaysia": "Malaysian Grand Prix", "korea": "Korean Grand Prix", "india": "Indian Grand Prix", "imola": "Emilia Romagna Grand Prix",
    "monza": "Italian Grand Prix", "suzuka": "Japanese Grand Prix", "interlagos": "Brazilian Grand Prix", "montreal": "Canadian Grand Prix",
    "melbourne": "Australian Grand Prix", "sakhir": "Bahrain Grand Prix", "yas marina": "Abu Dhabi Grand Prix", "vegas": "Las Vegas Grand Prix",
    "sao paulo": "São Paulo Grand Prix", "brazilian": "Brazilian Grand Prix", "lusail": "Qatar Grand Prix", "losail": "Qatar Grand Prix",
}

WORD_NUM = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                                         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                                         "eighteen", "nineteen", "twenty"])}
ORDINALS = {w: i + 1 for i, w in enumerate(["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
                                             "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
                                             "seventeenth", "eighteenth", "nineteenth", "twentieth"])}


# ------------------------------------------------------------------------------------------- gazetteer
def build_gazetteer(force=False):
    if os.path.exists(GAZ_PATH) and not force:
        with open(GAZ_PATH, encoding="utf-8") as f:
            return json.load(f)
    drivers, _ = db.run("""
        MATCH (d:Driver)
        OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)
        RETURN d.driverId AS id, d.driverRef AS ref, d.forename AS forename, d.surname AS surname, d.code AS code,
               d.nationality AS nationality, count(res) AS entries, min(race.year) AS first_year, max(race.year) AS last_year""")
    constructors, _ = db.run("""
        MATCH (c:Constructor)
        OPTIONAL MATCH (c)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)
        RETURN c.constructorId AS id, c.constructorRef AS ref, c.constructor_name AS name, count(res) AS entries,
               min(race.year) AS first_year, max(race.year) AS last_year""")
    circuits, _ = db.run("""
        MATCH (c:Circuit)
        OPTIONAL MATCH (race:Race)-[:AT_CIRCUIT]->(c)
        RETURN c.circuitId AS id, c.circuitRef AS ref, c.circuit_name AS name, c.circuit_loc AS location,
               c.circuit_country AS country, count(race) AS races, min(race.year) AS first_year, max(race.year) AS last_year""")
    races, _ = db.run("""
        MATCH (race:Race)-[:AT_CIRCUIT]->(c:Circuit)
        RETURN race.raceId AS id, race.name AS name, race.year AS year, race.round AS round, race.date AS date, c.circuitId AS circuit_id""")
    gaz = {"drivers": drivers, "constructors": constructors, "circuits": circuits, "races": races}
    with open(GAZ_PATH, "w", encoding="utf-8") as f:
        json.dump(gaz, f)
    return gaz


@dataclass
class Match:
    kind: str                # driver | constructor | circuit | gp
    text: str                # the words in the message
    ids: list                # candidate ids (one = resolved)
    start: int = 0
    exact: bool = True       # full-name / unique alias match


@dataclass
class Extraction:
    drivers: list = field(default_factory=list)          # list[Match]
    constructors: list = field(default_factory=list)
    circuits: list = field(default_factory=list)
    gps: list = field(default_factory=list)              # Grand Prix names
    year_from: int = None
    year_to: int = None
    years: list = field(default_factory=list)            # every season number mentioned, in order
    all_time: bool = False                               # "career", "ever", "all time"
    top_n: int = None
    grid: int = None
    quali: int = None
    field_size: int = None
    pit_lane: bool = False
    anaphora: bool = False                               # he / his / that team / there / then ...
    anaphora_kinds: tuple = ()                           # which slots the pronouns point at: person, team, place, time
    has_entities: bool = False


class EntityExtractor:
    def __init__(self, gaz=None):
        self.gaz = gaz or build_gazetteer()
        self.driver = {d["id"]: d for d in self.gaz["drivers"]}
        self.constructor = {c["id"]: c for c in self.gaz["constructors"]}
        self.circuit = {c["id"]: c for c in self.gaz["circuits"]}
        self.races = self.gaz["races"]
        self.race_by_id = {r["id"]: r for r in self.races}
        self.gp_names = sorted({r["name"] for r in self.races})
        self._build()

    # ---------------------------------------------------------------- alias index
    def _build(self):
        self.alias = {}                 # phrase -> list of (kind, id, exact)

        def add(phrase, kind, _id, exact):
            p = normalize(phrase)
            if not p:
                return
            lst = self.alias.setdefault(p, [])
            if (kind, _id, exact) not in lst:
                lst.append((kind, _id, exact))

        by_ref_d = {d["ref"]: d["id"] for d in self.gaz["drivers"]}
        for d in self.gaz["drivers"]:
            add(f"{d['forename']} {d['surname']}", "driver", d["id"], True)
            add(d["surname"], "driver", d["id"], False)
            if d["ref"] and "_" in d["ref"]:
                add(d["ref"].replace("_", " "), "driver", d["id"], True)
        for nick, ref in DRIVER_NICKNAMES.items():
            if ref in by_ref_d:
                add(nick, "driver", by_ref_d[ref], True)
            else:   # surname style ref ("perez") -> every driver whose ref is that
                for d in self.gaz["drivers"]:
                    if d["ref"] == ref:
                        add(nick, "driver", d["id"], True)
        self.code_index = {}
        for d in self.gaz["drivers"]:
            if d.get("code") and d["entries"] >= 20:
                self.code_index.setdefault(d["code"].upper(), []).append(d["id"])

        by_ref_c = {}
        for c in self.gaz["constructors"]:
            by_ref_c.setdefault(c["ref"], []).append(c["id"])
            add(c["name"], "constructor", c["id"], True)
            add(c["ref"].replace("_", " "), "constructor", c["id"], True)
            compact = normalize(c["name"]).replace(" ", "")
            add(compact, "constructor", c["id"], True)
            # "Lotus-Climax" -> also "lotus" (chassis part of a chassis-engine name), non-exact
            first = normalize(c["name"]).split(" ")[0]
            if "-" in c["name"] and first:
                add(first, "constructor", c["id"], False)
        for a, ref in CONSTRUCTOR_ALIASES.items():
            for cid in by_ref_c.get(ref, []):
                add(a, "constructor", cid, True)

        by_ref_ci = {c["ref"]: c["id"] for c in self.gaz["circuits"]}
        for c in self.gaz["circuits"]:
            add(c["name"], "circuit", c["id"], True)
            add(c["ref"].replace("_", " "), "circuit", c["id"], False)
            if c.get("location"):
                add(c["location"], "circuit", c["id"], False)
            short = re.sub(r"\b(circuit|international|autodromo|autódromo|nazionale|internacional|de|del|di|park|speedway|raceway|street|grand prix)\b",
                           " ", normalize(c["name"]))
            if short.strip() and len(short.strip()) > 3:
                add(short, "circuit", c["id"], False)
        for a, ref in CIRCUIT_ALIASES.items():
            if ref in by_ref_ci:
                add(a, "circuit", by_ref_ci[ref], True)

        # Grand Prix: "british grand prix" / "british gp" / "british" (+ "grand prix"), plus country aliases
        self.gp_index = {}
        for name in self.gp_names:
            n = normalize(name)
            stem = re.sub(r"\s*grand prix$", "", n).strip()
            self.gp_index[n] = name
            if stem:
                self.gp_index[stem] = name
                self.gp_index[stem + " gp"] = name
        for a, name in GP_ALIASES.items():
            if name in self.gp_names:
                self.gp_index.setdefault(normalize(a), name)
        self.max_alias_len = max(len(p.split()) for p in self.alias)

    # ---------------------------------------------------------------- years
    def _years(self, text, ex):
        t = text.lower()
        yr = r"(19[5-9]\d|20[0-4]\d)"
        m = re.search(rf"(?:between|from)\s+{yr}\s+(?:and|to|until|-|–)\s+{yr}", t) or \
            re.search(rf"\b{yr}\s*(?:-|–|to|until|through)\s*{yr}\b", t)
        decade = re.search(r"\b(19[5-9]0|20[0-4]0)'?s\b", t)
        all_years = [int(y) for y in re.findall(rf"\b{yr}\b", t)]
        ex.years = all_years
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            ex.year_from, ex.year_to = min(a, b), max(a, b)
        elif decade:
            ex.year_from, ex.year_to = int(decade.group(1)), int(decade.group(1)) + 9
        else:
            b = re.search(rf"\b(?:before|prior to|until|up to|through|by)\s+(?:the\s+)?(?:end of\s+)?(?:the\s+)?{yr}", t)
            a = re.search(rf"\b(?:after|since|from)\s+(?:the\s+)?{yr}", t)
            if b and a:
                ex.year_from, ex.year_to = int(a.group(1)) + (0 if "since" in a.group(0) or "from" in a.group(0) else 1), int(b.group(1)) - (1 if "before" in b.group(0) or "prior" in b.group(0) else 0)
            elif b:
                y = int(b.group(1))
                ex.year_from, ex.year_to = FIRST_SEASON, y - 1 if ("before" in b.group(0) or "prior" in b.group(0)) else y
            elif a:
                y = int(a.group(1))
                ex.year_from, ex.year_to = (y if ("since" in a.group(0) or "from" in a.group(0)) else y + 1), LAST_SEASON
            elif len(all_years) == 1:
                ex.year_from = ex.year_to = all_years[0]
            elif len(all_years) >= 2:
                ex.year_from, ex.year_to = min(all_years), max(all_years)
        if re.search(r"\b(career|all[- ]time|ever|in history|whole history|of all time|overall)\b", t):
            ex.all_time = True
        # a season not covered by the data (e.g. 2025, 2026) is kept as asked, so the query honestly returns no data
        fut = re.findall(r"\b(20[2-9]\d)\b", t)
        for y in fut:
            y = int(y)
            if y > LAST_SEASON and y not in ex.years:
                ex.years.append(y)
                if ex.year_from is None:
                    ex.year_from = ex.year_to = y

    # ---------------------------------------------------------------- numbers for prediction / top-n
    def _numbers(self, text, ex):
        t = text.lower()

        def num(s):
            s = s.strip()
            if s.isdigit():
                return int(s)
            return WORD_NUM.get(s) or ORDINALS.get(s)
        numw = r"(\d{1,2}|" + "|".join(list(WORD_NUM) + list(ORDINALS)) + r")(?:st|nd|rd|th)?"
        m = re.search(r"\btop[\s-]*" + numw, t)
        if m:
            ex.top_n = num(m.group(1))
        g = (re.search(r"\b(?:start(?:s|ing|ed)?|grid(?: position| slot)?|lin(?:es|ing) up)\s+(?:from\s+|in\s+|at\s+|on\s+)?(?:p|position\s*)?" + numw, t)
             or re.search(r"\bfrom\s+p(\d{1,2})\b", t) or re.search(r"\bp(\d{1,2})\s+on the grid\b", t)
             or re.search(r"\b" + numw + r"\s+on the grid\b", t))
        if g:
            ex.grid = num(g.group(1))
        if re.search(r"\b(?:start(?:s|ing)?|from)\s+(?:on\s+)?(?:the\s+)?pole\b", t):
            ex.grid = 1
        if re.search(r"\bpit[\s-]*lane start|start(?:s|ing)? from the pit", t):
            ex.pit_lane = True
            ex.grid = 0
        q = (re.search(r"\bqualif(?:ied|ying|ies)?\s+(?:in\s+|at\s+|as\s+)?(?:p|position\s*)?" + numw, t)
             or re.search(r"\bquali(?:fying)?\s+(?:position\s+)?p?(\d{1,2})\b", t))
        if q:
            ex.quali = num(q.group(1))
        if re.search(r"\b(?:qualified on|took|takes|on) pole\b", t):
            ex.quali = 1
        f = re.search(r"\b(\d{2})\s*(?:-|\s)?(?:car|cars|driver|drivers|starters)\b", t) or re.search(r"\bfield(?: size)? of\s+(\d{2})\b", t)
        if f:
            ex.field_size = int(f.group(1))

    # ---------------------------------------------------------------- main
    def extract(self, text):
        ex = Extraction()
        self._years(text, ex)
        self._numbers(text, ex)
        norm = normalize(text)
        # remove years so they never become name tokens
        tokens = [w for w in norm.split()]
        orig_tokens = re.findall(r"[A-Za-zÀ-ÿ0-9]+", unicodedata.normalize("NFC", text))
        cap = {normalize(w) for w in orig_tokens if w[:1].isupper()}
        used = [False] * len(tokens)

        # 1) Grand Prix names: "<stem> grand prix" / "<stem> gp"
        for i in range(len(tokens)):
            for n in range(4, 0, -1):
                if i + n > len(tokens):
                    continue
                stem = " ".join(tokens[i:i + n])
                nxt = tokens[i + n:i + n + 2]
                if nxt[:2] == ["grand", "prix"] or nxt[:1] == ["gp"]:
                    name = self.gp_index.get(stem)
                    if name and not any(used[i:i + n]):
                        ex.gps.append(Match("gp", stem, [name], i))
                        span = n + (2 if nxt[:2] == ["grand", "prix"] else 1)
                        for k in range(i, min(len(tokens), i + span)):
                            used[k] = True
                        break

        # 2) names, longest phrase first
        for n in range(self.max_alias_len, 0, -1):
            for i in range(len(tokens) - n + 1):
                if any(used[i:i + n]):
                    continue
                phrase = " ".join(tokens[i:i + n])
                if phrase.isdigit():
                    continue
                cands = self.alias.get(phrase)
                if not cands:
                    continue
                if n == 1 and phrase in COMMON_WORDS and phrase not in cap:
                    # common-word collision written in lower case: accept only if it is a constructor/circuit alias
                    cands = [c for c in cands if c[0] != "driver"]
                    if not cands:
                        continue
                kind = self._pick_kind(phrase, cands)
                exact_ids = [c[1] for c in cands if c[0] == kind and c[2]]
                ids = exact_ids or [c[1] for c in cands if c[0] == kind]   # an exact alias beats partial ones
                exact = bool(exact_ids) and len(set(ids)) == 1
                m = Match(kind, phrase, sorted(set(ids)), i, exact)
                getattr(ex, {"driver": "drivers", "constructor": "constructors", "circuit": "circuits"}[kind]).append(m)
                for k in range(i, i + n):
                    used[k] = True

        # 3) three-letter driver codes written in capitals (HAM, VER, LEC)
        for w in orig_tokens:
            if len(w) == 3 and w.isupper() and w in self.code_index and not any(m.text == w.lower() for m in ex.drivers):
                ex.drivers.append(Match("driver", w.lower(), self.code_index[w], 999, True))

        ex.drivers.sort(key=lambda m: m.start)
        ex.anaphora = bool(re.search(r"\b(he|his|him|she|her|they|their|them|that driver|the driver|that team|the team|"
                                     r"this team|same team|there|that race|that circuit|that season|then)\b", text.lower()))
        low = text.lower()
        kinds = []
        for kind, pat in [("person", r"\b(he|his|him|she|her|that driver|the driver)\b"),
                          ("team", r"\b(they|their|them|that team|the team|this team|same team)\b"),
                          ("place", r"\b(there|that race|that circuit|that track|the same race|that grand prix)\b"),
                          ("time", r"\b(then|that season|that year|same season|same year)\b")]:
            if re.search(pat, low):
                kinds.append(kind)
        ex.anaphora_kinds = tuple(kinds)
        ex.has_entities = bool(ex.drivers or ex.constructors or ex.circuits or ex.gps or ex.years)
        return ex

    def _pick_kind(self, phrase, cands):
        kinds = {c[0] for c in cands}
        if len(kinds) == 1:
            return kinds.pop()
        # a word that is both a constructor and a driver surname / circuit: the bigger record wins
        score = {}
        for kind, _id, exact in cands:
            if kind == "driver":
                s = self.driver[_id]["entries"]
            elif kind == "constructor":
                s = self.constructor[_id]["entries"]
            else:
                s = self.circuit[_id]["races"] * 20
            score[kind] = max(score.get(kind, 0), s)
        return max(score, key=score.get)

    # ---------------------------------------------------------------- resolution of ambiguous matches
    def resolve(self, match, kind, year_from=None, year_to=None):
        """Return (resolved_id or None, candidates list). Applies the season filter and the dominance rule."""
        ids = list(match.ids)
        if len(ids) == 1:
            return ids[0], ids
        table = {"driver": self.driver, "constructor": self.constructor, "circuit": self.circuit}[kind]
        if year_from is not None:
            yf, yt = year_from, (year_to or year_from)
            active = [i for i in ids if table[i].get("first_year") and table[i]["first_year"] <= yt and table[i]["last_year"] >= yf]
            if active:
                ids = active
        if len(ids) == 1:
            return ids[0], ids
        size = (lambda i: table[i].get("entries", 0)) if kind != "circuit" else (lambda i: table[i].get("races", 0))
        ids.sort(key=size, reverse=True)
        top, second = size(ids[0]), size(ids[1])
        if top >= 50 and top >= 5 * max(second, 1):
            return ids[0], ids
        return None, ids[:5]

    def label(self, kind, _id):
        if _id is None:
            return None
        if kind == "driver":
            d = self.driver[_id]
            return f"{d['forename']} {d['surname']}"
        if kind == "constructor":
            return self.constructor[_id]["name"]
        if kind == "circuit":
            return self.circuit[_id]["name"]
        if kind == "race":
            r = self.race_by_id[_id]
            return f"{r['year']} {r['name']}"
        return str(_id)

    def describe_candidate(self, kind, _id):
        if kind == "driver":
            d = self.driver[_id]
            return f"{d['forename']} {d['surname']} ({d['nationality']}, raced {d['first_year']}–{d['last_year']})"
        if kind == "constructor":
            c = self.constructor[_id]
            return f"{c['name']} ({c['first_year']}–{c['last_year']})"
        if kind == "circuit":
            c = self.circuit[_id]
            return f"{c['name']} ({c['location']}, {c['country']})"
        if kind == "race":
            return self.label("race", _id)
        return str(_id)

    def find_races(self, gp_name=None, circuit_id=None, year=None):
        out = [r for r in self.races
               if (gp_name is None or r["name"] == gp_name)
               and (circuit_id is None or r["circuit_id"] == circuit_id)
               and (year is None or r["year"] == year)]
        return sorted(out, key=lambda r: (r["year"], r["round"]))

    def circuit_of_gp(self, gp_name):
        rs = self.find_races(gp_name=gp_name)
        return rs[-1]["circuit_id"] if rs else None
