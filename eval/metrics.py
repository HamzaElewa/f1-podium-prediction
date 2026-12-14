"""Automatic answer checks shared by the evaluation scripts.

correctness  - every key value of the gold result's first row is stated in the answer
faithfulness - every number in the answer is supported by the context (results, question, entities)
causal flag  - the text uses causal language about model features ("caused", "led to", "because of" ...)
"""
import datetime as dt
import json
import re

NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?![\w])")
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


DASHES = re.compile("[‐‑‒–—―−]")      # non-breaking / en / em hyphens, minus
WORDS = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                                     "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                                     "eighteen", "nineteen", "twenty"])}
WORDS.update({"once": 1, "twice": 2, "single": 1})


def norm(text):
    return DASHES.sub("-", text or "").replace(" ", " ").replace(" ", " ")


def numbers_in(text):
    text = norm(text)
    out = []
    for m in NUM.findall(text or ""):
        m = m.replace(",", "").lstrip("+")
        try:
            out.append(float(m))
        except ValueError:
            pass
    # "1st", "2nd", "P3", "3rd" -> numbers too
    for m in re.findall(r"\b(\d+)(?:st|nd|rd|th)\b|\bP(\d+)\b", text or ""):
        out.append(float(m[0] or m[1]))
    return out


def context_numbers(obj):
    """All numbers in a nested structure (rows, strings), plus percentages of shares (0.831 -> 83.1)."""
    s = json.dumps(obj, ensure_ascii=False, default=str)
    nums = set()
    for x in numbers_in(s):
        nums.add(round(x, 3))
        if 0 < abs(x) <= 1:
            nums.add(round(x * 100, 1))
            nums.add(round(x * 100))
    # dates: allow the day and the year as separate numbers
    for d in re.findall(r"(\d{4})-(\d{2})-(\d{2})", s):
        nums |= {float(d[0]), float(int(d[1])), float(int(d[2]))}
    return nums


def supported(x, allowed, tol=0.051):
    return any(abs(x - a) <= tol for a in allowed)


def unsupported_numbers(answer, context_obj, allow_rounding=False):
    """Numbers in the answer that are not in the context. allow_rounding: a whole number within 0.5 of a context value
    counts as supported (the explanation prompt asks for rough amounts, e.g. "about +19 points" for +19.3)."""
    allowed = context_numbers(context_obj)
    out = []
    for x in numbers_in(answer):
        if supported(x, allowed) or (allow_rounding and float(x).is_integer() and supported(x, allowed, tol=0.5)):
            continue
        out.append(x)
    return out


def value_stated(value, answer):
    answer = norm(answer)
    a = answer.lower()
    if value is None:
        return True
    if isinstance(value, list):
        return any(value_stated(v, answer) for v in value[:1])
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        nums = numbers_in(answer)
        if any(abs(n - value) < 1e-6 for n in nums):
            return True
        if float(value).is_integer() and any(WORDS.get(w) == int(value) for w in re.findall(r"[a-z]+", a)):
            return True                                             # "one of his two races" states 1
        if 0 < abs(value) <= 1 and any(abs(n - value * 100) <= 0.51 for n in nums):   # 0.831 -> "83.1%"
            return True
        return False
    s = str(value)
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return s in a or (str(y) in a and MONTHS[mo - 1] in a and re.search(rf"\b{d}(st|nd|rd|th)?\b", a) is not None)
    try:
        f = float(s)
        return value_stated(f, answer)
    except ValueError:
        pass
    s = s.lower()
    if s in a:
        return True
    parts = s.split()
    return len(parts) > 1 and parts[-1] in a                      # surname is enough for a person


CAUSAL = re.compile(r"\b(caused?|causes|causing|led to|leads to|because (of )?(his|her|the|a)\b|due to|result(ed|s) in|"
                    r"made (him|her|them|it)|makes (him|her|them|it)|guarantee[sd]?|ensures?|ensured|will (finish|win|get)|"
                    r"responsible for|drives? the probability|is why)\b", re.I)
NEGATED = re.compile(r"\b(not|never|n't|no)\b[^.]{0,40}$", re.I)


def causal_flag(text):
    """True if the explanation uses causal language (ignoring negated uses like 'this does not mean X caused')."""
    for m in CAUSAL.finditer(text or ""):
        before = text[max(0, m.start() - 60):m.start()]
        if not NEGATED.search(before):
            return True
    return False


def today():
    return dt.date.today().isoformat()
