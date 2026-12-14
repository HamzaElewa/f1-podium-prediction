"""Podium prediction explainer.

Loads the saved Milestone 1 model (logistic regression pipeline + the validation threshold, exported once by
m1/export_model.py; the app never retrains), validates one feature row with the Milestone 1 input rules plus the form
ranges below, returns the probability and the class at the M1 threshold, and explains it live with the same SHAP
(PermutationExplainer, 100 background rows from the 2003-2019 training seasons, seed 42) and LIME (median-filled training
data, 5,000 samples, 10 features, seed 42) setup as Milestone 1.

Feature values for a real driver-race come from artifacts/feature_table.csv, which m1/export_model.py computed from the
Milestone 1 CSVs with the M1 leakage rules (standings before the race, form from strictly earlier races). Facts from the
knowledge graph that the explanation may quote are retrieved only from races strictly before the scored race date.
"""
import datetime as _dt
import functools
import os

import numpy as np
import pandas as pd

from .config import ARTIFACTS

# ------------------------------------------------------------------------------------------ feature dictionary
# kind: int / float / share (0-1).  lo, hi = accepted range in the form, justified from the data (see README):
# the observed range of the 1950-2024 feature table, widened only to round logical limits.
FEATURE_INFO = {
    "grid_pos": dict(label="Grid slot", unit="position", kind="int", lo=1, hi=34, group="grid",
                     help="Starting position on the grid (1 = pole). Use the pit-lane box for a pit-lane start. "
                          "Must not exceed the field size. Observed 1-34."),
    "field_size": dict(label="Cars in the race", unit="cars", kind="int", lo=10, hi=34, group="input",
                       help="Number of cars that started. Observed 10-34 (1950-2024); 20 in recent seasons."),
    "grid_pct": dict(label="Grid slot as a share of the field", unit="0 = pole, 1 = last", kind="share", lo=0, hi=1, group="grid",
                     help="Computed from grid slot and field size: (grid - 1) / (cars - 1)."),
    "quali_position": dict(label="Qualifying position", unit="position", kind="int", lo=1, hi=34, group="qualifying",
                           help="Classified qualifying position, before grid penalties. Recorded in the data from 1994; "
                                "tick 'not recorded' otherwise. At most field size + 10 (non-qualifiers)."),
    "quali_gap_pct": dict(label="Gap to fastest Q1 lap", unit="% slower", kind="float", lo=0.0, hi=20.0, group="qualifying",
                          help="How much slower the driver's best Q1 lap was than the fastest Q1 lap, in percent. "
                               "Milestone 1 set gaps over 20% to missing (a car that stopped), so 0-20 is accepted."),
    "grid_penalty": dict(label="Grid slots lost after qualifying", unit="slots", kind="int", lo=-9, hi=23, group="qualifying",
                         help="Computed: grid slot minus qualifying position (positive = penalty, negative = others' penalties)."),
    "drv_pts_share_before": dict(label="Driver's points vs championship leader", unit="share 0-1", kind="share", lo=0, hi=1,
                                 group="standings", help="Driver's points before this race divided by the leader's points (1 = leading). 0 at the season opener."),
    "drv_rank_before": dict(label="Driver's championship position before the race", unit="position", kind="int", lo=1, hi=110,
                            group="standings", help="Position in the drivers' standings after the previous race. Observed 1-109."),
    "drv_win_share_before": dict(label="Driver's share of this season's races won", unit="share 0-1", kind="share", lo=0, hi=1,
                                 group="standings", help="Wins so far this season / races so far this season."),
    "con_pts_share_before": dict(label="Team's points vs leading team", unit="share 0-1", kind="share", lo=0, hi=1,
                                 group="standings", help="Team's points before this race divided by the leading team's points."),
    "con_rank_before": dict(label="Team's championship position before the race", unit="position", kind="int", lo=1, hi=25,
                            group="standings", help="Position in the constructors' standings after the previous race. Observed 1-23."),
    "con_win_share_before": dict(label="Team's share of this season's races won", unit="share 0-1", kind="share", lo=0, hi=1,
                                 group="standings", help="Team wins so far this season / races so far this season."),
    "drv_podium_rate_last5": dict(label="Driver's podium rate, last 5 races", unit="share 0-1", kind="share", lo=0, hi=1,
                                  group="form", help="Share of the driver's previous 5 races finished in the top 3 (0.4 = 2 of 5)."),
    "drv_avg_finish_last5": dict(label="Driver's average finish, last 5 races", unit="0 = won, 1 = last", kind="share", lo=0, hi=1,
                                 group="form", help="Average finishing place in the previous 5 races as a share of the field "
                                                    "(0 = always won, 1 = always last)."),
    "con_podium_rate_last5": dict(label="Team's podium rate, last 5 races", unit="share 0-1", kind="share", lo=0, hi=1,
                                  group="form", help="Average share of the team's cars on the podium in its previous 5 races."),
    "con_avg_finish_last5": dict(label="Team's average finish, last 5 races", unit="0 = won, 1 = last", kind="share", lo=0, hi=1,
                                 group="form", help="Average finishing place of the team's cars in its previous 5 races, as a share of the field."),
    "con_mech_rate_last10": dict(label="Team's mechanical failure rate, last 10 races", unit="share 0-1", kind="share", lo=0, hi=1,
                                 group="form", help="Share of the team's cars that retired with a mechanical problem in its previous 10 races."),
    "driver_age": dict(label="Driver's age", unit="years", kind="float", lo=17.0, hi=56.0, group="context",
                       help="Age on race day. Observed 17.5-55.8 years."),
    "experience": dict(label="Previous Grand Prix starts", unit="races", kind="int", lo=0, hi=500, group="context",
                       help="Number of earlier championship races the driver started (0 on debut). Observed 0-404."),
}
FORM_INPUTS = ["grid_pos", "field_size", "quali_position", "quali_gap_pct", "drv_pts_share_before", "drv_rank_before",
               "drv_win_share_before", "con_pts_share_before", "con_rank_before", "con_win_share_before",
               "drv_podium_rate_last5", "drv_avg_finish_last5", "con_podium_rate_last5", "con_avg_finish_last5",
               "con_mech_rate_last10", "driver_age", "experience"]
QUALI = ["quali_position", "quali_gap_pct"]
DRIVER_FORM = ["drv_podium_rate_last5", "drv_avg_finish_last5"]


def label(f):
    return FEATURE_INFO[f]["label"]


# ------------------------------------------------------------------------------------------ artifacts
@functools.lru_cache(maxsize=1)
def bundle():
    import joblib
    return joblib.load(os.path.join(ARTIFACTS, "podium_model.joblib"))


@functools.lru_cache(maxsize=1)
def feature_table():
    ft = pd.read_csv(os.path.join(ARTIFACTS, "feature_table.csv"))
    ft["date"] = pd.to_datetime(ft["date"]).dt.date
    return ft


@functools.lru_cache(maxsize=1)
def global_shap():
    return pd.read_csv(os.path.join(ARTIFACTS, "global_shap.csv"))


@functools.lru_cache(maxsize=1)
def model_card():
    import json
    with open(os.path.join(ARTIFACTS, "model_card.json"), encoding="utf-8") as f:
        return json.load(f)


def features():
    return bundle()["features"]


# ------------------------------------------------------------------------------------------ validation (M1 rules)
class InvalidInput(ValueError):
    pass


def validate(values, quali_recorded=True, debutant=False, pit_lane=False):
    """values: dict of FORM_INPUTS (None = left blank). Returns (row DataFrame with the 18 model features, notes).
    Refuses missing or out-of-range values with a clear message (InvalidInput); no probability is returned then.
    Qualifying may be 'not recorded' (before 1994) and the driver's last-5 form is empty for a debutant: both are
    explicit choices, passed to the model as missing, as in Milestone 1 (the pipeline's median imputer + indicator)."""
    errors = []
    v = dict(values)
    skip = set()
    if not quali_recorded:
        skip |= set(QUALI)
    if debutant:
        skip |= set(DRIVER_FORM)
    if pit_lane:
        skip.add("grid_pos")                              # a pit-lane start has no grid slot; it becomes the last slot
    for f in FORM_INPUTS:
        if f in skip:
            continue
        x = v.get(f)
        info = FEATURE_INFO[f]
        if x is None or (isinstance(x, float) and np.isnan(x)) or x == "":
            errors.append(f"{info['label']} is missing.")
            continue
        try:
            x = float(x)
        except (TypeError, ValueError):
            errors.append(f"{info['label']} must be a number, got {x!r}.")
            continue
        if info["kind"] == "int" and x != int(x):
            errors.append(f"{info['label']} must be a whole number, got {x}.")
        if not info["lo"] <= x <= info["hi"]:
            errors.append(f"{info['label']} must be between {info['lo']} and {info['hi']} ({info['unit']}), got {x:g}.")
        v[f] = x
    if errors:
        raise InvalidInput(" ".join(errors))
    fs = v["field_size"]
    grid = fs if pit_lane else v["grid_pos"]             # M1 D7: a pit-lane start counts as the last grid slot
    if not 1 <= grid <= fs:
        raise InvalidInput(f"Grid slot must be between 1 and the number of cars ({fs:.0f}), got {grid:g}.")
    if quali_recorded and not 1 <= v["quali_position"] <= fs + 10:
        raise InvalidInput(f"Qualifying position {v['quali_position']:.0f} is not plausible for a field of {fs:.0f} cars "
                           f"(at most {fs + 10:.0f}).")
    if v.get("experience", 0) == 0 and not debutant:
        pass                                              # a debutant may still be entered with values; nothing to refuse
    row = {f: np.nan for f in features()}
    for f in FORM_INPUTS:
        if f in row and f not in skip:
            row[f] = v[f]
    row["grid_pos"] = grid
    row["grid_pct"] = (grid - 1) / (fs - 1)
    row["grid_penalty"] = grid - v["quali_position"] if quali_recorded else np.nan
    if quali_recorded and not FEATURE_INFO["grid_penalty"]["lo"] <= row["grid_penalty"] <= FEATURE_INFO["grid_penalty"]["hi"]:
        raise InvalidInput(f"Grid slot {grid:.0f} and qualifying position {v['quali_position']:.0f} imply {row['grid_penalty']:+.0f} "
                           "grid slots lost, outside the observed range -9 to +23.")
    notes = []
    if not quali_recorded:
        notes.append("Qualifying not recorded: the model fills it with its training median, as in Milestone 1.")
    if debutant:
        notes.append("Debutant: no previous races, so the driver's last-5 form is filled with the training median.")
    return pd.DataFrame([row])[features()], notes


# ------------------------------------------------------------------------------------------ prefill
def defaults():
    """Training medians: the gray defaults of the manual form."""
    r = bundle()["ranges"]
    d = {f: r[f]["median_train"] for f in FORM_INPUTS if f in r}
    d["field_size"] = 20
    return {k: (int(round(x)) if FEATURE_INFO[k]["kind"] == "int" else round(float(x), 3)) for k, x in d.items()}


def lookup(driver_id=None, race_id=None):
    """The feature-table row of one driver at one race (None if the pair is not in the Milestone 1 data)."""
    if driver_id is None or race_id is None:
        return None
    ft = feature_table()
    hit = ft[(ft.driverId == driver_id) & (ft.raceId == race_id)]
    return None if hit.empty else hit.iloc[0]


def prefill(p):
    """Form values from a chat request. p: {driver_id, race_id, grid, quali, field_size, pit_lane, ...}.
    Returns dict(values, source, quali_recorded, debutant, pit_lane, record (feature-table row or None))."""
    rec = lookup(p.get("driver_id"), p.get("race_id"))
    if rec is not None:
        vals = {f: (None if pd.isna(rec[f]) else float(rec[f])) for f in FORM_INPUTS}
        source = "Milestone 1 feature table (pre-race values for this driver and race)"
        quali = not pd.isna(rec["quali_position"])
        debut = pd.isna(rec["drv_podium_rate_last5"])
        pit = bool(rec["pit_lane_start"] == 1)
        if pit:
            vals["grid_pos"] = None
    else:
        vals = {k: float(x) for k, x in defaults().items()}
        source = "training medians (this driver-race is not in the data)"
        quali, debut, pit = True, False, False
    for k_in, k in [("grid", "grid_pos"), ("quali", "quali_position"), ("field_size", "field_size")]:
        if p.get(k_in) is not None:
            vals[k] = float(p[k_in])
            source += f"; {label(k).lower()} from your message"
            if k == "quali_position":
                quali = True
    if p.get("pit_lane"):
        pit = True
    for f in FORM_INPUTS:
        if vals.get(f) is not None and FEATURE_INFO[f]["kind"] == "int":
            vals[f] = int(round(vals[f]))
        elif vals.get(f) is not None:
            vals[f] = round(vals[f], 4)
    return {"values": vals, "source": source, "quali_recorded": quali, "debutant": debut, "pit_lane": pit, "record": rec}


# ------------------------------------------------------------------------------------------ predict + explain
def _predict_fn(data):
    return bundle()["pipeline"].predict_proba(pd.DataFrame(data, columns=features()))[:, 1]


def _predict_proba2(data):
    return bundle()["pipeline"].predict_proba(pd.DataFrame(data, columns=features()))


@functools.lru_cache(maxsize=1)
def _shap_explainer():
    import shap
    b = bundle()
    masker = shap.maskers.Independent(b["shap_background"], max_samples=b["shap_max_samples"])
    return shap.PermutationExplainer(_predict_fn, masker, seed=b["seed"])


@functools.lru_cache(maxsize=1)
def _lime_explainer():
    from lime.lime_tabular import LimeTabularExplainer
    b = bundle()
    return LimeTabularExplainer(np.asarray(b["lime_train"]), feature_names=features(), class_names=["no podium", "podium"],
                                mode="classification", discretize_continuous=True, random_state=b["seed"])


def predict(row):
    b = bundle()
    prob = float(b["pipeline"].predict_proba(row)[0, 1])
    return {"probability": prob, "podium": prob >= b["threshold"], "threshold": float(b["threshold"])}


def explain(row, lime=True):
    """Live SHAP (and LIME) for one row. Returns dict with the shap Explanation, a contribution table and LIME weights."""
    sv = _shap_explainer()(row.values, silent=True)[0]
    sv.feature_names = [label(f) for f in features()]
    contrib = pd.DataFrame({"feature": features(), "label": [label(f) for f in features()],
                            "value": row.iloc[0].values, "shap": sv.values})
    contrib["pp"] = contrib["shap"] * 100
    out = {"shap": sv, "base_value": float(sv.base_values), "contributions": contrib}
    if lime:
        filled = row.copy()
        med = pd.Series(bundle()["train_medians"])
        filled = filled.fillna(med)
        e = _lime_explainer().explain_instance(filled.values[0], _predict_proba2, num_features=10, num_samples=5000)
        out["lime"] = pd.DataFrame(e.as_list(), columns=["condition", "weight"])
        out["lime_score"] = float(e.score)
    return out


def top_contributions(contrib, n=4):
    c = contrib.sort_values("shap", ascending=False)
    pos = [r for r in c.to_dict("records") if r["shap"] > 0.0005][:n]
    neg = [r for r in c.sort_values("shap").to_dict("records") if r["shap"] < -0.0005][:n]
    return pos, neg


def fmt_value(f, x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "missing (filled with the training median)"
    info = FEATURE_INFO[f]
    if info["kind"] == "int":
        return f"{x:.0f}"
    if f == "quali_gap_pct":
        return f"{x:.2f}% slower than the fastest Q1 lap"
    if f == "driver_age":
        return f"{x:.1f} years"
    return f"{x:.3f}"


# ------------------------------------------------------------------------------------------ pre-race graph facts
def pre_race_facts(driver_id, race_id, constructor_id=None):
    """Facts from the knowledge graph restricted to races strictly before the scored race date."""
    from . import db
    from .templates import T, MECHANICAL_STATUSES
    if driver_id is None or race_id in (None, -1):
        return [], None
    rows, _ = db.run("MATCH (r:Race {raceId: $race_id})-[:AT_CIRCUIT]->(c:Circuit) RETURN r.date AS date, r.year AS year, "
                     "r.name AS race, c.circuitId AS circuit_id, c.circuit_name AS circuit", {"race_id": race_id})
    if not rows:
        return [], None
    info = rows[0]
    before = _dt.date.fromisoformat(str(info["date"]))
    if constructor_id is None:
        rec = lookup(driver_id, race_id)
        constructor_id = int(rec["constructorId"]) if rec is not None else None
    params = {"driver_id": driver_id, "circuit_id": info["circuit_id"], "constructor_id": constructor_id,
              "year": info["year"], "before_date": before, "mechanical_statuses": MECHANICAL_STATUSES}
    facts = []
    for name in ["pre_driver_circuit_record", "pre_driver_season_so_far", "pre_constructor_reliability"]:
        if name == "pre_constructor_reliability" and constructor_id is None:
            continue
        t = T[name]
        p = {k: params[k] for k in t["params"]}
        r, _ = db.run(t["cypher"], p)
        facts.append({"name": name, "cypher": t["cypher"], "params": {k: str(v) if k == "before_date" else v
                                                                       for k, v in p.items() if k != "mechanical_statuses"},
                      "rows": r, "scope": t["scope"]})
    return facts, info


# ------------------------------------------------------------------------------------------ explanation context
def explanation_context(who, pred, expl, facts, notes=(), version="e2"):
    """Everything the explanation prompt may use: feature values, top +/- local contributions, M1 global SHAP
    findings and pre-race graph facts. Nothing else.

    version "e1": the first explanation context (the "before" run).
    version "e2": adds pre-computed totals of the contributions and a note on how to read the 0-1 average-finish
    inputs, so the model never has to add contributions up itself (the main faithfulness slip of e1)."""
    contrib = expl["contributions"]
    pos, neg = top_contributions(contrib)
    g = global_shap().sort_values("rank").head(5)
    lines = [f"Prediction for: {who}",
             f"Model: Milestone 1 logistic regression. Podium probability {pred['probability'] * 100:.1f}%. "
             f"Decision threshold {pred['threshold'] * 100:.1f}% -> predicted class: {'PODIUM' if pred['podium'] else 'NO PODIUM'}.",
             f"Average probability for a typical driver (SHAP base value): {expl['base_value'] * 100:.1f}%.",
             "", "Feature values used by the model:"]
    for r in contrib.to_dict("records"):
        lines.append(f"- {r['label']}: {fmt_value(r['feature'], r['value'])}")
    lines += ["", "Inputs that pushed the probability UP for this prediction (SHAP, percentage points):"]
    lines += [f"- {r['label']} = {fmt_value(r['feature'], r['value'])}: {r['pp']:+.1f} points" for r in pos] or ["- none"]
    lines += ["Inputs that pushed the probability DOWN (SHAP, percentage points):"]
    lines += [f"- {r['label']} = {fmt_value(r['feature'], r['value'])}: {r['pp']:+.1f} points" for r in neg] or ["- none"]
    if version == "e2":
        up_all = float(contrib.loc[contrib["shap"] > 0, "shap"].sum()) * 100
        down_all = float(contrib.loc[contrib["shap"] < 0, "shap"].sum()) * 100
        lines += ["", "Totals (already computed - quote these, never add contributions up yourself):",
                  f"- All inputs pushing UP together: {up_all:+.1f} points",
                  f"- All inputs pushing DOWN together: {down_all:+.1f} points",
                  f"- Average probability {expl['base_value'] * 100:.1f}% {up_all:+.1f} {down_all:+.1f} points "
                  f"= {pred['probability'] * 100:.1f}% for this prediction.",
                  "How to read the inputs: an average finish of 0 means the driver (or team) won every one of those races, "
                  "1 means last every time. Grid slot, qualifying position and points shares overlap, so the model can "
                  "split credit between them in ways that look odd (a strong value can have a small or negative contribution)."]
    lines += ["", "Milestone 1 global findings (mean |SHAP| over test rows 2022-2024):"]
    for r in g.to_dict("records"):
        lines.append(f"- {label(r['feature'])}: rank {r['rank']}, {r['share_of_total_pct']}% of total importance; {r['direction']}")
    gs = model_card().get("global_shap_group_share_pct", {})
    if gs:
        names = {"grid": "grid", "qualifying": "qualifying", "form": "recent form", "standings": "championship standings",
                 "context": "age/experience"}
        lines.append("- Share of importance by group: " + ", ".join(f"{names.get(k, k)} {v}%" for k, v in
                                                                    sorted(gs.items(), key=lambda kv: -kv[1])) + ".")
    if notes:
        lines += ["", "Notes: " + " ".join(notes)]
    lines += ["", "Pre-race facts from the knowledge graph (only races before this race date):"]
    any_fact = False
    for f in facts or []:
        for r in f["rows"][:3]:
            any_fact = True
            lines.append(f"- [{f['scope']}] " + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in r.items()))
    if not any_fact:
        lines.append("- none available")
    return "\n".join(lines), pos, neg
