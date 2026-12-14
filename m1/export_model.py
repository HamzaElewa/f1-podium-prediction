"""
Export the Milestone 1 podium model so the Milestone 3 application can LOAD it (never fit it).

Milestone 1 (milestone-1.ipynb) trained its models inside the notebook and never wrote them to disk.
This script re-runs exactly the Milestone 1 steps that the deployed model depends on, copied from the
notebook cells named in the comments, and saves the result:

  * cleaning (cells 15-35: sentinels, typing, D2-D8)           -> results_clean
  * leakage-safe pre-race features (cells 58-74: D13-D17, D30) -> feature table for EVERY driver-race 1950-2024
  * season split + threshold rule (cells 83-85: D18, D21, D22)
  * the recommended model (D24): logistic regression = SimpleImputer(median, indicators) -> StandardScaler -> LR
  * the SHAP explainer setup (cell 121) and the LIME setup (cell 127), for live local explanations
  * the global SHAP importance of the logistic regression on the test seasons (cell 121)

It then CHECKS that the reproduced model matches the numbers printed in the Milestone 1 notebook
(validation PR-AUC 0.7226, Verstappen at Spa 2023 = 0.735) and stops if it does not.

Run once:  python m1/export_model.py   (about 1-2 minutes)
Outputs:   artifacts/podium_model.joblib, artifacts/feature_table.csv, artifacts/global_shap.csv, artifacts/model_card.json
"""
import os, re, html, json, sys, warnings
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, precision_score,
                             recall_score, precision_recall_curve, brier_score_loss)

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "artifacts")
os.makedirs(OUT, exist_ok=True)
SEED = 42
np.random.seed(SEED)
SENT = r"\N"
TABLES = ["circuits", "constructors", "constructor_results", "constructor_standings",
          "drivers", "driver_standings", "races", "results", "qualifying",
          "lap_times", "pit_stops", "sprint_results", "seasons", "status"]

# ---------------------------------------------------------------- cell 15: sentinels -> NaN
df = {t: pd.read_csv(f"{DATA_DIR}/{t}.csv", na_values=[SENT, ""], keep_default_na=False) for t in TABLES}
assert df["races"]["year"].max() == 2024, "unexpected dataset version (Milestone 1 used the 1950-2024 release)"


# ---------------------------------------------------------------- cell 17: semantic typing, D2
def to_seconds(s):
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    try:
        parts = s.split(":")
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        pass
    return np.nan


df["races"]["date"] = pd.to_datetime(df["races"]["date"], errors="coerce")
df["drivers"]["dob"] = pd.to_datetime(df["drivers"]["dob"], errors="coerce")
for c in ["q1", "q2", "q3"]:
    df["qualifying"][c + "_sec"] = df["qualifying"][c].map(to_seconds)
for t in ["results", "sprint_results"]:
    for c in ["number", "position", "fastestLap", "rank", "fastestLapSpeed", "milliseconds"]:
        if c in df[t]:
            df[t][c] = pd.to_numeric(df[t][c], errors="coerce")
df["drivers"]["nationality"] = df["drivers"]["nationality"].str.strip().replace({"Argentinian": "Argentine"})
df["circuits"]["country"] = df["circuits"]["country"].str.strip().replace({"United States": "USA"})
df["constructors"]["name"] = df["constructors"]["name"].map(html.unescape)

# ---------------------------------------------------------------- cell 23: status categories (D3)
FINISHED_RE = re.compile(r"^(Finished|Lapped|\+\d+ Laps?)$")
STATUS_GROUPS = {
    "finished": {"Not classified"},
    "did_not_qualify": {"Did not qualify", "Did not prequalify", "107% Rule"},
    "withdrawn": {"Withdrew", "Did not start"},
    "regulation": {"Disqualified", "Excluded", "Underweight"},
    "accident_driver": {"Accident", "Collision", "Spun off", "Collision damage", "Fatal accident", "Injury", "Injured",
                        "Eye injury", "Illness", "Driver unwell", "Physical"},
    "team_operational": {"Wheel nut", "Fuel rig", "Refuelling"},
    "ambiguous": {"Retired", "Puncture", "Tyre puncture", "Tyre", "Wheel", "Wheel rim", "Front wing", "Rear wing",
                  "Broken wing", "Undertray", "Damage", "Debris", "Out of fuel", "Stalled", "Handling",
                  "Not restarted", "Safety", "Safety concerns"},
    "mechanical": {"Engine", "Gearbox", "Transmission", "Clutch", "Hydraulics", "Electrical", "Radiator", "Suspension",
                   "Brakes", "Differential", "Overheating", "Mechanical", "Driver Seat", "Driveshaft", "Fuel pressure",
                   "Water pressure", "Throttle", "Steering", "Technical", "Electronics", "Heat shield fire", "Exhaust",
                   "Oil leak", "Water leak", "Fuel pump", "Track rod", "Oil pressure", "Engine fire", "Pneumatics",
                   "Fire", "Wheel bearing", "Fuel system", "Oil line", "Launch control", "Fuel", "Power loss",
                   "Vibrations", "Drivetrain", "Ignition", "Chassis", "Battery", "Halfshaft", "Crankshaft",
                   "Alternator", "Safety belt", "Oil pump", "Fuel leak", "Injection", "Distributor", "Turbo",
                   "CV joint", "Water pump", "Spark plugs", "Fuel pipe", "Oil pipe", "Axle", "Water pipe", "Magneto",
                   "Supercharger", "Engine misfire", "Power Unit", "ERS", "Brake duct", "Seat", "Cooling system"},
}
label_to_cat = {lab: cat for cat, labs in STATUS_GROUPS.items() for lab in labs}
df["status"]["category"] = df["status"]["status"].map(lambda s: "finished" if FINISHED_RE.match(s) else label_to_cat.get(s))
assert df["status"]["category"].notna().all()

# ---------------------------------------------------------------- cells 25-29: shared drives (D4)
res = df["results"].merge(df["races"][["raceId", "year", "round", "name"]], on="raceId", how="left")
res = res.merge(df["status"][["statusId", "status", "category"]], on="statusId", how="left")
res = res.merge(df["drivers"][["driverId", "surname"]], on="driverId", how="left")


def own_car_rule(t):
    number = t["number"].fillna(-t["resultId"])
    solo = t.groupby([t["raceId"], t["constructorId"], number])["driverId"].transform("nunique").eq(1)
    n_solo = solo.groupby([t["raceId"], t["driverId"]]).transform("sum")
    first = (solo & n_solo.eq(1)).map({True: 0, False: 1})
    return t.assign(_first=first).sort_values(["_first", "resultId"]).drop_duplicates(["raceId", "driverId"]).drop(columns="_first")


res_dedup = own_car_rule(res)

# ---------------------------------------------------------------- cells 31-35: Indy 500, grid at cutoff, target (D5-D8)
indy = res_dedup["name"].eq("Indianapolis 500")
q_keys_clean = set(zip(df["qualifying"]["raceId"], df["qualifying"]["driverId"]))
res_dedup["has_quali_row"] = [k in q_keys_clean for k in zip(res_dedup["raceId"], res_dedup["driverId"])]
failed_to_qualify = (res_dedup["category"].eq("did_not_qualify") | res_dedup["positionText"].eq("F")) & res_dedup["laps"].eq(0)
never_on_grid = res_dedup["grid"].eq(0) & res_dedup["laps"].eq(0) & ~res_dedup["has_quali_row"]
on_grid = res_dedup[~(indy | failed_to_qualify | never_on_grid)].copy()
on_grid["started_race"] = on_grid["laps"].gt(0) | ~on_grid["positionText"].isin(["W", "F"])

qpos = df["qualifying"].set_index(["raceId", "driverId"])["position"]
on_grid["quali_pos_tmp"] = [qpos.get(k, np.nan) for k in zip(on_grid["raceId"], on_grid["driverId"])]
on_grid["pit_lane_start"] = (on_grid["grid"].eq(0) & on_grid["started_race"]).astype(int)
slot = on_grid["grid"].where(on_grid["grid"] > 0)
slot = slot.fillna(on_grid["quali_pos_tmp"].where(~on_grid["started_race"]))
slot = slot.fillna(1000)
on_grid["grid_clean"] = slot.groupby(on_grid["raceId"]).rank(method="min").astype(int)
on_grid["field_size"] = on_grid.groupby("raceId")["driverId"].transform("size")
on_grid.loc[on_grid["pit_lane_start"] == 1, "grid_clean"] = on_grid.loc[on_grid["pit_lane_start"] == 1, "field_size"]
on_grid["finish_rank"] = on_grid.groupby("raceId")["positionOrder"].rank(method="min").astype(int)
on_grid["category"] = np.where(on_grid["category"].eq("withdrawn") & on_grid["started_race"], "ambiguous",
                               np.where(~on_grid["started_race"], "did_not_start", on_grid["category"]))
on_grid["podium"] = (on_grid["positionOrder"] <= 3).astype(int)
results_clean = on_grid.drop(columns=["quali_pos_tmp"]).sort_values(["year", "round", "grid_clean"]).reset_index(drop=True)
assert not results_clean.duplicated(["raceId", "driverId"]).any()

# ---------------------------------------------------------------- cell 53: nationality -> country (D10), used by home_race
NAT_TO_COUNTRY = {
    "American": "USA", "American-Italian": ["USA", "Italy"], "Argentine": "Argentina", "Argentine-Italian": ["Argentina", "Italy"],
    "Australian": "Australia", "Austrian": "Austria", "Belgian": "Belgium", "Brazilian": "Brazil",
    "British": "UK", "Canadian": "Canada", "Chinese": "China", "Dutch": "Netherlands",
    "East German": "Germany", "French": "France", "German": "Germany", "Hungarian": "Hungary",
    "Indian": "India", "Italian": "Italy", "Japanese": "Japan", "Malaysian": "Malaysia",
    "Mexican": "Mexico", "Monegasque": "Monaco", "Portuguese": "Portugal", "Russian": "Russia",
    "South African": "South Africa", "Spanish": "Spain", "Swedish": "Sweden", "Swiss": "Switzerland",
}


def home_flag(nationality, country):
    countries = nationality.map(lambda n: NAT_TO_COUNTRY.get(n, []))
    countries = countries.map(lambda v: v if isinstance(v, list) else [v])
    return np.array([c in cs for cs, c in zip(countries, country)], dtype=int)


# ---------------------------------------------------------------- cells 58-74: features
TRAIN_START, TRAIN_END, VAL_END = 1950, 2019, 2021
races = df["races"][["raceId", "year", "round", "circuitId", "date"]].sort_values(["date", "raceId"]).reset_index(drop=True)
races["race_seq"] = np.arange(len(races))
base = results_clean[["raceId", "driverId", "constructorId", "year", "grid_clean", "pit_lane_start", "started_race",
                      "field_size", "finish_rank", "category", "podium"]].copy()
base = base.merge(races[["raceId", "round", "circuitId", "date", "race_seq"]], on="raceId", how="left", validate="many_to_one")
base = base.sort_values(["race_seq", "grid_clean"]).reset_index(drop=True)
base["grid_pos"] = base["grid_clean"]
base["grid_pct"] = (base["grid_clean"] - 1) / (base["field_size"] - 1)

q = df["qualifying"][["raceId", "driverId", "position", "q1_sec"]].copy()
q["q1_best"] = q.groupby("raceId")["q1_sec"].transform("min")
q["quali_gap_pct"] = (q["q1_sec"] / q["q1_best"] - 1) * 100
q.loc[q["quali_gap_pct"] > 20, "quali_gap_pct"] = np.nan
base = base.merge(q[["raceId", "driverId", "position", "quali_gap_pct"]].rename(columns={"position": "quali_position"}),
                  on=["raceId", "driverId"], how="left", validate="one_to_one")
sprint_pos = df["sprint_results"].set_index(["raceId", "driverId"])["positionOrder"]
sprint_set_grid = base["raceId"].isin(set(df["sprint_results"]["raceId"])) & base["year"].between(2021, 2022)
reference = base["quali_position"].copy()
reference[sprint_set_grid] = [sprint_pos.get(k, np.nan) for k in zip(base.loc[sprint_set_grid, "raceId"], base.loc[sprint_set_grid, "driverId"])]
base["grid_penalty"] = base["grid_pos"] - reference

season_order = races.sort_values(["year", "round"]).copy()
season_order["prev_raceId"] = season_order.groupby("year")["raceId"].shift(1)
last_of_season = season_order.groupby("year")["raceId"].last()
openers = season_order["prev_raceId"].isna()
season_order.loc[openers, "prev_raceId"] = season_order.loc[openers, "year"].map(lambda y: last_of_season.get(y - 1, np.nan))
prev_map = season_order.set_index("raceId")["prev_raceId"]
base["prev_raceId"] = base["raceId"].map(prev_map)
races_so_far = races.set_index("raceId")["round"]


def standings_before(table, key, prefix, apply_exclusions):
    st = df[table][["raceId", key, "points", "position", "positionText", "wins"]].copy()
    if apply_exclusions:
        excluded = ~st["positionText"].astype(str).str.isdigit()
        st.loc[excluded, ["points", "wins"]] = 0
        st.loc[excluded, "position"] = np.nan
    st["leader_pts"] = st.groupby("raceId")["points"].transform("max")
    st[f"{prefix}_pts_share_before"] = np.where(st["leader_pts"] > 0, st["points"] / st["leader_pts"], 0.0)
    st[f"{prefix}_rank_before"] = st["position"]
    st[f"{prefix}_win_share_before"] = st["wins"] / st["raceId"].map(races_so_far)
    st = st.rename(columns={"raceId": "prev_raceId"})
    return st[["prev_raceId", key, f"{prefix}_pts_share_before", f"{prefix}_rank_before", f"{prefix}_win_share_before"]]


for table, key, prefix in [("driver_standings", "driverId", "drv"), ("constructor_standings", "constructorId", "con")]:
    st_in, st_final = standings_before(table, key, prefix, False), standings_before(table, key, prefix, True)
    cols = [c for c in st_in.columns if c.startswith(prefix)]
    m_in = base[["prev_raceId", key]].merge(st_in, on=["prev_raceId", key], how="left", validate="many_to_one")
    m_fin = base[["prev_raceId", key]].merge(st_final, on=["prev_raceId", key], how="left", validate="many_to_one")
    opener = (base["round"] == 1).to_numpy()
    for c in cols:
        base[c] = np.where(opener, m_fin[c].to_numpy(), m_in[c].to_numpy())
    st = st_final
    has_table = base["prev_raceId"].isin(st["prev_raceId"])
    worst = st.groupby("prev_raceId")[f"{prefix}_rank_before"].max()
    missing = has_table & base[f"{prefix}_rank_before"].isna()
    base.loc[missing, [f"{prefix}_pts_share_before", f"{prefix}_win_share_before"]] = 0.0
    base.loc[missing, f"{prefix}_rank_before"] = base.loc[missing, "prev_raceId"].map(worst) + 1

base["finish_pct"] = (base["finish_rank"] - 1) / (base["field_size"] - 1)
base["mech_fail"] = (base["category"] == "mechanical").astype(int)
base = base.sort_values(["race_seq", "grid_pos"]).reset_index(drop=True)
g = base.groupby("driverId")
base["drv_podium_rate_last5"] = g["podium"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
base["drv_avg_finish_last5"] = g["finish_pct"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
base["experience"] = g.cumcount()
con_race = (base.groupby(["constructorId", "raceId", "race_seq"], as_index=False)
            .agg(con_podiums=("podium", "mean"), con_finish=("finish_pct", "mean"), con_mech=("mech_fail", "mean"))
            .sort_values("race_seq"))
gc = con_race.groupby("constructorId")
con_race["con_podium_rate_last5"] = gc["con_podiums"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
con_race["con_avg_finish_last5"] = gc["con_finish"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
con_race["con_mech_rate_last10"] = gc["con_mech"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
base = base.merge(con_race[["constructorId", "raceId", "con_podium_rate_last5", "con_avg_finish_last5", "con_mech_rate_last10"]],
                  on=["constructorId", "raceId"], how="left", validate="many_to_one")

base = base.merge(df["drivers"][["driverId", "dob", "nationality"]], on="driverId", how="left", validate="many_to_one")
base["driver_age"] = (base["date"] - base["dob"]).dt.days / 365.25
base = base.merge(df["circuits"][["circuitId", "country"]], on="circuitId", how="left", validate="many_to_one")
base["home_race"] = home_flag(base["nationality"], base["country"])

CANDIDATE_GROUPS = {
    "grid": ["grid_pos", "grid_pct", "pit_lane_start"],
    "qualifying": ["quali_position", "quali_gap_pct", "grid_penalty"],
    "standings": ["drv_pts_share_before", "drv_rank_before", "drv_win_share_before",
                  "con_pts_share_before", "con_rank_before", "con_win_share_before"],
    "form": ["drv_podium_rate_last5", "drv_avg_finish_last5",
             "con_podium_rate_last5", "con_avg_finish_last5", "con_mech_rate_last10"],
    "context": ["driver_age", "experience", "home_race", "field_size"],
}
CANDIDATES = [f for fs in CANDIDATE_GROUPS.values() for f in fs]
NO_SIGNAL = ["pit_lane_start", "home_race", "field_size"]
FEATURE_GROUPS = {gname: [f for f in fs if f not in NO_SIGNAL] for gname, fs in CANDIDATE_GROUPS.items()}
FEATURES = [f for fs in FEATURE_GROUPS.values() for f in fs]
ID_COLS = ["raceId", "driverId", "constructorId", "year", "round", "date"]
model_table = base[ID_COLS + CANDIDATES + ["podium"]].sort_values(["date", "raceId", "grid_pos"]).reset_index(drop=True)
model_table[CANDIDATES] = model_table[CANDIDATES].astype(float).round(6)

# ---------------------------------------------------------------- cells 83-85, 87, 102: split, threshold rule, LR pipeline
def split_of(year):
    return np.select([year < TRAIN_START, year <= TRAIN_END, year <= VAL_END], ["before window", "train", "validation"], "test")


model_table["split"] = split_of(model_table["year"])
train = model_table[model_table["split"] == "train"]
val = model_table[model_table["split"] == "validation"]
test = model_table[model_table["split"] == "test"]
X_train, y_train = train[FEATURES], train["podium"]
X_val, y_val = val[FEATURES], val["podium"]
X_test, y_test = test[FEATURES], test["podium"]


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])])


imputer = SimpleImputer(strategy="median", add_indicator=True)
X_train_imp = imputer.fit_transform(X_train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imp)
log_reg = LogisticRegression(max_iter=3000)
log_reg.fit(X_train_scaled, y_train)
lr = Pipeline([("impute", imputer), ("scale", scaler), ("model", log_reg)])

p_val = lr.predict_proba(X_val)[:, 1]
p_test = lr.predict_proba(X_test)[:, 1]
threshold = best_f1_threshold(y_val, p_val)


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "F1": f1_score(y, yhat),
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat), "Brier": brier_score_loss(y, p)}


m_val, m_test = metrics(y_val, p_val, threshold), metrics(y_test, p_test, threshold)

# ---------------------------------------------------------------- reproduction checks against the M1 notebook
ver = int(df["drivers"].loc[df["drivers"]["driverRef"] == "max_verstappen", "driverId"].iloc[0])
spa23 = int(races[(races["year"] == 2023) & (races["round"] == 12)]["raceId"].iloc[0])
ver_rec = test[(test["raceId"] == spa23) & (test["driverId"] == ver)]
ver_prob = float(lr.predict_proba(ver_rec[FEATURES])[0, 1])
print(f"validation PR-AUC {m_val['PR-AUC']:.4f} (M1 notebook: 0.7226) | test PR-AUC {m_test['PR-AUC']:.4f} (M1: 0.722) | "
      f"threshold {threshold:.3f} | Verstappen Spa 2023 {ver_prob:.3f} (M1: 0.735)")
if abs(m_val["PR-AUC"] - 0.7226) > 0.0015 or abs(ver_prob - 0.735) > 0.002:
    sys.exit("The reproduced model does not match the Milestone 1 notebook; not exporting.")

# ---------------------------------------------------------------- cell 121: SHAP setup + global importance (LR)
import shap
background_df = X_train[train["year"] >= 2003].copy()       # masker = shap.maskers.Independent(background_df, max_samples=100)
background = shap.maskers.Independent(background_df, max_samples=100)


def predict_fn(data):
    return lr.predict_proba(pd.DataFrame(data, columns=FEATURES))[:, 1]


SHAP_ROWS = sorted(set(X_test.sample(300, random_state=SEED).index) | {ver_rec.index[0]})
explainer = shap.PermutationExplainer(predict_fn, background, seed=SEED)
sv = explainer(X_test.loc[SHAP_ROWS], silent=True)
group_of = {f: gname for gname, fs in FEATURE_GROUPS.items() for f in fs}
mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=FEATURES)
mean_signed = pd.Series(sv.values.mean(axis=0), index=FEATURES)
corr_sign = {f: float(np.corrcoef(np.nan_to_num(sv.data[:, i], nan=np.nanmedian(sv.data[:, i])), sv.values[:, i])[0, 1])
             if np.nanstd(sv.data[:, i]) > 0 else 0.0 for i, f in enumerate(FEATURES)}
global_shap = pd.DataFrame({"feature": FEATURES, "group": [group_of[f] for f in FEATURES],
                            "mean_abs_shap": mean_abs.values,
                            "direction": ["higher value -> higher podium probability" if corr_sign[f] > 0.1 else
                                          "higher value -> lower podium probability" if corr_sign[f] < -0.1 else "mixed"
                                          for f in FEATURES]})
global_shap = global_shap.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
global_shap["rank"] = np.arange(1, len(global_shap) + 1)
global_shap["share_of_total_pct"] = (100 * global_shap["mean_abs_shap"] / global_shap["mean_abs_shap"].sum()).round(1)
global_shap.to_csv(os.path.join(OUT, "global_shap.csv"), index=False)
group_share = (100 * mean_abs.groupby(mean_abs.index.map(group_of)).sum() / mean_abs.sum()).round(1)
print("Global SHAP group shares (%):", group_share.to_dict())

# ---------------------------------------------------------------- cell 127: LIME setup (training stats without NaN)
median_filler = SimpleImputer(strategy="median").fit(X_train)
lime_train = median_filler.transform(X_train)

# ---------------------------------------------------------------- input ranges for the manual form (justified from the data)
all_rows = model_table[model_table["year"] >= TRAIN_START]
ranges = {}
for f in FEATURES + ["field_size"]:
    col = all_rows[f].dropna()
    ranges[f] = {"min": float(col.min()), "max": float(col.max()), "p01": float(col.quantile(0.01)),
                 "p99": float(col.quantile(0.99)), "median_train": float(X_train[f].median()) if f in FEATURES else float(train[f].median())}

# ---------------------------------------------------------------- feature table for pre-filling (every driver-race, 1950-2024)
names = df["drivers"].assign(driver_name=df["drivers"]["forename"] + " " + df["drivers"]["surname"])[["driverId", "driver_name", "driverRef"]]
cons = df["constructors"][["constructorId", "name"]].rename(columns={"name": "constructor_name"})
rinfo = df["races"][["raceId", "name"]].rename(columns={"name": "race_name"})
finish = results_clean[["raceId", "driverId", "positionOrder", "positionText", "status"]].rename(
    columns={"positionOrder": "actual_position_order", "positionText": "actual_position_text", "status": "actual_status"})
feature_table = (model_table.drop(columns=["split"])
                 .merge(names, on="driverId", how="left").merge(cons, on="constructorId", how="left")
                 .merge(rinfo, on="raceId", how="left").merge(finish, on=["raceId", "driverId"], how="left"))
feature_table["date"] = pd.to_datetime(feature_table["date"]).dt.strftime("%Y-%m-%d")
feature_table.to_csv(os.path.join(OUT, "feature_table.csv"), index=False)

bundle = {
    "pipeline": lr, "threshold": threshold, "features": FEATURES, "feature_groups": FEATURE_GROUPS,
    "inputs": FEATURES + ["field_size", "pit_lane_start"],
    "shap_background": background_df, "shap_max_samples": 100, "seed": SEED,
    "lime_train": lime_train, "train_medians": dict(zip(FEATURES, median_filler.statistics_.tolist())),
    "ranges": ranges, "sklearn_version": sklearn.__version__, "model_name": "1. logistic regression (baseline)",
}
joblib.dump(bundle, os.path.join(OUT, "podium_model.joblib"))
card = {"model": bundle["model_name"], "decision_D24": "recommended Milestone 1 model", "threshold_D22": threshold,
        "validation": {k: round(v, 4) for k, v in m_val.items()}, "test": {k: round(v, 4) for k, v in m_test.items()},
        "verstappen_spa_2023_probability": round(ver_prob, 3), "features": FEATURES,
        "global_shap_group_share_pct": group_share.to_dict(), "train_seasons": f"{TRAIN_START}-{TRAIN_END}",
        "validation_seasons": f"{TRAIN_END + 1}-{VAL_END}", "test_seasons": f"{VAL_END + 1}-2024",
        "sklearn": sklearn.__version__, "shap": shap.__version__}
json.dump(card, open(os.path.join(OUT, "model_card.json"), "w"), indent=2)
print("Saved artifacts/podium_model.joblib, feature_table.csv (", len(feature_table), "rows ), global_shap.csv, model_card.json")
