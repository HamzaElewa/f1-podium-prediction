"""Pit Wall - Formula 1 Graph-RAG assistant (Milestone 3).

Run:  streamlit run app.py
Needs the local Neo4j with the Milestone 2 graph (see README) and, for LLM answers, GROQ_API_KEY in the environment or
in a git-ignored .env file. Without a key (or when the API fails) the chat shows "API connection error" and a direct
reading of the retrieved results.
"""
import datetime as dt
import json
import os
import warnings

warnings.filterwarnings("ignore")

import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import pandas as pd                                  # noqa: E402
import streamlit as st                               # noqa: E402

from f1rag import llm, prediction as P               # noqa: E402
from f1rag.config import LLM_MODELS, LOG_DIR         # noqa: E402
from f1rag.session import Assistant, log_turn        # noqa: E402

st.set_page_config(page_title="Pit Wall - F1 Graph-RAG", page_icon="🏁", layout="wide")


# ------------------------------------------------------------------------------------------ shared resources
@st.cache_resource(show_spinner="Loading the entity gazetteer and the intent classifier...")
def get_assistant():
    return Assistant(classifier="hybrid")


def state():
    ss = st.session_state
    if "session" not in ss:
        ss.session = get_assistant().new_session()
        ss.history = []                     # list of {"role", "content", "turn", "answers"}
        ss.view = "Chat"
        ss.pred_prefill = None
        ss.form_version = 0
        ss.pred_result = None
    return ss


ss = state()

# ------------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🏁 Pit Wall")
    st.caption("Formula 1 Graph-RAG assistant over the Milestone 2 knowledge graph (1950-2024) "
               "and the Milestone 1 podium model.")
    ss.view = st.radio("View", ["Chat", "Prediction"], index=["Chat", "Prediction"].index(ss.view), horizontal=True)
    st.subheader("Models")
    model_a = st.selectbox("Model A", LLM_MODELS, index=0)
    model_b = st.selectbox("Model B", LLM_MODELS, index=min(1, len(LLM_MODELS) - 1))
    # defaults = the best measured setting (report, Section 6): prompt v1, zero-shot
    fewshot = st.toggle("Few-shot prompt", value=False, help="Adds three worked examples to the prompt.")
    prompt_version = st.radio("Task prompt", ["v1", "v2"], horizontal=True,
                              help="v2 is the 'answer the exact question first' prompt (the 'after' of the before/after test).")
    if not llm.available():
        st.warning("GROQ_API_KEY is not set: answers fall back to a direct reading of the results.")
    st.subheader("Entity cache")
    st.caption("What follow-up questions reuse. Out-of-scope questions do not clear it.")
    st.json(ss.session.cache_view(), expanded=True)
    if ss.session.pending:
        st.info("Waiting for your answer to a clarification question.")
    if st.button("New conversation"):
        ss.session = get_assistant().new_session()
        ss.history = []
        st.rerun()


# ------------------------------------------------------------------------------------------ retrieval trace
COLORS = {"Driver": "#f4a261", "Constructor": "#2a9d8f", "Circuit": "#8ab17d", "Race": "#e9c46a", "Season": "#b5b5b5",
          "Status": "#cdb4db", "Result": "#90caf9", "Qualifying": "#a0c4ff", "PitStop": "#ffadad"}


def dot_of(graph, max_nodes=60):
    nodes = graph["nodes"][:max_nodes]
    keep = {n["id"] for n in nodes}
    idx = {n["id"]: f"n{i}" for i, n in enumerate(nodes)}
    lines = ["digraph G {", "rankdir=LR; bgcolor=transparent;",
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
             'edge [fontname="Helvetica", fontsize=8, color="#888888", fontcolor="#888888"];']
    for n in nodes:
        cap = f"{n['label']}\\n{n['caption']}".replace('"', "'")
        lines.append(f'{idx[n["id"]]} [label="{cap}", fillcolor="{COLORS.get(n["label"], "#eeeeee")}"];')
    for e in graph["edges"]:
        if e["source"] in keep and e["target"] in keep:
            lines.append(f'{idx[e["source"]]} -> {idx[e["target"]]} [label="{e["type"]}"];')
    lines.append("}")
    return "\n".join(lines)


def show_graph(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    st.graphviz_chart(dot_of(graph), use_container_width=True)
    if len(graph["nodes"]) > 60:
        st.caption(f"Drawing shows the first 60 of {len(graph['nodes'])} nodes; the tables list all of them.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Nodes**")
        st.dataframe(pd.DataFrame([{"label": n["label"], "key": n["key"], "caption": n["caption"]} for n in graph["nodes"]]),
                     hide_index=True, use_container_width=True)
    with c2:
        st.markdown("**Edges**")
        st.dataframe(pd.DataFrame([{"from": f"{nodes[e['source']]['label']} {nodes[e['source']]['key']}", "relationship": e["type"],
                                    "to": f"{nodes[e['target']]['label']} {nodes[e['target']]['key']}"} for e in graph["edges"]]),
                     hide_index=True, use_container_width=True)
    st.markdown("**Relationship statements**")
    st.text("\n".join(f"({nodes[e['source']]['label']}: {nodes[e['source']]['caption']}) -[:{e['type']}]-> "
                      f"({nodes[e['target']]['label']}: {nodes[e['target']]['caption']})" for e in graph["edges"][:80]))


def show_trace(turn):
    with st.expander("Retrieval trace", expanded=False):
        info = turn.get("intent_info") or {}
        c1, c2 = st.columns(2)
        c1.markdown(f"**Intent:** `{turn.get('intent')}`  \n**Decided by:** {info.get('decided_by')}"
                    + (" (follow-up: cached intent kept)" if info.get("followup") else ""))
        emb = info.get("embedding")
        if emb:
            c1.caption(f"Embedding: nearest {emb.get('best')} (score {emb.get('best_score')}, margin {emb.get('margin')}); "
                       f"{emb.get('decision')}")
        c2.markdown("**Entities**")
        c2.json(turn.get("entities") or {}, expanded=True)
        for t in turn.get("templates", []):
            st.markdown(f"**Template `{t['name']}`** - {t['description']}")
            if t.get("graph"):
                show_graph(t["graph"])
            else:
                if t["rows"]:
                    st.markdown("**Value**")
                    st.dataframe(pd.DataFrame(t["rows"]), hide_index=True, use_container_width=True)
                else:
                    st.markdown("**Value:** no rows")
            st.code(t["cypher"], language="cypher")
            st.markdown("Parameters")
            st.json({k: v for k, v in t["params"].items() if k != "mechanical_statuses"}, expanded=False)
            st.markdown("Raw results")
            st.json(t["rows"][:50], expanded=False)
        st.caption(f"Retrieval time {turn.get('retrieval_latency_s')} s")


def show_answers(answers):
    cols = st.columns(len(answers))
    for col, a in zip(cols, answers):
        with col:
            st.markdown(f"**`{a['model']}`**")
            if a.get("error"):
                st.error(a["error"])
                st.caption("Direct reading of the retrieved results:")
            st.write(a["text"])
            if a.get("latency_s") is not None:
                st.caption(f"{a['latency_s']} s · {a['input_tokens']} in / {a['output_tokens']} out tokens")


def render_assistant(entry, key):
    turn = entry.get("turn")
    if entry.get("answers"):
        show_answers(entry["answers"])
    else:
        st.write(entry["content"])
    if turn and turn.get("type") in ("answer", "no_data"):
        show_trace(turn)
    if turn and turn.get("type") == "predict":
        if st.button("Open the prediction view", key=f"open_pred_{key}"):
            ss.pred_prefill = turn["prefill"]
            ss.form_version += 1
            ss.pred_result = None
            ss.view = "Prediction"
            st.rerun()


# ------------------------------------------------------------------------------------------ chat view
def chat_view():
    st.header("Chat")
    st.caption("Ask about results, drivers, teams, head-to-heads, circuits, qualifying, grid gains, pit stops, seasons, "
               "team changes or driver profiles - or ask for a podium prediction. Text only.")
    for i, entry in enumerate(ss.history):
        with st.chat_message(entry["role"]):
            if entry["role"] == "user":
                st.write(entry["content"])
            else:
                render_assistant(entry, i)
    msg = st.chat_input("e.g. How many wins did Hamilton have at Silverstone before 2020?")
    if not msg:
        return
    ss.history.append({"role": "user", "content": msg})
    with st.chat_message("user"):
        st.write(msg)
    with st.chat_message("assistant"):
        with st.spinner("Querying the knowledge graph..."):
            turn = ss.session.process(msg)
        entry = {"role": "assistant", "content": turn.get("reply") or "", "turn": turn}
        answers, prompts = None, None
        if turn["type"] == "answer":
            models = list(dict.fromkeys([model_a, model_b]))
            with st.spinner("Asking " + " and ".join(models) + "..."):
                answers = [llm.answer_turn(turn, m, fewshot=fewshot, prompt_version=prompt_version) for m in models]
            prompts = answers[0]["prompt"]
            entry["answers"] = [{k: v for k, v in a.items() if k != "prompt"} for a in answers]
        if turn["type"] == "predict":
            ss.pred_prefill = turn["prefill"]
            ss.form_version += 1
            ss.pred_result = None
            ss.view = "Prediction"          # the spec: the app switches to the prediction view, pre-filled
        log_turn(turn, answers=[{k: v for k, v in a.items() if k != "prompt"} for a in answers] if answers else None,
                 prompts=prompts)
        ss.history.append(entry)
        render_assistant(entry, len(ss.history) - 1)
    st.rerun()


# ------------------------------------------------------------------------------------------ prediction view
def race_picker():
    ft = P.feature_table()
    c1, c2, c3 = st.columns([1, 2, 2])
    years = sorted(ft.year.unique(), reverse=True)
    y = c1.selectbox("Season", years, key="pick_year")
    races = ft[ft.year == y][["raceId", "round", "race_name"]].drop_duplicates().sort_values("round")
    r = c2.selectbox("Race", races.raceId.tolist(), format_func=lambda x: races.set_index("raceId").race_name[x], key="pick_race")
    drv = ft[ft.raceId == r].sort_values("grid_pos")
    d = c3.selectbox("Driver", drv.driverId.tolist(), format_func=lambda x: drv.set_index("driverId").driver_name[x], key="pick_driver")
    if st.button("Load this driver and race"):
        ss.pred_prefill = {"driver_id": int(d), "race_id": int(r)}
        ss.form_version += 1
        ss.pred_result = None
        st.rerun()


def prediction_view():
    st.header("Podium prediction")
    st.caption("Milestone 1 logistic regression, loaded from file (never retrained here). Probability, class at the "
               f"Milestone 1 threshold ({P.bundle()['threshold']:.3f}), live SHAP and LIME, and an LLM explanation.")
    mode = st.radio("Input", ["Pre-filled (from chat or a race in the data)", "Manual entry"], horizontal=True)
    manual = mode == "Manual entry"
    who, record, race_id, driver_id = "a driver (manual entry)", None, None, None
    if not manual:
        with st.expander("Pick a driver and race from the data", expanded=not ss.pred_prefill):
            race_picker()
        p = ss.pred_prefill
        if not p:
            st.info("Ask in the chat (e.g. \"Predict Norris at Miami 2024 from P3\") or load a driver and race above.")
            return
        pf = P.prefill(p)
        record, driver_id, race_id = pf["record"], p.get("driver_id"), p.get("race_id")
        if record is not None:
            who = f"{record['driver_name']} ({record['constructor_name']}), {int(record['year'])} {record['race_name']}"
        else:
            E = get_assistant().extractor
            parts = [E.label("driver", driver_id) if driver_id else "unknown driver"]
            if race_id:
                parts.append(E.label("race", race_id))
            elif p.get("circuit_id"):
                parts.append(E.label("circuit", p["circuit_id"]))
            who = ", ".join(parts)
        st.markdown(f"**{who}**")
        st.caption(f"Values from: {pf['source']}.")
        values, quali0, debut0, pit0 = pf["values"], pf["quali_recorded"], pf["debutant"], pf["pit_lane"]
        default_src = "data" if record is not None else "default"
    else:
        values = {f: None for f in P.FORM_INPUTS}
        quali0, debut0, pit0 = True, False, False
        default_src = None

    defaults = P.defaults()
    v = ss.form_version
    with st.form(f"pred_form_{v}_{int(manual)}"):
        c0a, c0b, c0c = st.columns(3)
        pit = c0a.checkbox("Pit-lane start", value=pit0, help="Counts as the last grid slot (Milestone 1 rule D7).")
        quali_rec = c0b.checkbox("Qualifying recorded", value=quali0, help="Untick for races without qualifying data (before 1994).")
        debut = c0c.checkbox("Debutant (no previous races)", value=debut0,
                             help="Leaves the driver's last-5 form empty, as for every debutant in Milestone 1.")
        out = {}
        groups = [("Grid and qualifying", ["grid_pos", "field_size", "quali_position", "quali_gap_pct"]),
                  ("Championship standings before the race", ["drv_pts_share_before", "drv_rank_before", "drv_win_share_before",
                                                              "con_pts_share_before", "con_rank_before", "con_win_share_before"]),
                  ("Recent form (strictly earlier races)", ["drv_podium_rate_last5", "drv_avg_finish_last5", "con_podium_rate_last5",
                                                           "con_avg_finish_last5", "con_mech_rate_last10"]),
                  ("Driver", ["driver_age", "experience"])]
        for title, feats in groups:
            st.markdown(f"**{title}**")
            cols = st.columns(3)
            for i, f in enumerate(feats):
                info = P.FEATURE_INFO[f]
                is_int = info["kind"] == "int"
                val = values.get(f)
                src = ""
                if not manual:
                    from_msg = (f == "grid_pos" and ss.pred_prefill.get("grid") is not None) or \
                               (f == "quali_position" and ss.pred_prefill.get("quali") is not None) or \
                               (f == "field_size" and ss.pred_prefill.get("field_size") is not None)
                    if from_msg:
                        src = "from your message"
                    elif default_src == "default" or val is None:
                        src = f"default: training median {defaults.get(f)}"
                        val = defaults.get(f) if val is None and not (f in P.QUALI and not quali0) and not (f in P.DRIVER_FORM and debut0) else val
                    else:
                        src = "from the data"
                lab = f"{info['label']} ({info['unit']})" + (f" :gray[{src}]" if src else "")
                step = 1 if is_int else (0.01 if info["kind"] == "share" else 0.1)
                kwargs = dict(min_value=None, max_value=None, step=step, help=info["help"] + f" Accepted: {info['lo']}-{info['hi']}.",
                              placeholder=f"typical: {defaults.get(f)}", key=f"in_{f}_{v}_{int(manual)}")
                if is_int:
                    out[f] = cols[i % 3].number_input(lab, value=None if val is None else int(val), format="%d", **kwargs)
                else:
                    out[f] = cols[i % 3].number_input(lab, value=None if val is None else float(val),
                                                      format="%.4f" if info["kind"] == "share" else "%.2f", **kwargs)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        try:
            row, notes = P.validate(out, quali_recorded=quali_rec, debutant=debut, pit_lane=pit)
        except P.InvalidInput as e:
            ss.pred_result = {"error": str(e)}
        else:
            with st.spinner("Scoring the row and computing SHAP and LIME..."):
                pred = P.predict(row)
                expl = P.explain(row)
                facts, info = P.pre_race_facts(driver_id, race_id) if (not manual and race_id not in (None, -1)) else ([], None)
                ctx, pos, neg = P.explanation_context(who, pred, expl, facts, notes)
                summary = {**pred, "top_positive": pos, "top_negative": neg}
                models = list(dict.fromkeys([model_a, model_b]))
                exps = [llm.explain_prediction(ctx, summary, m) for m in models]
            ss.pred_result = {"pred": pred, "expl": expl, "facts": facts, "ctx": ctx, "exps": exps, "notes": notes,
                              "record": record if not manual else None, "who": who}
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(os.path.join(LOG_DIR, "predictions.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "who": who,
                                     "features": {k: (None if pd.isna(x) else float(x)) for k, x in row.iloc[0].items()},
                                     "prediction": pred, "context": ctx,
                                     "explanations": [{k: x for k, x in e.items() if k != "prompt"} for e in exps]},
                                    default=str) + "\n")

    res = ss.pred_result
    if not res:
        return
    if "error" in res:
        st.error("Cannot predict: " + res["error"])
        return
    pred, expl = res["pred"], res["expl"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Podium probability", f"{pred['probability'] * 100:.1f}%")
    m2.metric("Predicted class", "Podium" if pred["podium"] else "No podium", help=f"Threshold {pred['threshold']:.3f} (Milestone 1).")
    rec = res["record"]
    if rec is not None:
        actual = f"P{rec['actual_position_text']}" if str(rec["actual_position_text"]).isdigit() else \
            f"{rec['actual_position_text']} ({rec['actual_status']})"
        m3.metric("Actual finish", actual, help="Known after the race; never used by the model.")
    else:
        m3.metric("Actual finish", "unknown")
    for n in res["notes"]:
        st.caption(n)

    left, right = st.columns([1, 1])
    with left:
        tab1, tab2 = st.tabs(["SHAP", "LIME"])
        with tab1:
            import shap
            shap.plots.waterfall(expl["shap"], max_display=12, show=False)
            fig = plt.gcf()
            fig.set_size_inches(9, 6)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True, use_container_width=True)
            st.caption(f"Starts at the average probability {expl['base_value']:.3f} and adds each input's contribution "
                       f"(probability units) up to {pred['probability']:.3f}.")
        with tab2:
            lw = expl["lime"].iloc[::-1]
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.barh(lw["condition"], lw["weight"], color=["tab:green" if w > 0 else "tab:red" for w in lw["weight"]])
            ax.axvline(0, color="black", lw=0.8)
            ax.set_xlabel("weight in LIME's local linear model (towards podium)")
            ax.tick_params(axis="y", labelsize=8)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.caption(f"LIME, 5,000 samples, seed 42; local model R² {expl['lime_score']:.2f}.")
    with right:
        st.markdown("**Explanation**")
        for e in res["exps"]:
            st.markdown(f"`{e['model']}`")
            if e.get("error"):
                st.error(e["error"])
                st.caption("Direct reading of the SHAP values:")
            st.write(e["text"])
        with st.expander("What the explanation was given"):
            st.text(res["ctx"])
        if res["facts"]:
            with st.expander("Pre-race graph facts (Cypher)"):
                for f in res["facts"]:
                    st.markdown(f"`{f['name']}` - {f['scope']}")
                    st.code(f["cypher"], language="cypher")
                    st.json(f["params"], expanded=False)
                    st.dataframe(pd.DataFrame(f["rows"]), hide_index=True)


if ss.view == "Chat":
    chat_view()
else:
    prediction_view()
