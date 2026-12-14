# Pit Wall: a Formula 1 Graph-RAG assistant (Milestone 3)

**Team:** Hamza Elewa (22001409) · Habiba Tarek (22002355) · Karl George

This is an end-to-end question-answering assistant over the **Milestone 2 Neo4j knowledge graph** (every championship
race 1950–2024). It also explains the **Milestone 1 podium model**.

```
question → entity extraction → intent (rules + embedding hybrid) → entity cache / clarification
        → parameterised Cypher template → rows + subgraph → grounded LLM answer (2 models side by side)
prediction request → M1 model (loaded from file) → probability + class → live SHAP / LIME
        → pre-race graph facts → LLM explanation
```

The full write-up (architecture diagram, evaluation, error analysis, limitations) is in [report/REPORT.md](report/REPORT.md).

## Repository layout

| Path | What it is |
|---|---|
| `app.py` | Streamlit app with two views: **Chat** and **Prediction** |
| `f1rag/entities.py` | Gazetteer built from the graph: drivers, constructors (+aliases), circuits (name/city), Grand Prix, seasons |
| `f1rag/intents.py` | Rule-based classifier, embedding-similarity classifier (fastembed `bge-small-en-v1.5`), hybrid |
| `f1rag/session.py` | Conversation state: entity cache, follow-ups, clarification questions, template execution, logging |
| `f1rag/templates.py` | 27 parameterised Cypher templates (the LLM never writes Cypher) |
| `f1rag/llm.py` | Persona/context/task prompts (zero-shot, few-shot, v1/v2), Groq client, fallback, explanation prompt |
| `f1rag/prediction.py` | Loads the M1 model, validates input, predicts, live SHAP + LIME, pre-race graph facts |
| `f1rag/db.py` | Neo4j access; turns path columns into a subgraph for the drawing |
| `kg/Create_kg.py` | The Milestone 2 KG builder (schema unchanged; only file paths made configurable) |
| `m1/export_model.py` | One-off: reproduces the Milestone 1 model and saves it to `artifacts/` (checked against the notebook) |
| `artifacts/` | `podium_model.joblib`, `feature_table.csv` (pre-race features), `global_shap.csv`, `model_card.json` |
| `eval/` | Test sets and evaluation scripts (intents, QA, explanations, qualitative sheet) |
| `data/` | The Kaggle/Ergast CSVs used in Milestones 1 and 2 |

## How to run

1. **Python packages** (Python 3.12+, developed on 3.13), in a virtual environment:
   ```powershell
   py -3.13 -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Neo4j 5.x** (Community, Desktop or Aura). Copy `config.example.txt` to `config.txt` and fill in the URI, user and
   password. `config.txt` is git-ignored. `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE`
   environment variables override it.
3. **Load the knowledge graph** (the Milestone 2 script, about 2 minutes):
   ```powershell
   python kg/Create_kg.py
   ```
   This should create 51,113 nodes and 163,510 relationships.
4. **Model artifacts** are committed in `artifacts/`. To regenerate them from the CSVs (about 1–2 minutes; the script
   stops if the result does not match the Milestone 1 notebook):
   ```powershell
   python m1/export_model.py
   ```
5. **LLM key (Groq).** Put `GROQ_API_KEY=...` in a `.env` file (git-ignored; see `.env.example`) or set it in the
   environment. Without a key, the app still answers: it shows **"API connection error"** and a direct reading of the
   retrieved results.
6. **Start the app:**
   ```powershell
   streamlit run app.py
   ```

On first use, the embedding model (~70 MB) is downloaded into `.cache/`. Every chat turn is appended to `logs/turns.jsonl`
(message, intent, entities, templates, Cypher, parameters, results, prompt, answers, model, latency, tokens).
Predictions go to `logs/predictions.jsonl`.

### Running on Google Colab

Open `colab/F1_Graph_RAG_Colab.ipynb` in Colab (*File → Upload notebook*). It needs two things:

- `milestone3_colab.zip` in your Google Drive's *My Drive* (or uploaded when the notebook asks);
- a Colab secret named `GROQ_API_KEY`, with *Notebook access* switched on.

The notebook installs Java and Neo4j inside the Colab machine and loads the graph with `kg/Create_kg.py`. It then
runs the evaluations, saves the results and the LLM cache to Drive, and starts the app with a link to open it.

### Evaluation

```powershell
python -m eval.eval_intents --tune
```
```powershell
python -m eval.eval_intents
```
```powershell
python -m eval.eval_qa
```
```powershell
python -m eval.eval_qa --llm --prompt v1
```
```powershell
python -m eval.eval_qa --llm --prompt v2
```
```powershell
python -m eval.eval_explain --prompt e1
```
```powershell
python -m eval.eval_explain --prompt e2
```
```powershell
python -m eval.eval_explain --compare
```
```powershell
python -m eval.qualitative_sheet --zero-shot --prompt v1
```

- `eval_intents --tune` picks the embedding thresholds by leave-one-out on the classifier's own examples.
- `eval_intents` reports accuracy and confusion matrices for rules, embedding and hybrid on the 67-question test set.
- `eval_qa` gives stage metrics on the 36-item QA set (no LLM needed). With `--llm` it compares the models, zero-shot
  and few-shot; `--prompt v2` is the "after" run of the before/after improvement.
- `eval_explain` runs the explanation fidelity checks on 6 driver-race cases: `--prompt e1` is the first explanation
  prompt (before), `--prompt e2` adds pre-computed totals (after, used by the app), `--compare` prints both side by side.
- `qualitative_sheet` prints and saves the rating sheet for two raters, with the deployed settings (zero-shot, v1). Score a filled-in sheet with `--score FILE`.

Results are written to `eval/results/`. LLM responses are cached in `.cache/llm`, so reruns are free.

## How the pre-race features are computed

The model uses the 18 Milestone 1 features. `m1/export_model.py` computes them **from the Milestone 1 CSVs with the
Milestone 1 code and leakage rules**, for every driver-race from 1950 to 2024, and stores them in
`artifacts/feature_table.csv`:

- **Grid / qualifying**: grid slot (a pit-lane start counts as the last slot, D7), grid slot as a share of the field,
  qualifying position, gap to the fastest Q1 lap in % (gaps over 20% set to missing), and grid slots lost
  (= grid − qualifying position).
- **Standings before the race**: driver and team points share of the leader, championship position and share of races
  won, all taken from the standings **after the previous round**, never the scored race.
- **Recent form**: rolling means over the driver's / team's previous 5 races (team mechanical-failure rate over the
  previous 10). The scored race is excluded with `shift(1)`, and teammates in the same race are collapsed first, so
  they cannot leak into each other.
- **Context**: age on race day and the number of previous starts.

Features that are not in the graph are never added to it. The app reads them from the feature table. The facts that
the explanation quotes from the graph (record at the circuit, season so far, the team's recent reliability) come from
templates that filter `race.date < $before_date`, so only races **strictly before** the scored race are used.
For a driver-race that is not in the data (e.g. 2025), the form is pre-filled with training medians, shown as
gray "default" labels, and every value can be edited. Manual entry refuses missing or out-of-range values. Each
field's accepted range is the range observed in the 1950–2024 data, widened only to round logical limits.

## Graph schema: unchanged

The Milestone 2 schema is used as-is: no label or relationship was renamed or removed, and nothing was added.

`(Race)-[:AT_CIRCUIT]->(Circuit)`, `(Race)-[:IN_SEASON]->(Season)`,
`(Result)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR|HAS_STATUS]->(…)`,
`(Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(…)`, `(PitStop)-[:FOR_RACE|BY_DRIVER]->(…)`.

`kg/Create_kg.py` is the Milestone 2 script with only its file paths made configurable.

## Which questions are refused

The assistant answers only what the graph (or the M1 model) can support. It **refuses** questions about:

- weather, salaries, contracts and private life;
- tyres and compounds, engines, top speed, aerodynamics, regulations, safety cars, penalties and steward decisions;
- lap records and lap times (lap-time data is not in the graph), sprint races and sprint points (not in the graph);
- tickets, broadcasting, social media, merchandise, "who is the GOAT" and other opinions;
- future winners ("who will win 2026"), which the graph cannot know;
- anything not about Formula 1.

A refusal shows a fixed message, no retrieval trace, and does **not** clear the entity cache.

Out-of-scope is decided by explicit patterns or by a domain check (no F1 entity and no F1 word), **never by embedding
similarity alone**. A question that is in scope but matches no row gets
*"The knowledge graph has no data for that question"*, and no LLM is called to fill the gap. A question with a
missing or ambiguous entity (e.g. "Schumacher", or "Silverstone 2020", which had two races) gets a clarification
question, and the conversation continues from the answer.
