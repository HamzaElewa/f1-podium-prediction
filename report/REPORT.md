# Milestone 3: Pit Wall, a Formula 1 Graph-RAG assistant

**Team:** Hamza Elewa (22001409) · Habiba Tarek (22002355) · Karl George

> **Status of the numbers.** Every number in this report was produced by the scripts in `eval/` on 13–14 December 2026,
> against the local Neo4j graph and Groq's hosted models. A full rerun on 14 December (`run_all_evals.ps1`) reproduced the
> intent, QA and LLM-comparison numbers exactly, from the committed response cache. The only part still open is the **human ratings** of the
> qualitative sheet (Section 8), which need two raters.

## 1. Architecture

```mermaid
flowchart LR
  U[User message] --> X[Entity extraction<br/>gazetteer from the graph:<br/>drivers, teams+aliases,<br/>circuits/cities, GPs, years]
  X --> C{Intent classifier<br/>rules → embedding fallback}
  C -- out_of_scope --> R[Fixed refusal<br/>no trace, cache kept]
  C -- no intent named --> F{Follow-up shape?}
  F -- yes --> K[Keep cached intent]
  F -- no --> RP[Ask to rephrase]
  C -- intent --> M[Merge with entity cache<br/>replace only named slots]
  K --> M
  M --> Q{Entity missing /<br/>ambiguous / several races?}
  Q -- yes --> CL[Clarification question<br/>pending state]
  CL -. answer .-> M
  Q -- no --> PP{predict_podium?}
  PP -- yes --> PV[Prediction view<br/>pre-filled form]
  PP -- no --> T[Template selection<br/>27 parameterised Cypher]
  T --> N[(Neo4j<br/>M2 graph)]
  N --> RS[Rows + subgraph]
  RS -- empty --> ND[“KG has no data”<br/>no LLM]
  RS --> P[Prompt: persona + task<br/>+ context rows + scope]
  P --> L1[Model A] & L2[Model B]
  L1 & L2 --> UI[Chat: answers side by side<br/>+ retrieval trace]
  L1 -. API error .-> FB[“API connection error”<br/>+ direct reading of rows]
  PV --> V[Validate input<br/>M1 rules + ranges]
  V --> MOD[M1 logistic regression<br/>loaded from joblib]
  MOD --> SH[Live SHAP + LIME<br/>M1 setup]
  SH --> EX[Explanation prompt:<br/>values, top ± contributions,<br/>M1 global SHAP,<br/>pre-race graph facts]
  N -. race.date < before_date .-> EX
  EX --> LE[LLM explanation<br/>beside the SHAP/LIME plot]
  UI --> LOG[(logs/turns.jsonl)]
```

| Component | File | Notes |
|---|---|---|
| Gazetteer and entity extraction | `f1rag/entities.py` | Built from the graph (861 drivers, 212 constructors, 77 circuits, 1,125 races) and cached; aliases such as "redbull", "mercedes amg", "Melbourne" → Albert Park; driver codes ("VER") |
| Intent classifiers | `f1rag/intents.py` | Rules (keyword and paraphrase patterns + entity types); embedding similarity (bge-small, entities masked); hybrid |
| Dialogue state | `f1rag/session.py` | Entity cache, follow-up merge, pronoun handling, clarification (ambiguous / missing / several races) |
| Retrieval | `f1rag/templates.py`, `f1rag/db.py` | 27 templates; `$parameters` only; named columns; LIMIT / aggregation; `_graph` path columns for the drawing |
| LLM layer | `f1rag/llm.py` | Groq; persona / context / task; zero-shot and few-shot; prompt v1 and v2; response cache; fallback |
| Prediction | `f1rag/prediction.py`, `m1/export_model.py` | M1 model reproduced once offline and checked; the app only loads it |
| UI | `app.py` | Streamlit: Chat and Prediction views |

## 2. Intents, entities and templates

There are 13 intents: the seven question families of the specification (split into 11 retrieval intents), plus
`predict_podium` and `out_of_scope`. `driver_profile` is the extra intent.

Every retrieval intent was exercised with at least 4 different questions: the 67-question test set (Section 3) has
5 per intent, and the qualitative sheet has 4 per intent.

| Intent | Entities used | Example question | Template(s) | Result from the graph |
|---|---|---|---|---|
| driver_performance | driver, seasons, circuit, team | How many wins did Hamilton have at Silverstone before 2020? | `driver_performance` | 13 entries, **6 wins**, 9 podiums, 206.0 pts (2007–2019) |
| constructor_performance | constructor, seasons, circuit | How reliable was Williams between 2014 and 2021? | `constructor_performance` | 320 car entries, finish rate **0.831**, 23 mechanical retirements |
| head_to_head | 2 drivers, team, seasons, "teammates" | Compare Norris and Ricciardo as teammates at McLaren | `head_to_head` | 44 shared races, Norris ahead **32–12**, 276.0 vs 148.0 pts |
| race_result | Grand Prix + season (or circuit + season), driver | Who won the 2019 German Grand Prix? | `race_result` (graph) | **Max Verstappen** (Red Bull) from grid 2; Vettel 2nd from 20; Kvyat 3rd |
| circuit_info | circuit (name or city) | Tell me about Suzuka | `circuit_facts`, `circuit_top_winners`, `circuit_recent_races` (graph) | Suzuka, Japan, **34 races** 1987–2024 |
| qualifying | race / driver / seasons / circuit | Who took pole at the 2021 Italian Grand Prix? | `qualifying_race` (graph), `qualifying_driver`, `qualifying_leaderboard` | **Valtteri Bottas** P1 (Friday qualifying of the sprint weekend) |
| grid_gains | race / driver / seasons / circuit | Who gained the most places at Monza 2021? | `grid_gains_race`, `grid_gains_driver`, `grid_gains_leaderboard` | **Bottas +16** (grid 19 → 3) |
| pit_stops | race / driver / seasons | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `pitstops_race` (graph), `pitstops_race_summary`, `pitstops_driver`, `pitstops_season` | **Oscar Piastri 27.489 s** (pit-lane time) |
| season_standings | seasons, top-N | Who won the 2008 championship? | `season_driver_standings`, `season_constructor_standings`, `season_summary` | **Hamilton 98.0** vs Massa 97.0 |
| team_changes | two seasons / driver | Which drivers changed teams between 2020 and 2021? | `team_changes_between`, `driver_team_history` | Sainz McLaren→Ferrari, Ricciardo Renault→McLaren, … |
| driver_profile (extra) | driver | When was Alonso born? | `driver_profile`, `driver_teams_graph` (graph) | **1981-07-29**, Spanish, 404 entries |
| predict_podium | driver, race (GP/circuit + season), grid, quali | Predict Norris at Miami 2024 from P3 | opens the Prediction view; `pre_*` templates for facts | see Section 7 |
| out_of_scope | none | What's the weather at Monza tomorrow? | none (fixed refusal) | none |

**Requirements on the templates.**

- **≥3 templates cross ≥2 hops.**
  - `driver_performance`: Driver←Result→Race→Season and Race→Circuit, Result→Constructor.
  - `head_to_head`: Driver←Result→Race←Result→Driver.
  - `circuit_top_winners`: Circuit←Race←Result→Driver.
  - `qualifying_driver`, `grid_gains_driver` and `pitstops_driver`: X←Event→Race→Season and Race→Circuit.
  - `pre_driver_circuit_record`: Driver←Result→Race→Circuit.
- **≥2 multi-entity templates.**
  - `head_to_head`: two drivers, plus a team.
  - `team_changes_between`: two seasons.
  - `driver_performance` / `qualifying_driver`: driver + circuit + team + season range.
- **≥6 new relative to the 5 M2 verification queries.** The M2 queries correspond to `season_driver_standings`,
  `constructor_performance`, `head_to_head`, `driver_performance` and `team_changes_between`. The 22 other templates
  are new, among them `race_result`, all circuit, qualifying, grid and pit-stop templates, `driver_profile` and the
  `pre_*` facts.
- **Safety and shape.**
  - Parameters are always passed as `$parameters`. The mechanical-status list (the M1 D3 mapping) is a parameter too.
  - Relationship directions follow M2.
  - Every column is named.
  - Every template ends in `LIMIT`, and most also aggregate.
  - Columns starting with `_` carry paths for the subgraph drawing only.
  - Every template has a **scope note** for the LLM, e.g. "sprint points are not in the graph" or "pit-stop data from
    2011". This is why "points" may differ from official tables.
- **Empty result.** All rows empty → *"The knowledge graph has no data for that question (…)"*, and no LLM call.

## 3. Intent classification: rules vs neural

**Test set.** `eval/intent_testset.csv` has 67 questions: 5 per intent and 7 out-of-scope. They are phrased
differently from the classifier's examples, and the script asserts that no test question is copied from them.
Several use wording that no rule or example contains: "took the chequered flag", "climbed through the field",
"outfits", "pizza near Monza".

**Neural classifier.** It embeds 114 example phrasings with `BAAI/bge-small-en-v1.5` (ONNX via fastembed). Entities
are masked first (`<driver>`, `<team>`, `<circuit>`, `<race>`, `<year>`), so similarity reflects the question type
and not the names. An intent's score is the mean of its two closest examples.

It answers only if the best score is ≥ `MIN_SCORE` **and** beats the second-best intent by ≥ `MARGIN`; otherwise
it asks to rephrase. Both thresholds were chosen by **leave-one-out on the 114 examples**, not on the test set
(`eval_intents --tune`, utility = correct − wrong). The result is MIN_SCORE = 0.73 and MARGIN = 0.016
(`eval/results/intent_tuning_loo.csv`).

Out-of-scope is **never decided by similarity**. It needs an explicit unanswerable-topic pattern or a domain check
(no F1 entity and no F1 word). A message that the embedding places nearest to out-of-scope but that is about F1 is
not refused: the user is asked to rephrase instead.

| Method | Accuracy | Macro F1 | No decision | Accuracy when decided | OOS recall | False refusals |
|---|---|---|---|---|---|---|
| Rule-based | 0.836 | 0.876 | 7 | 0.933 | 0.857 | 0 |
| Embedding similarity | 0.761 | 0.814 | 10 | 0.895 | 0.429 | 0 |
| **Hybrid (deployed)** | **0.896** | **0.908** | 2 | 0.923 | 0.857 | 0 |

Per-intent accuracy (rules / embedding / hybrid):

| Intent | Rules | Embedding | Hybrid |
|---|---|---|---|
| driver_performance | 1.0 | 0.8 | 1.0 |
| constructor_performance | 1.0 | 1.0 | 1.0 |
| head_to_head | 1.0 | 0.4 | 1.0 |
| race_result | 0.6 | 0.8 | 0.8 |
| circuit_info | 1.0 | 0.8 | 1.0 |
| qualifying | 1.0 | 0.6 | 1.0 |
| grid_gains | 0.6 | 0.8 | 0.8 |
| pit_stops | 0.8 | 1.0 | 1.0 |
| season_standings | 1.0 | 0.6 | 1.0 |
| team_changes | 0.6 | 1.0 | 0.8 |
| driver_profile | 0.8 | 0.8 | 0.8 |
| predict_podium | 0.6 | 1.0 | 0.6 |
| out_of_scope | 0.857 | 0.429 | 0.857 |

The confusion matrices are in `eval/results/intent_confusion_{rules,embedding,hybrid}.png/.csv`. Per-question
predictions with embedding scores and margins are in `intent_predictions.csv`.

**Which one is deployed, and why: the hybrid.**

- The two approaches fail in different places. The rules are precise (0.933 when they decide) but miss unusual
  wording ("outfits", "Will X get a top-three finish"). The embedding generalises paraphrases (1.0 on predict_podium,
  team_changes and pit_stops) but confuses intents that share vocabulary (head_to_head 0.4: "Did Sainz outscore
  Leclerc" is close to a driver_performance example).
- Rules first with the embedding as fallback keeps the rules' precision and recovers 5 of the 7 rule misses. It
  scores **0.896**, against 0.836 for rules alone and 0.761 for the embedding alone.
- The embedding cannot decide out-of-scope by design, so its OOS recall (0.43) comes only from the domain check. In
  the hybrid, OOS is handled by the rules.
- Neither method ever refused an in-scope question (0 false refusals).
- The QA set (Section 5) confirms the choice: end-to-end retrieval is correct on 36/36 items with the hybrid,
  35/36 with rules only and 27/36 with the embedding only.

The **follow-up rule** is the same for every classifier. A message shaped like a follow-up ("And in 2020?",
"What about Norris?", "2021?", or ≤4 words with an entity or season) that names no new intent keeps the cached intent.

## 4. Entity extraction and the session cache

- **Drivers**: full name, surname, nicknames, 3-letter codes in capitals ("VER"). Surnames that are also common
  English words (e.g. "Hill", "Brown") count only when capitalised.
- **Constructors**: names and aliases ("redbull", "red bull racing", "mercedes amg", "scuderia ferrari"). Exact aliases
  beat partial matches ("McLaren" ≠ "McLaren-Ford").
- **Circuits**: by name or city/country ("Melbourne" → Albert Park, "Spa", "Interlagos").
- **Races**: "<year> <name> Grand Prix / GP", or circuit + season.
- **Seasons**: single years, lists, "between X and Y", "from X to Y", "X–Y", decades ("the 1980s"), "before/after/since X",
  "all time". Also top-N, grid ("from P3", "starting 3rd", "pole"), qualifying ("qualified 5th"), field size and
  pit-lane starts.

**Ambiguity.** If a name matches several entities, the active season range filters them first. The top candidate is
then accepted only if it has ≥50 entries and ≥5× as many as the second; otherwise the user is asked to choose.

- "Schumacher" asks for Michael, Ralf or Mick.
- "Verstappen in 2023" resolves to Max, because Jos did not race in 2023.
- "Silverstone 2020" asks for the British GP or the 70th Anniversary GP.

The user can answer with the name or with an ordinal ("the second one").

**Cache.** The cache holds the last intent and its slots, and is shown in the sidebar.

- A follow-up replaces only the slot it names: "And in 2020?" replaces the season; "What about Norris?" replaces the
  driver (in a head-to-head, the second driver).
- A new intent fills its **required** slots from the cache.
- Optional slots carry over only when a pronoun points at them:
  - "he" / "his": the driver, plus the seasons if none are named;
  - "there" / "that race": the circuit or GP;
  - "that team" / "they": the constructor;
  - "then" / "that season": the seasons.
- Out-of-scope turns never touch the cache.

## 5. Retrieval and QA evaluation (36 items, no LLM)

`eval/qa_testset.json` has 36 conversations (9 multi-turn):

- 27 answers, including follow-ups on season, driver, pronoun, bare season and second driver;
- ambiguous driver and race names, with and without the clarification answer;
- missing entities;
- 2 out-of-scope items, plus one in the middle of a conversation (the cache must survive it);
- 3 empty results: a 2025 race, 2005 pit stops (data starts 2011), and Piastri in 2015;
- a prediction request, a constructor alias, and a circuit named by its city.

**Gold** = the correct template run with the gold parameters **at evaluation time**. A stage is correct if it matches
exactly.

| Stage | Hybrid (deployed) | Rules only | Embedding only |
|---|---|---|---|
| Response type (answer / clarify / refuse / no data / predict) | **36/36** | 35/36 | 29/36 |
| Intent | 36/36 | 35/36 | 27/36 |
| Entities (template parameters) | 27/27 | 26/27 | 21/27 |
| Template | 27/27 | 26/27 | 21/27 |
| Retrieval (rows = gold rows) | 27/27 | 26/27 | 21/27 |
| OOS refusal rate / false refusals | 1.0 / 0 | 1.0 / 0 | 0.0 / 0 |
| **End-to-end (no stage failed)** | **36/36** | 35/36 | 27/36 |

Honest caveat: the QA set was written while the pipeline was being built. It found three real bugs (Section 9),
which were fixed. So the hybrid's 36/36 is partly a development-set score. The intent test set in Section 3 was
written once and not tuned against; its errors are reported as they came out.

## 6. LLM layer and model comparison

**Prompt.** The **persona** is "Pit Wall", the team's data analyst, known for never stating a number it cannot point
to. The **context** is the question, the detected intent, the extracted entities, the retrieved rows (≤12 per template,
as JSON lines) and the template's scope note. The **task** is:

- use only the context;
- quote numbers exactly;
- add no names or numbers that are not in the results;
- say when the data does not show something;
- state the scope in one clause;
- answer in 1–3 conversational sentences.

**Few-shot** adds three worked examples to the system message, labelled as separate questions:

- Sainz's podiums in 2023;
- the winner of the 2016 Spanish GP;
- Aston Martin's 2023 points, with an unanswerable "how much did they spend" part to model the "data does not show"
  behaviour.

Their numbers are copied from the actual template output, and none of these questions is in any test set. The first
version used test-set questions as examples (Leclerc 2022, the 2019 German GP); Qwen then copied the worked answer
word for word, so they were replaced. The first version also sent the examples as earlier chat turns, which made
gpt-oss-20b read "And in 2020?" as a follow-up to the last example (Section 9).

**v2** is the "after" prompt of the before/after test (below). Its first rule makes the model answer the exact
question first, from the matching result column. It also forbids taking any name or number from the worked examples,
and keeps all of v1's faithfulness rules.

**API key and failure.** The API key comes from the environment or a git-ignored `.env`. On any API failure the UI
shows only **"API connection error"**, followed by a direct reading of the rows: values shared by all rows are stated
once, then each row.

**Models compared** (Groq free tier; three families, 7B to 117B; same prompts, same context, temperature 0). These
are all the chat models Groq served in December 2026; the Llama 3.x and Qwen 3 32B ids had been retired.

| Model id | Family | Size |
|---|---|---|
| `openai/gpt-oss-120b` | OpenAI open-weight | 117B MoE (5.1B active) |
| `qwen/qwen3.8-27b` | Alibaba Qwen (reasoning hidden) | 27B dense |
| `openai/gpt-oss-20b` | OpenAI open-weight | 21B MoE (3.6B active) |
| `allam-2-7b` | SDAIA ALLaM 2 | 7B dense, 4k context |

**Metrics** (computed automatically by `eval/eval_qa.py` on the 27 answer items):

- **correctness**: every key value of the gold first row (e.g. the winner, or the wins count) is stated in the answer.
  Numbers may be written as words up to twenty ("one", "twice"), dates in any common format;
- **faithfulness**: no number in the answer is missing from the context the model was given: rows, question, entities
  and scope note (tolerance 0.05; shares may be shown as %);
- **OOS refusal**: done before any model call, so 1.0 for every model, with 0 false refusals;
- **explanation fidelity**: Section 7;
- **mean latency**, and **mean input / output tokens**.

**Results, prompt v1** (`python -m eval.eval_qa --llm --prompt v1`; 27 answer items per row; every API call succeeded;
files `eval/results/qa_llm_v1.csv` and `qa_llm_summary_v1.csv`):

| Model | Shots | Correctness | Faithfulness | OOS refusal | Mean latency (s) | Mean in tokens | Mean out tokens |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b | zero | **1.000** | **1.000** | 1.0 | 0.42 | 644 | 96 |
| gpt-oss-120b | few | **1.000** | **1.000** | 1.0 | 0.51 | 1,538 | 93 |
| qwen3.8-27b | zero | **1.000** | **1.000** | 1.0 | 0.57 | 637 | 62 |
| qwen3.8-27b | few | **1.000** | **1.000** | 1.0 | 0.43 | 1,637 | 66 |
| gpt-oss-20b | zero | **1.000** | 0.963 | 1.0 | 0.30 | 644 | 96 |
| gpt-oss-20b | few | 0.963 | **1.000** | 1.0 | 0.35 | 1,538 | 93 |
| allam-2-7b | zero | 0.963 | 0.889 | 1.0 | 4.76 | 707 | 115 |
| allam-2-7b | few | 0.593 | 0.741 | 1.0 | 16.71 | 1,845 | 89 |

**Model comparison.**

- **gpt-oss-120b and Qwen 3.8 27B** are perfect on both metrics in both prompt styles.
- **gpt-oss-20b** is nearly as good and the fastest model (≈0.3 s per answer).
- **ALLaM 2 7B** is clearly the weakest and much slower (5–17 s, shared free capacity). It lists rows that were not
  asked for, mixes up rows (in q22 it said Bottas started 14th and finished 5th; the row says 19th and 3rd) and
  invents facts ("Carlos Sainz from McLaren" in the 2008 season).
- Out-of-scope refusal is 1.0 everywhere, because refusals happen before any model call.

**Zero-shot vs few-shot.** Few-shot costs about 2.4× the input tokens (≈1,540–1,850 instead of ≈640–710). It changes
nothing for the two strongest models, and it **hurts the small model badly**: ALLaM's correctness falls from 0.963 to
0.593 and its faithfulness from 0.889 to 0.741, because it imitates the examples' format and borrows from them.
Averaged over the four models: correctness 0.991 zero-shot vs 0.889 few-shot; faithfulness 0.963 vs 0.935.

**Deployed setting.** The app defaults to prompt v1, zero-shot, with gpt-oss-120b and Qwen 3.8 27B as models A and B:
the best measured quality at the lowest token cost. Few-shot and v2 remain switchable in the sidebar.

### Before/after improvement (zero- vs few-shot, then the weakest metric)

The procedure is fixed in advance:

1. Run v1 zero- and few-shot for all models.
2. Pick the **weakest metric** (lowest mean across models).
3. Change the prompt to target it (v1 → v2).
4. Rerun with `--prompt v2` on the same items, and record both.

**Weakest metric: correctness under few-shot prompting** (mean 0.889 over the four models, against faithfulness 0.935).
Reading the failures showed the cause: the model did not answer the question asked. It listed other rows, answered
a neighbouring question, or used the examples. So v2 targets exactly that (Section 6).

**Results** (`python -m eval.eval_qa --llm --prompt v2`; files `qa_llm_v2.csv`, `qa_llm_summary_v2.csv`):

| Mean over the 4 models | v1 (before) | v2 (after) |
|---|---|---|
| **Correctness, few-shot (the targeted metric)** | 0.889 | **0.898** |
| Faithfulness, few-shot | 0.935 | 0.944 |
| Correctness, zero-shot | 0.991 | 0.926 |
| Faithfulness, zero-shot | 0.963 | 0.972 |

| Correctness per model (zero / few) | v1 | v2 |
|---|---|---|
| gpt-oss-120b | 1.000 / 1.000 | 1.000 / 1.000 |
| qwen3.8-27b | 1.000 / 1.000 | 0.963 / 0.963 |
| gpt-oss-20b | 1.000 / 0.963 | 0.963 / 1.000 |
| allam-2-7b | 0.963 / 0.593 | 0.778 / 0.630 |

**Reading.** v2 improves the targeted metric only a little (+0.009, one more correct answer out of 108), and faithfulness
improves slightly in both styles. However, it **lowers zero-shot correctness**, mostly for ALLaM (0.963 → 0.778): the
longer rule list seems to distract the small model. The improvement did not work as hoped. The weakness is the
7B model's capacity, not the wording of the prompt, and the strong models had no headroom. That is why v1 zero-shot
stays the deployed default. A second before/after, on the prediction explanations, did work (Section 7).

The more effective "improvement" in this milestone came earlier and was not a prompt rule. Section 9 lists the
pipeline fixes found by the first LLM run (question passed after a clarification, follow-up framing, examples placed
as chat turns). Between the first run and the corrected v1 run, few-shot correctness of the three larger models rose
from 0.889–0.963 to 0.963–1.000 (`qa_llm_v1_initial.csv` vs `qa_llm_v1.csv`).

## 7. Prediction explainer

**The model.** The app loads `artifacts/podium_model.joblib`: the Milestone 1 logistic regression pipeline
(median imputer with missing indicators → scaler → LR) and the M1 threshold **0.241** (best F1 on validation). It is
never retrained in the app.

`m1/export_model.py` reproduced it from the notebook's code and checks the reproduction:

| | M1 notebook | Reproduced |
|---|---|---|
| Validation PR-AUC | 0.7226 | 0.7226 |
| Test PR-AUC | 0.722 | 0.7219 |
| Verstappen, Spa 2023 | 0.735 | 0.735 |

**Live explanations** use the M1 setup:

- **SHAP**: PermutationExplainer over the probability, `Independent` masker with 100 rows from the 2003–2019
  training seasons, seed 42. Base value + contributions = probability.
- **LIME**: tabular explainer on the median-filled training data, 5,000 samples, 10 features, seed 42.

**Explanation prompt.** It contains:

- all 18 feature values, with fan-language labels;
- the top 4 contributions pushing the probability up and the top 4 pushing it down, in percentage points;
- the M1 global SHAP findings: top 5 features with direction, and the share of each feature group;
- three pre-race graph facts: the driver's record at the circuit, the season so far, and the team's last 20 entries.
  All are filtered by `race.date < $before_date`.

The task asks for 4–6 plain sentences: what pushed the probability up and what pushed it down, and by roughly how
much. It forbids causal wording ("the model relies on", never "caused" or "led to") and anything not in the context.

**Input checks.** The M1 `prepare_record` rules apply:

- grid slot must be within the field size, with pit lane = last slot;
- qualifying position at most field size + 10;
- shares must lie in 0–1;
- grid slot as a share of the field and grid slots lost are derived, never typed;
- every form field must lie in its range (README, "How the pre-race features are computed").

A missing or out-of-range value is refused with a message, and no probability is shown. "Qualifying not recorded"
and "debutant" are explicit choices; the model then imputes those values, as in M1.

**Cases** (`python -m eval.eval_explain`):

| Driver-race | Probability | Predicted (≥0.241) | Actual |
|---|---|---|---|
| Max Verstappen (Red Bull), 2023 Belgian GP | 0.735 | **podium** | P1 |
| Lando Norris (McLaren), 2024 Miami GP | 0.306 | **podium** | P1 |
| Carlos Sainz (Ferrari), 2024 Miami GP | 0.588 | **podium** | P5 |
| George Russell (Mercedes), 2024 British GP | 0.607 | **podium** | Ret |
| Fernando Alonso (Aston Martin), 2024 Miami GP | 0.010 | **no podium** | P9 |
| Nico Hülkenberg (Haas), 2023 Belgian GP (pit-lane start) | 0.001 | **no podium** | P18 |

For Verstappen at Spa 2023, SHAP gives the base value 0.155 and these contributions:

- grid slot 6: +12.2 pp;
- qualifying P1: +11.4 pp;
- podium rate over the last 5 races: +8.5 pp;
- average finish over the last 5 races: −1.4 pp;
- gap to the fastest Q1 lap: −1.0 pp.

**Explanation fidelity** (automatic): numbers faithful to the context, coverage of the 3 largest-|SHAP| inputs,
correct probability, and the causal-language flag.

**Results, first explanation prompt e1** (`python -m eval.eval_explain --prompt e1`; 6 cases per model; files
`explain_cases_e1.csv`, `explain_summary_e1.csv`). A whole
number within 0.5 of a context value counts as faithful, because the prompt asks for rough amounts ("about +19 points"
for +19.3).

| Model | Numbers faithful | Top-3 SHAP inputs mentioned | Probability stated correctly | Causal language | Mean latency (s) | Mean in / out tokens |
|---|---|---|---|---|---|---|
| gpt-oss-120b | 0.833 | 0.944 | 1.000 | **0.000** | 0.95 | 1,173 / 263 |
| gpt-oss-20b | 0.833 | **1.000** | 1.000 | 0.167 | 0.57 | 1,173 / 257 |
| qwen3.8-27b | 0.667 | 0.889 | 1.000 | **0.000** | 0.57 | 1,197 / 197 |
| allam-2-7b | 0.333 | 0.722 | 0.833 | 0.500 | 12.33 | 1,272 / 319 |

**Reading.**

- The three larger models name the right drivers of the prediction (89–100% of the top-3 SHAP inputs) and state the
  probability correctly.
- Their remaining "unfaithful" numbers are **sums the model computed itself** or **misquoted contributions**:
  - gpt-oss-20b added several contributions into a "+57 points" lift;
  - Qwen gave −7.9 and −3.4 points for Alonso's grid and qualifying slots, values that are not in its context, and
    merged two inputs into a "combined" −1.9.

  The prompt did not ask for either, and the plot next to the text shows the real values.
- gpt-oss-20b's one causal flag is "will finish on the podium": overconfident rather than causal.
- ALLaM invents probabilities (58.5% instead of 58.8%) and contributions, and uses causal phrases ("due to",
  "results in") in half its explanations.

The app shows the explanations of both selected models (gpt-oss-120b and Qwen 3.8 by default). The SHAP plot always
sits next to the text, so every claimed contribution can be checked.

### Before/after on explanations (e1 → e2)

**Weakest metric of the first explanation run:** numbers faithful (0.333–0.833, mean 0.667). The failures above have
one cause: the models **added contributions up or merged inputs themselves**. Prompt **e2** targets exactly that:

- the context now carries **pre-computed totals** (all inputs pushing up, all pushing down, and
  base + up + down = probability), so an overall figure never has to be computed by the model;
- the task forbids adding, subtracting or combining contributions, and says to quote each one as given;
- it forbids predicting the result ("will finish on the podium") and explains how to read the 0–1 average-finish
  inputs (an average finish of 0 means the driver won all of those races; e1 explanations called it "a zero-average finish").

e1 is kept unchanged, so the "before" run reproduces from the response cache. The app uses e2.

**Results** (`python -m eval.eval_explain --prompt e2`, then `python -m eval.eval_explain --compare`; files
`explain_cases_e2.csv`, `explain_summary_e2.csv`):

| Mean over the 4 models | e1 (before) | e2 (after) |
|---|---|---|
| **Numbers faithful (the targeted metric)** | 0.666 | **0.917** |
| Top-3 SHAP inputs mentioned | 0.889 | 0.875 |
| Probability stated correctly | 0.958 | 1.000 |
| Causal language (lower is better) | 0.167 | 0.125 |

| Per model (e1 → e2) | Numbers faithful | Top-3 mentioned | Causal language | Mean in tokens |
|---|---|---|---|---|
| gpt-oss-120b | 0.833 → **1.000** | 0.944 → 1.000 | 0.000 → 0.333 | 1,173 → 1,402 |
| gpt-oss-20b | 0.833 → **1.000** | 1.000 → 1.000 | 0.167 → 0.000 | 1,173 → 1,402 |
| qwen3.8-27b | 0.667 → **1.000** | 0.889 → 0.889 | 0.000 → 0.167 | 1,197 → 1,438 |
| allam-2-7b | 0.333 → 0.667 | 0.722 → 0.611 | 0.500 → 0.000 | 1,272 → 1,521 |

**Reading.**

- **The targeted metric improved clearly:** numbers faithful rose from 0.666 to 0.917. All three larger models are now
  at 1.000. They quote the pre-computed totals ("the positive inputs total +25.7 points") instead of adding
  contributions up themselves, which was the cause of every e1 failure for these models.
- ALLaM 7B improved (0.333 → 0.667) but still invents numbers in 2 of 6 cases (e.g. "16.7" twice for Sainz, values that
  are not in its context). Its top-3 coverage also dropped, so the longer prompt helps it with numbers but not with
  focus. The probability is now stated correctly by every model (0.958 → 1.000).
- **Causal language did not go away; it moved.** The mean fell from 0.167 to 0.125, but gpt-oss-120b now has 2 flags
  and Qwen 1. Reading them: gpt-oss-120b wrote "a 73.5% chance that Max Verstappen will finish on the podium", which
  ignores the new "do not predict the result" rule, and Qwen wrote "weighs against him slightly due to his gap to the
  fastest Q1 lap". So a prompt rule alone does not stop causal phrasing; the next step would be a live check that
  regenerates (or falls back to the direct reading) when the causal regex fires.
- The cost is about 230 more input tokens per explanation (the totals and the extra rules).

The app uses e2, because the numbers it shows next to the SHAP plot are now the numbers in the plot.

## 8. Qualitative evaluation sheet

`python -m eval.qualitative_sheet` prints and saves a sheet of **4 questions per intent × every model**: 11 retrieval
intents, plus 4 prediction explanations. That is 48 questions; with 4 models, 192 rows.

Two raters fill in **fluency 1–5** (rater 1, rater 2) and a **causal flag 0/1**. An automatic causal flag (regex,
negation-aware) is shown next to them as a cross-check.

`--score FILE` reports:

- mean fluency per model and per intent;
- exact and within-one agreement, and quadratic-weighted Cohen's κ between the raters;
- the causal-flag rate.

**Status.** The sheet is generated with the **deployed settings** (`python -m eval.qualitative_sheet --zero-shot --prompt v1`:
zero-shot, prompt v1, explanation prompt e2), so the raters judge what the app actually shows. Run
`python -m eval.qualitative_sheet --score eval/results/qualitative_sheet.csv` afterwards and paste its tables here.

## 9. Error analysis by stage

**Intent stage** (hybrid on the 67-question test set: 7 errors).

| Question | Gold | Got | Cause |
|---|---|---|---|
| Which driver took the chequered flag first at the 2010 Abu Dhabi GP? | race_result | no decision | Idiom not in the rules; embedding margin too small → asks to rephrase (a safe failure) |
| Who climbed through the field the most at the 2021 Hungarian GP? | grid_gains | no decision | "climbed through the field" has no "places/positions" word |
| Which outfits did Kimi Raikkonen race for? | team_changes | driver_performance | "outfits … race for" is not in TEAM_CHG; "race" triggers the performance rule before the embedding is asked |
| Which race was Max Verstappen's first? | driver_profile | driver_performance | "first race" is only in PROFILE as "first race/grand prix"; the word order differs |
| Will Hamilton get a top-three finish at the 2024 British GP? | predict_podium | race_result | PREDICT expects "will … finish on the podium"; the rules fire before the embedding, which was right |
| How likely is Russell to reach the podium … from 4th on the grid? | predict_podium | race_result | "how likely … podium" is not covered (only "likely to get/finish") |
| What's the best pizza place near Monza? | out_of_scope | circuit_info | The F1 entity (Monza) passes the domain check; "pizza" is not in the OOS list |

Pattern: four of the five wrong intents come from a **broad rule** (performance or race result) that fires before
the embedding is asked. The fifth is the pizza question, where an F1 entity passes the domain check. The embedding
alone was right in 3 of the 5 wrong-intent cases (outfits, top-three finish, how likely). The two "no decision" cases
are safe failures: the user is asked to rephrase. See Section 10.

**Entity stage.** On the QA set, everything was correct after the fixes below. Bugs found during development, now
fixed:

1. "the second one" picked option 1, because "one" matched before "second". Fix: when an ordinal word is present,
   "one" is ignored as a filler word.
2. "How many points did he score in 2019?" inherited the cached circuit (Silverstone) through "he". Fix: optional
   slots carry over only for the matching pronoun kind (Section 4).
3. In a head-to-head follow-up ("What about Russell?"), a dict-unpacking bug set **both** drivers to Russell, which
   triggered a "compare with whom?" question.

**Retrieval stage.** No wrong rows on the QA set. Known data caveats, which are passed to the LLM as scope notes:

- Points exclude sprint points, so 2021+ totals are lower than the official ones.
- The Monza 2021 "pole" is the Friday qualifying, not the sprint result.
- Pit-stop durations are pit-lane times.

**Prediction stage.** A pit-lane starter (Hülkenberg at Spa 2023) was first refused as "grid slot missing". The
validator now skips the grid slot when "pit-lane start" is ticked, as in M1 D7.

**LLM stage.** The first LLM run found two **pipeline** bugs, invisible in the retrieval metrics, and the faithfulness
check had its own bugs.

1. **Clarification answers.** After "Which race? → the second one", the prompt contained "the second one" as the
   question. The models then reported the *second-placed* driver of the 70th Anniversary GP (q30: 7 of 8 answers
   wrong). Fix: the turn keeps the original question for the prompt.
2. **Follow-ups next to worked examples.** With the examples sent as earlier chat turns, gpt-oss-20b answered
   "And in 2020?" about the last example (Aston Martin) instead of Hamilton at Silverstone (q03, q12). Fix: the examples
   moved into the system message, labelled as separate questions, and follow-ups are marked in the prompt.
3. **Metric bugs.**
   - The faithfulness check first ignored the scope note, so quoting "seasons 1950–2024" counted as invented.
   - The correctness check missed dates written with a non-breaking hyphen (1981‑07‑29) and number words.
   - All were fixed, and the reported runs use the fixed metric.

What still fails in the final runs:

- **ALLaM 7B** is responsible for nearly all errors (10 of 11 incorrect few-shot answers with v2). It lists other rows
  (q19, q20: other years' winners), swaps values between rows (q22), and invents facts (q25: Carlos Sainz at McLaren
  in 2008; q28: Alonso's "254 points at Aston Martin" in a birth-date question).
- **Qwen 3.8** misses one head-to-head count (q16).
- **gpt-oss** occasionally writes a range the context does not contain ("qualifying data covers 1994–2024").

## 10. Improvements

- **Rule ordering by confidence.** When the embedding is very confident and disagrees with a *broad* rule (PERF,
  RACE), trust the embedding. On the test set only one error (i58: 0.913, margin 0.130) clears a strict bar; the
  others have margins of 0.03–0.05, too close to separate from correct rule decisions. So the expected gain is small,
  and the bar must be set on new questions, not on this test set.
- Add the missed paraphrases ("chequered flag", "climbed through the field", "outfits", "how likely … podium") to the
  **examples** of the embedding classifier (not to the test set), and re-tune by leave-one-out.
- A **re-asking loop for faithfulness**: if the answer contains a number that is not in the context, regenerate once
  with the offending number named, or fall back to the direct reading. The faithfulness check from `eval/metrics.py`
  is cheap enough to run live.
- **Pre-computed totals for explanations (done, Section 7).** The models' main faithfulness slip in explanations was
  adding contributions themselves. Prompt e2 passes the totals and forbids self-made sums: numbers faithful rose from
  0.666 to 0.917, and to 1.000 for the three larger models.
- **A live causal-language check.** e2 did not remove causal wording ("will finish on the podium", "due to"). The
  regex from `eval/metrics.py` could run on every explanation and trigger one regeneration.
- Drop the 7B model from the deployable set: it is the source of nearly all LLM-stage errors.
- Store **sprint results** in the graph (a new label would change the schema, so this is outside M3's rules).

## 11. Limitations

- Coverage is limited to what the graph holds: no lap times, tyres, weather, sprint races or regulations.
  Qualifying data starts in 1994 and pit stops in 2011.
- "Points" are Grand Prix points as stored, not official championship totals; dropped-score eras differ.
- The rule patterns are English and hand-written. The embedding classifier was tuned on 114 examples.
- The QA set is small (36) and partly a development set (Section 5).
- The automatic correctness and faithfulness checks are string- and number-based. They accept number words only up
  to twenty, they may accept a stray "one" as the value 1, and they cannot judge wrong reasoning that uses only
  correct numbers.
- The LLM comparison uses 27 answer items per model and setting, so one answer moves a score by 0.037. The v1/v2
  differences for the strong models are within one or two answers.
- The model explanations describe what the M1 model relies on, not why a driver finished where they did. The model
  itself is a calibrated-but-simple logistic regression, and SHAP values under correlated features (grid slot vs
  qualifying position) split credit somewhat arbitrarily.
- LLM results depend on Groq's hosted model versions, which can change. Responses are cached so that the reported
  runs can be reproduced.
