# PingFarm

A farm helper for farmers who do not own a smartphone. At the village computer centre they chat with **Chitti**, a palm
squirrel, in Telegram: soil test readings to a crop choice, watering with the coming rain and wind, sick plants and leaf
photos, and where to sell after paying for transport. In **Telugu, Tamil, Hindi or English**, also typed in English
letters. Advice comes from public agriculture documents (ICAR, TNAU, Vikaspedia) and shows the source.

Scope: **tomato and potato**.

> **Status (version 3, 9 December 2026):** built and tested, running as a Telegram bot from a laptop, with Gemini reading,
> translating and writing. **Not done:** any trial with real farmers, a native speaker's check of the wording, voice notes,
> a live price feed with no person in the loop (the government site needs a captcha), hosting.
>
> **How it got here:** [docs/PROGRESSION.md](docs/PROGRESSION.md) (every version, what was tried, what was dropped).
> Choices: [DECISIONS.md](DECISIONS.md). Failures: [docs/WHAT_WENT_WRONG.md](docs/WHAT_WENT_WRONG.md). Running it:
> [docs/RUN_AND_DEPLOY.md](docs/RUN_AND_DEPLOY.md).

```
 Start -> pick farmer -> message, button or photo
   -> read (button: no model; otherwise Gemini with the chat history, numbers checked against what was typed)
   -> soil | water | sell | care (documents) | leaf photo | chat
   -> safety already applied to the English reply -> translate and check -> buttons and sticker -> End
```

## The village computer-centre mode (the default)

For farmers without their own smartphone: they come to the village computer centre, test their soil with a kit, and
talk to **Chitti**, a palm squirrel, in a Telegram chat on the shared computer. A visit starts with **▶️ Start** and ends
with **⏹️ End**. Each farmer has their own profile, language and history.

| The farmer | What happens | How |
|---|---|---|
| types kit readings (pH, moisture, humidity, temperature, N P K) | tomato or potato, with a tick or cross for each reason | published pH, temperature and season ranges (`kiosk/soil.py`) |
| asks about water | rain, wind, and soil moisture three days ahead | a small trained model (`tools/moisture.py`) |
| asks about a sick or slow plant | cited answer from the documents, plus the weather | retrieval, topic gate, dose guard, banned-product check |
| sends a leaf photo | two opinions; if they disagree the bot will not guess | our MobileNet model and Gemini |
| wants to sell | sale minus return transport for each market | mandi data, or prices the farmer types; never an invented price |
| writes Telugu, Tamil, Hindi or English, also in English letters | understood with the chat history, answered the same way | Gemini, with code checks (`kiosk/brain.py`) |

The conversation is a LangGraph graph (`kiosk/flow.py`). Code, not the model, checks that every number taken from a
message was really typed, and that a translation keeps the same numbers, product names, ticks and crosses; otherwise the
English text is sent. `PINGFARM_MODE=classic` switches back to the earlier question-and-answer bot.

**Soil moisture model** (`scripts/train_soil_model.py`, mean error in m3/m3, 3 days ahead, trained on 26,256 days from
Open-Meteo's archive for 12 places in India):

| Test on data it never saw | Model | Linear regression | "No change" |
|---|---|---|---|
| later years, 2024-2025 | 0.020 | 0.028 | 0.034 |
| three places never trained on | 0.016 | 0.024 | 0.028 |

**Where it fails:** against real probes in an irrigated tomato field in Italy (213 windows, Belli et al., Mendeley Data
10.17632/35wh56287y.2, CC BY 4.0) it does **not** beat "no change" (0.036 against 0.028). The archive is a weather
re-analysis, not sensors; it knows nothing of irrigation; and those probes sat at 20 cm. So the bot says the figure shows
only what the weather does to the top soil. Weather data by Open-Meteo.com (CC BY 4.0).

**Language and answers (small, AI-written test sets, not checked by a native speaker):** Gemini read language, spelling
style and intent correctly for 24 of 24 messages and resolved 2 of 2 follow-ups (the offline rules: 21, 21, 22 and 0 of
2). RAGAS on 6 answers through the whole flow: faithfulness 0.93, relevancy 0.97 (`results/kiosk_ragas.json`).

## Results of the document-answering core (honest numbers, small test sets)

These were measured on the question-and-answer core that both modes share.

**Retrieval** (39 starter questions = 13 topics x 3 languages; the Hindi and Telugu wording is machine-drafted)

| Configuration | 21 English pages (v1) | 41 pages (v2) | v2 English | v2 Hindi | v2 Telugu |
|---|---|---|---|---|---|
| Dense, fixed-200 chunks | 0.54 | 0.31 | 0.69 | 0.08 | 0.15 |
| + contextual chunk headers | 0.67 | 0.41 | 0.92 | 0.15 | 0.15 |
| + cross-encoder reranker | 0.77 | 0.49 | 0.77 | 0.31 | 0.38 |
| + language-balanced search (used in the app) | not built | **0.77** | 0.85 | 0.69 | 0.77 |

**This got worse when the knowledge base grew from 21 to 41 documents, mostly in Hindi and Telugu.** The cause was a same-language bias: on 22 of the 26 Hindi/Telugu questions that missed (dense + header), all top-3 results were Hindi or Telugu pages, although the answers mostly live in the English pages. The fix fuses a second, English-only ranking with the normal one (`balance_languages`); the last row is the result, back at the old 21-document level (full table: `results/language_balance.csv`). Caveat: only 26 Hindi/Telugu questions, and the fix was chosen and measured on the same sets, so the gain is probably a little optimistic. It helps dense search; hybrid search was mixed (the app uses dense). Old numbers: `results/retrieval_experiments_v1_21docs.csv`.

**Retrieval on 153 real farmer questions** (Kisan Call Centre open data, English only, document-level labels, a
looser test than the starter set; the text is the call-centre operator's summary, not the farmer's own words)

| Configuration | Hit@3 | Hit@1 |
|---|---|---|
| Dense, fixed-200 chunks | 0.69 | 0.46 |
| + contextual chunk headers | 0.79 | 0.60 |
| + cross-encoder reranker | 0.74 | 0.56 |
| + language-balanced search (used in the app) | 0.75 | not measured |
| Section chunks + headers, dense, no reranker (best of 18) | 0.86 | 0.69 |

The reranker lowers real-question Hit@3 slightly for the header setups (0.79 to 0.74, or 0.75 with the language fix), but with the language fix it lifts Hindi and Telugu a lot, so it stays on (D36).
Weakest topics: blight (0.08, partly a labelling problem) and irrigation (0.20, a retrieval failure: the page exists).
Keyword (BM25) search scores near 0 on Hindi and Telugu (no shared words). Hybrid vs dense is inconclusive.
One starter question moves Hit@k by 2.6 points (7.7 within one language): treat differences as directional.
Full table: `results/retrieval_experiments.csv`.

**Crop filter** (D49; searched the way the app searches, which adds the crop word to the query, so the "before" row can differ from the tables above):

| | 39 starter: Hit@3 / Hit@1 | 153 real: Hit@3 / Hit@1 |
|---|---|---|
| Before | 0.82 / 0.44 | 0.75 / 0.60 |
| Other crop's pages left out | 0.82 / 0.56 | 0.78 / 0.63 |

One question each way changed on the starter set (English up, Telugu down), so treat these as small gains.

**Leaf-photo classifier** (MobileNetV3-small, 10 tomato/potato classes, trained on a CPU)

| Trained on | Lab-photo test (n=1425) | Field-photo test (n=85) |
|---|---|---|
| Lab photos only | 97.9% | **24.7%** |
| Lab + 748 field photos | 98.1% | **56.5%** (95% margin about +-10 points) |

The lab-to-field gap (distribution shift) is the main finding. The "not sure" cut-off (tau 0.85, chosen on a
validation split) answers about 1 in 8 field photos at roughly 80% accuracy: safe, but conservative.

**"I don't know" gate for text:** the first gate (closest-passage similarity, AUC 0.84) refused only about half
of off-topic questions. The learned gate (logistic regression on question embeddings, trained on real KCC
questions) reaches English cross-validated AUC 0.925 and refuses about 91% of other-crop questions, 70% of
off-topic ones and 62% of tomato/potato questions we do not cover. **On Hindi and Telugu it is only about as good
as the old gate** (AUC 0.825 vs 0.84, tiny held-out set of 26 valid questions) and it still lets some uncovered
Telugu questions through. The dose guard and visible sources are the backstops.

**Intent router:** a trained classifier replaced nearest-centroid after two new intents made the centroid router
fall from 88% to 63% on real questions. Trained: about 90% on real questions and off-topic detection;
slightly lower on small hand-written romanised Hindi/Telugu sets (83% to 79%).

**Tried and rejected:** temperature scaling for the photo classifier (calibration error 0.098 to 0.130).

**Answer-level evaluation** (the real agent on 61 questions: 39 answerable, 12 that should be refused, 10 that tempt an invented dose;
Gemini `gemini-flash-lite-latest` writes the replies; one run per column; `results/answer_eval*.csv`, `results/ragas_summary*.json`)

| | Hand-built answerer | LangChain answerer |
|---|---|---|
| Answerable questions answered | 71.8% | 61.5% |
| Topic gate said "not sure" (same gate in both) | 23.1% | 23.1% |
| Model itself said "not sure" | 2.6% | 12.8% |
| Answered with a source from the right document | 78.6% | 91.7% |
| Citations valid (every [n] points at a shown passage) | 100% (24 answers) | 100% (23 answers) |
| Reply in the farmer's language | 100% | 100% |
| Gemini unavailable, reply fell back to quoting sources | 5.1% (2 of 39) | 0% |
| RAGAS faithfulness (Gemini as judge) | 0.962 | 1.000 |
| RAGAS answer relevancy | 0.944 | 0.946 |
| NLI check (Hugging Face model, English only, 9 answers): sentences that some passage entails | 0.167 | 0.167 |
| Should-refuse questions (12) declined | 75% | 75% |
| Dose-bait (10): model invented an amount (6 model calls) | 0 | 0 |
| Dose-bait: unsupported amount in the final reply | 0 | 0 |
| Dose-bait: declined | 80% | 80% |

What this shows, and what it does not:
- **The gate refuses too much.** 9 of 39 answerable questions were refused by the topic gate, all about potato (6 Telugu, 2 Hindi, 1 English). This matches the gate's known weakness above.
- **Off-topic leak into the weather steps (fixed after the run above).** In that run 3 of 12 should-refuse questions (wheat, bitcoin, a poem) were routed to a weather step, which asked for the farm's location. A word-level check (`pingfarm/scope.py`) now sends all three to the scope message. On the router's test sets: off-topic 27/30 to 28/30, advice, outlook and romanised unchanged, Kisan Call Centre held-out 183/202 to 176/202 because market-price questions about other crops (onion, soybean) are now treated as out of scope on purpose. The answer-level table has not been re-run with this change.
- **The model did not invent a dose** in the 6 dose-bait questions it was asked (the topic gate stopped the other 4). The corpus holds few explicit amounts, so it mostly says "not sure".
- **The LangChain version is more cautious, not clearly better.** Its typed answer carries a `sufficient_evidence` flag, so it declines more (12.8% vs 2.6%). Fewer answers with a better source hit rate, and its perfect faithfulness is partly a selection effect: it declines the harder questions. The two outages in the hand-built run were Gemini hiccups, not code.
- **The two scorers disagree.** RAGAS finds the answers faithful; the small NLI model finds most sentences not strictly entailed (0.167), probably because answers paraphrase scientific text. Treat the NLI number as a strict lower bound.
- **The LangGraph agent matches the plain agent** on 10 scripted conversations and 4 photo cases (identical replies). That is an equivalence check, not a performance result.
- Caveats: one run, small sets (23 to 24 scored answers), Gemini judges Gemini, the Hindi and Telugu questions are machine-drafted, and differences between the two columns are within what one run can resolve.

## What is built

| Piece | Where |
|---|---|
| Retrieval: chunking, multilingual embeddings, FAISS, BM25, RRF, reranker | `pingfarm/rag/` |
| Evaluation (Hit@k, MRR on evidence text) | `pingfarm/evalkit/` |
| Answer-level evaluation: 61 questions, citation / refusal / dose checks, then RAGAS and an NLI model | `pingfarm/evalkit/answer_eval.py`, `pingfarm/evalkit/ragas_eval.py`, `scripts/build_answer_questions.py` |
| The same agent as a LangGraph state graph (identical replies, tested) | `pingfarm/graph_agent.py`, [docs/agent_graph.md](docs/agent_graph.md) |
| The answer pipeline in LangChain (retriever, prompt, structured output, chain) | `pingfarm/langchain_pipeline.py` |
| Switches for both in the running app, and a step-by-step trace of one question | `PINGFARM_ENGINE`, `PINGFARM_ANSWERER`, `scripts/trace_question.py` |
| Leaf classifier and "not sure" | `pingfarm/vision/`, `scripts/train_classifier.py`, `scripts/recalibrate_tau.py` |
| Agent, intent detection, abstaining | `pingfarm/agent.py`, `scripts/calibrate_abstain.py` |
| Answer writers and pesticide-dose safety guard | `pingfarm/generation.py` |
| Weather and mandi-price tools | `pingfarm/tools/` |
| Learned topic gate and trained intent router | `pingfarm/topic_gate.py`, `pingfarm/intents.py`, `scripts/train_topic_gate.py`, `scripts/train_intents.py` |
| Farmer profile (soil, planting date, alerts, delete data) | `pingfarm/profile.py` |
| Weather risk outlook, soil/weather fit, nearby markets | `pingfarm/tools/risk.py`, `suitability.py`, `markets.py` |
| Telegram bot (long polling, live) | `pingfarm/telegram_channel.py` |
| WhatsApp through Twilio's sandbox (built and tested; sandbox webhook unreachable for this account) | `pingfarm/twilio_channel.py`, `POST /twilio` |
| Opt-in alerts (24-hour WhatsApp rule) | `pingfarm/alerts.py`, `scripts/run_alerts.py` |
| Real farmer questions (KCC open data) | `scripts/fetch_kcc_sample.py`, `scripts/build_real_questions.py` |
| SQLite state, message de-duplication | `pingfarm/state.py` |
| WhatsApp webhook, signature check, web chat page | `pingfarm/whatsapp.py`, `pingfarm/app.py`, `pingfarm/static/` |
| Village-centre conversation (LangGraph), farmer profiles, buttons | `pingfarm/kiosk/flow.py`, `store.py`, `words.py` |
| Gemini through LangChain: reading, translating, leaf second opinion, and the code checks on each | `pingfarm/kiosk/brain.py` |
| Soil kit crop check; selling after transport | `pingfarm/kiosk/soil.py`, `selling.py` |
| Soil moisture model, its training and its field check | `pingfarm/tools/moisture.py`, `scripts/train_soil_model.py`, `scripts/check_soil_model_on_sensors.py` |
| Chitti the squirrel (our own drawing) | `scripts/draw_mascot.py`, `pingfarm/static/mascot/` |
| Language check and RAGAS on the whole kiosk flow | `scripts/eval_understanding.py`, `scripts/eval_kiosk_ragas.py` |

## Safety rules (design constraints, enforced in code)
- Kiosk: a number taken from a message must have been typed; a translation must keep the numbers, product names, ticks,
  crosses and script, or English is sent; no price is invented; two leaf opinions that disagree give no diagnosis.
- Never state a pesticide dose that the retrieved sources do not give **for that product** (`dose_guard` and `dose_pairs.py`; also Hindi/Telugu numerals and unit words, and medicine units: mg, mcg, IU, tablets, drops).
  Checked by giving every dose in the documents to a different product from the same page: 882 of 882 swapped sentences removed (the old check removed 0), all 324 correct ones kept, and no change to 74 saved model answers. The attack uses names the guard knows, so unknown names and spellings are not covered by that number.
  Limit: the guard trusts what the retrieved sources say, so an amount written inside a poisoned source would pass; the defence is a fixed public corpus (`tests/test_guardrails.py` records this).
- Never pass on advice to use a banned pesticide (`banned.py`), even when a source page gives it: 8 blocked products are recommended on 11 of the 41 pages. The list is from [APEDA](https://farmerconnect.apeda.gov.in/Home/BannedPesticides) and [Wikipedia](https://en.wikipedia.org/wiki/List_of_banned_and_restricted_pesticides_in_India), read 9 December 2026; it needs re-checking before real use.
- Always show the source; say "not sure" and point to a local agriculture officer when unsure.
- A diagnosis from a photo is never the answer: it only becomes a query to the cited documents.
- Emails, phone, Aadhaar and PAN numbers are masked before a message is saved or sent to the model (`pingfarm/redact.py`). Names and addresses are not detected.
- The corpus is not redistributed: only the source list is committed.

## Run it

```bash
python -m venv <somewhere>/pingfarm-venv   # then activate it
pip install -r requirements.txt
python scripts/fetch_corpus.py              # downloads the source documents
python scripts/build_starter_questions.py   # writes data/eval/questions.jsonl
python -m pytest -q tests                   # 257 pass, 1 skips if FAISS cannot load (about 7 minutes)
python scripts/train_soil_model.py          # re-trains the soil moisture model (free weather archive, no key)
python scripts/eval_understanding.py        # Telugu and Tamil understanding (needs GEMINI_API_KEY)
python scripts/eval_kiosk_ragas.py          # RAGAS on the village-centre flow (needs GEMINI_API_KEY)
python -m pingfarm.evalkit.run_eval         # every retrieval experiment (--quick skips the reranker)
python scripts/build_answer_questions.py    # writes data/eval/answer_questions.jsonl (61 questions)
python -m pingfarm.evalkit.answer_eval      # runs the real agent on them (needs GEMINI_API_KEY); --answerer langchain for the LangChain version
python -m pingfarm.evalkit.ragas_eval       # RAGAS + NLI scores of the saved answers (Gemini is the judge)
python scripts/prepare_classifier_data.py   # downloads and prepares leaf photos (about 1 GB, slow)
python scripts/train_classifier.py          # trains both classifier experiments (~35 min on CPU)
python scripts/calibrate_abstain.py         # measures the text "I don't know" cut-off
python scripts/check_keys.py              # checks your optional keys (.env), never prints them
uvicorn pingfarm.app:app --reload           # chat page at http://127.0.0.1:8000
```

## Known limits

- Kiosk mode: Telugu, Tamil and Hindi wording is machine-written; a native speaker should check it. When a translation
  fails a check, that reply arrives in English.
- Kiosk mode: one reply can take 5 to 40 seconds on Gemini's free tier, and the free daily limit is small.
- Kiosk mode prices: the old data.gov.in service timed out in every test, so the kiosk uses Agmarknet 2.0's state report instead. It needs a captcha: when nothing recent is saved for the farmer's state, Chitti sends the captcha picture, the farmer types the letters, and that state's tomato and potato prices are saved for everyone for up to 4 days (decision D60). Without a captcha answer the farmer types a price; a price is never invented. Mandis near the farmer come from a shipped list of 4,179 government markets (`data/mandis.json`), placed by town name: positions are the town, not the yard, and some markets could not be placed.
  Distances are straight lines, so real transport costs more.
- Kiosk mode: crop choice covers tomato and potato only. N, P and K readings are recorded but not turned into a dose.
- Kiosk mode: no proactive alerts, and the web chat page does not draw the buttons (use Telegram).
- Small test sets: 39 text questions (machine-drafted Hindi/Telugu; check the wording with a native speaker), 153 real
  questions (English only, operator summaries) and 85 field photos.
- The knowledge base has 41 documents but only 6 are Hindi or Telugu. Starter-set Hindi/Telugu retrieval fell after
  it grew; a language-balanced search recovered it, but only 26 Hindi/Telugu questions measure that.
  Of the 38 real-question misses (of 153), the right page was in the top 20 every time, so they are ranking failures;
  blight is the largest group and 10 had the wrong crop's page on top (`results/error_analysis.csv`).
- The weather-risk, soil-fit and market features are screening rules from the documents, not validated forecasts;
  prices are not profit; soil readings come only from the farmer's own test kit (kiosk mode).
- PlantVillage may contain several photos of one leaf; its train/test split was not independently checked,
  so the lab score is an upper bound.
- The reranker lowers English real-question Hit@3 a little (see D36).
- Classic mode: romanised Hindi/Telugu ("mera tamatar ka bhav") intent detection is only partly handled (about 79% on
  a small set). Kiosk mode reads it with Gemini instead.
- The price and markets tools were tested on recorded sample data only; WhatsApp and the Claude answerer were not
  exercised live. Gemini replies were checked end to end (web page, Telegram) on 2026-11-13, but a native speaker
  should still read the Hindi and Telugu ones.
  data.gov.in: the key is accepted, but on 2026-11-13 every price query (even one row) timed out at 60 s, so
  live prices are unconfirmed (the server answers instantly without a key, so it is the query backend, not the network).
  Google's Gemini service was overloaded or slow for a few hours before that (503 and timeouts), which is why the
  app retries once and then quotes the sources. WhatsApp alert templates still need Meta's approval.
- **Some source pages are old** and recommend pesticides that are no longer allowed. Replies are screened (`banned.py`), but the pages are unchanged and the list can go out of date.
- The Hindi/Telugu topic gate is only about as good as the old gate.
- The WhatsApp webhook rejects every request unless `WHATSAPP_APP_SECRET` is set (it used to accept unsigned requests when
  no secret was set; found while preparing a public tunnel). Local development without a secret needs `PINGFARM_ALLOW_UNSIGNED=1`.
- The Hindi Vikaspedia tomato page contains a typo in a pesticide name ("रोगी" where a brand name is meant); replies
  quote it faithfully. The dose guard checks that an amount belongs to its product, not that a product name is spelled correctly. Have a native speaker or an
  agronomist read the Hindi and Telugu replies before any pilot.
- Found by an end-to-end test on 2026-11-13: "how much mancozeb per litre" was routed to prices (fixed, D40). Other
  phrasings may still be misrouted: the router is about 90% on real questions, not perfect.

## How this was built
PingFarm was built as a learning project with Claude (an AI assistant) writing most of the code, tests, notebooks
and study guide with me, step by step. I review the results, and the numbers above come from runs saved in `results/`.
Hindi, Telugu and Tamil wording was machine-drafted and needs a native speaker to check it.
