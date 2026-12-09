# How PingFarm changed: every version, what we tried, and what we dropped

The dates are the dates in the git history. Numbers come from `results/` or from runs recorded in `DECISIONS.md`.
Nothing from an earlier version is deleted here: it is how the current one makes sense.

## The versions at a glance

| Version | When | What it was | Who it was for |
|---|---|---|---|
| 0. The plan | Sept 2026 | Notes: a WhatsApp assistant in four languages with voice notes | A farmer with a phone |
| 1. First working bot | 19 Oct | Search over 21 documents, photo model, safety guard, web page | The same |
| 2. Real questions | 24 Oct to 2 Nov | 41 documents, real farmer questions, learned gates, weather and market tools, Gemini | The same |
| 2.1 On a real phone | 13 Nov | Telegram, after WhatsApp could not deliver | The same |
| 2.2 Measured and compared | 21 Nov | Answer-level tests, RAGAS, LangGraph and LangChain versions | The same |
| 2.3 Hardening | 8 and 9 Dec | Crop filter, product-aware dose guard, banned pesticides, masking | The same |
| **3. Village computer centre (current)** | 9 Dec | One shared computer, many farmers, buttons, Chitti, Telugu and Tamil, soil kit, selling, a trained soil moisture model | **A farmer without a smartphone** |

Version 2.3 is still in the code: set `PINGFARM_MODE=classic`.

## Version 0: the plan (September 2026)

Written down before any code (`PingFarm_Project_Notes.pdf`): WhatsApp; Hindi, Telugu, Tamil and English; voice notes;
Claude writing the answers; weather, prices and soil data; 100 to 200 questions and photos collected by us; a farmer
pilot. **Still not done today:** voice notes, self-collected data, a pilot.

## Version 1: the first working bot (19 October)

| Tried | What happened | Result |
|---|---|---|
| Cut documents into plain chunks | Tomato questions pulled potato pages | Added a header naming crop and disease to every chunk |
| Keyword search and hybrid search | Near zero for Hindi and Telugu | Search by meaning only |
| Photo model trained on lab photos | 97.9% on lab photos, 24.7% on field photos | Mixed in 748 field photos: 56.5% |
| Aim for 90% accuracy on answered photos | Not reachable, fell back silently | A reachable 80% target, recorded |
| "Not sure" when the closest passage is too far | Refused only about half of off-topic questions | Replaced in version 2 |
| Crop name added to the search words | "Capital of France" got tomato blight text | The refusal check reads the farmer's own words |

Starter test (39 questions): right passage in the top 3 for 0.77.

## Version 2: real questions and more features (24 October to 2 November)

| Tried | What happened | Result |
|---|---|---|
| Grow the library from 21 to 41 documents | Hindi retrieval fell from 0.69 to 0.15 | Found the cause: same-language bias. A second English-only ranking: back to 0.77 overall |
| Test on 153 real Kisan Call Centre questions | A harder, fairer test than our own | Headers 0.79; all 38 later misses had the right page in the top 20 |
| Learned "can we answer this?" gate | English AUC 0.925 (was 0.84); Hindi and Telugu 0.825 | Kept; still refuses too much for potato |
| Add two intents to the simple router | Fell from 88% to 63% on real questions | Trained classifier, about 90% |
| Temperature scaling for the photo model | Made calibration worse (0.098 to 0.130) | Rejected |
| Claude as the writer | Would cost money | Gemini free tier; the Claude writer exists and was never run live |
| One fixed Gemini model name | 404 retired, then 503 overloaded | A list of models, a retry, then quote the sources |
| Weather risk, soil fit, markets, alerts | Built as screening rules from the documents | Labelled as rules, not forecasts. SoilGrids was unreachable |

## Version 2.1: getting onto a phone (13 November)

| Tried | What happened | Result |
|---|---|---|
| Meta WhatsApp Cloud API | Replies accepted, never delivered (business not verified; no India in the form) | Code kept |
| Saying "delivered" after HTTP 200 | It was wrong | Delivery reports are logged; notes corrected |
| Twilio WhatsApp sandbox | Its webhook setting was unreachable for this account | Code kept |
| **Telegram** | A reply on a real phone within minutes | The channel since then |
| "How much mancozeb per litre" | Answered with market prices | Dose examples added, router retrained |
| "Attach, then Location" shown on Telegram | A WhatsApp habit | A village name can be typed |

The long story: [WHAT_WENT_WRONG.md](WHAT_WENT_WRONG.md).

## Version 2.2: measuring the answers (21 November)

61 questions (39 answerable, 12 to refuse, 10 tempting an invented dose). Hand-built writer: 71.8% of answerable
questions answered, RAGAS faithfulness 0.962. LangChain writer: 61.5% answered, faithfulness 1.000, because it declines
more. The LangGraph version gave identical replies. Verdict then: the frameworks were comparisons, not improvements, so
the hand-built versions stayed the default.

## Version 2.3: hardening (8 and 9 December)

| Found | Why it mattered | Fix | Evidence |
|---|---|---|---|
| Right page found, then reranked away for a potato page | A tomato early blight question got "not sure" | Leave out the other crop's pages | 153 real: top 3 0.75 to 0.78 |
| The dose guard let a right number sit on the wrong product | Harmful | Tie each amount to its product | Swaps caught: 0 of 882, then 882 of 882 |
| Official pages recommend banned pesticides | A faithful answer can be harmful | Screen every reply in code | 11 of 41 pages affected |
| Off-topic messages reached the weather step | Odd replies | A word check before that step | Three known leaks closed |
| Windows blocked the FAISS file | Search stopped | Exact search in NumPy | Same results |

## Version 3: the village computer centre (9 December)

### Why the project changed

The earlier bot answered questions. It assumed the farmer had a smartphone and knew what to ask. The new idea starts
from a place and a journey: farmers come to the village computer centre, test their soil, and are helped from choosing
a crop to selling it.

### What changed

| Before (2.3) | Now (3) |
|---|---|
| One chat is one farmer | One shared computer, a profile per farmer, Start and End |
| Typed questions only | Big buttons, stickers of Chitti the squirrel |
| English, Hindi, Telugu; keyword rules for the farmer's details | Plus Tamil and English-letter typing; Gemini reads each message with the chat history |
| No soil readings | Soil test kit readings |
| "Soil and weather fit" note | Tomato against potato, a tick or cross per reason |
| Weather: spray or not, disease risk | Plus wind, and soil moisture three days ahead from a trained model |
| List of nearby mandi prices | Money left after transport, there and back; typed prices when the service is down |
| Leaf photo: one model | Two opinions; disagreement means no guess |
| LangGraph and LangChain as optional comparisons | The conversation runs on LangGraph; reading and translating use LangChain |

Unchanged and reused: the documents, retrieval, reranker, topic gate, dose guard, banned-product check, masking.

### What we tried and did not use

| Idea | Why not |
|---|---|
| A model that picks the crop from kit readings | No real record links readings to how a crop then did |
| Kaggle "crop and soil" data | No tomato or potato in it; the numbers look generated |
| Kaggle potato and tomato photos | A copy of part of PlantVillage, already used; licence unknown |
| Training the moisture model on the Italian field sensors | Only 213 windows from one irrigated field; it lost to "no change" |
| An invented price when the service is down | Could send a farmer on a costly trip |

### The trained model

Gradient boosted trees predicting the change in top-soil moisture over three days, 26,256 training days from 12 places.

| Average error (moisture points) | Model | Linear regression | "No change" |
|---|---|---|---|
| Later years | 2.0 | 2.8 | 3.4 |
| Places never seen | 1.6 | 2.4 | 2.8 |
| Real probes, irrigated field in Italy | **3.6, a failure** | not run | 2.8 |

### What broke on the first live runs, and the fix

| Broke | Fix |
|---|---|
| A translation turned a tick into a cross | Ticks and crosses must match or English is sent |
| A translation added greetings and a new sentence | Stricter instructions; length and fact checks |
| A translation returned only the example and dropped the question | It must not be much shorter than the original |
| A Tamil farmer got Hindi (some source pages are Hindi) | Answer in English first, then translate; check the script |
| "I have 5 quintals" read as a market price | A price needs "per" or a distance |
| A typed market line was treated as a crop question | Read plainly typed lines without the model |
| "Tomato fits better" from the month alone | No verdict without pH or weather |
| "Alerts on" promised alerts a shared computer cannot send | Say so instead |
| The privacy page still said photos stay on our server | Corrected: Gemini now sees them |
| Soil readings typed as bare numbers (`6.8,30,60,28 loamy`) were dropped, and the reply only said "pH not given" | Read a bare list in the order of the bot's own example when every value is possible, and read the numbers back in the reply |
| An edit script broke one line of code | Caught by the full test run before committing |

### Tested, and not tested

Gemini read 24 of 24 test messages correctly (language, spelling style, intent) and 2 of 2 follow-ups; the offline rules
21, 21, 22 and 0. RAGAS on 6 answers: faithfulness 0.93, relevancy 0.97. **Not tested:** any real farmer; any native
speaker; any real farmer's leaf photo (three web photos were tried on 10 December through the live models: our model was not sure on all three and Gemini named one disease, early blight, for the first; three photos prove nothing about accuracy); live mandi
prices (the service timed out). The version 2.3 answer evaluation was not repeated.
