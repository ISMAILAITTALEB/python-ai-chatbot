# Nova — Python AI Chatbot 🤖

**Nova** is an AI portfolio assistant for **Ismail Ait taleb**. Recruiters and
visitors can ask about his skills, projects, education, internship
availability and contact info — in **English, French or Darija** — plus basic
programming questions, small talk and jokes.

The brain is **real NLP in pure Python**: a TF-IDF + cosine-similarity intent
classifier trained on hand-written intents. **No external AI API, no API key,
no heavy ML dependency** — and the same algorithm is ported to JavaScript so
the chat UI also works standalone (e.g. GitHub Pages) with identical behaviour.

## How the AI works

```
user message
   │
   ▼
normalize ── lowercase, strip accents ("compétences" → "competences")
   │
   ▼
tokenize ─── stopword removal, FR/Darija synonym canonicalization
   │          ("projets"→project, "stage"→internship, "salam"→hello),
   │          light stemming, word bigrams ("backend_skills")
   ▼
TF-IDF vector ── sublinear TF × smoothed IDF, L2-normalized
   │
   ▼
cosine similarity vs every training pattern + intent centroid
   │          score = 0.65 × nearest-pattern + 0.35 × centroid
   ▼
best intent if confidence ≥ 0.22, otherwise a friendly fallback
   │
   ▼
entity extraction (project names, technologies) · session context
("tell me more", "and the link?") · response variation · quick replies
```

- **35 intents · 395 training patterns** in [`data/intents.json`](data/intents.json)
- **Holdout evaluation**: stratified 25% of patterns held out unseen →
  **73.0% accuracy** on 100 unseen phrases (`python -m chatbot.evaluate`).
  At runtime the model trains on 100% of patterns, so known phrasings score
  near-perfect confidence.

## Demo questions to try

| English | Français | Darija |
|---|---|---|
| Who is Ismail? | Qui est Ismail ? | Chkoun Ismail? |
| What are his skills? | Quelles sont ses compétences ? | Chnou kay3ref? |
| Show me his projects | Montre-moi ses projets | Ach bna? |
| Is he available for an internship? | Il cherche un stage ? | Kay9elleb 3la stage |
| Why should we hire him? | Pourquoi le recruter ? | 3lach nkhdmouh? |
| Tell me about Bookora | — | — |
| How do you work? | Comment tu fonctionnes ? | Kifach khdam? |
| Tell me a joke | Raconte une blague | Gol liya nokta |

Then try follow-ups: **"tell me more"**, **"and the link?"**

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Web app (chat UI + API + Swagger docs)
uvicorn app.main:app --reload
# → http://127.0.0.1:8000        chat UI
# → http://127.0.0.1:8000/docs   Swagger API docs

# Terminal chatbot (same engine)
python chat.py

# Model evaluation (holdout accuracy)
python -m chatbot.evaluate

# Tests
pytest -q
```

The chat UI ([`static/index.html`](static/index.html)) is a single
self-contained file: open it directly or host it on GitHub Pages and Nova
still works, using the embedded JavaScript port of the engine. When the
FastAPI backend is reachable it uses `POST /api/chat` instead (badge in the
header shows which engine answered).

After editing `data/intents.json` or engine constants, re-embed the data
into the UI:

```bash
python scripts/build_static.py
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Chat UI |
| `GET` | `/api/health` | Status + model stats (intents/patterns/vocabulary) |
| `POST` | `/api/chat` | `{message, session_id}` → `{reply, intent, confidence, suggestions, entities, session_id}` |
| `GET` | `/api/intents` | Intent tags the model knows |
| `GET` | `/api/history/{session_id}` | Stored conversation (SQLite) |
| `GET` | `/api/stats` | Session/message counts + top intents |

Conversation history is stored in SQLite (`nova.db`, path configurable via
`NOVA_DB_PATH` — see `.env.example`).

## Project structure

```
python-ai-chatbot/
├── chatbot/
│   ├── engine.py      # TF-IDF classifier, entities, context, responses
│   └── evaluate.py    # holdout accuracy evaluation
├── app/
│   ├── main.py        # FastAPI app (chat UI + REST API)
│   └── database.py    # SQLite conversation history
├── data/
│   └── intents.json   # 35 intents · 395 patterns (EN/FR/Darija)
├── static/
│   └── index.html     # standalone chat UI + JS port of the engine
├── scripts/
│   └── build_static.py# embeds intents/constants into the UI
├── tests/             # pytest: engine classification + API
├── chat.py            # terminal chatbot
└── requirements.txt
```

## Stack

Python 3.12 · FastAPI · Uvicorn · Pydantic · SQLite · Pytest · vanilla
HTML/CSS/JavaScript (standalone UI). The NLP engine itself uses only the
Python standard library.

## About Ismail

2nd-year OFPPT Développement digital Full Stack student at ISGI Casablanca.
Skills: React, Laravel, Node.js, Python, MySQL, MongoDB, Docker, Git.
Projects: ShopHub, Bookora, FlowBoard, DevTasks, Multi-CRM and more —
[github.com/ISMAILAITTALEB](https://github.com/ISMAILAITTALEB).
Looking for a **6-week PFE internship in Casablanca from 18 January 2027**.
Contact: aittalebismail14@gmail.com ·
[LinkedIn](https://www.linkedin.com/in/ismail-ait-taleb-299803299/)
