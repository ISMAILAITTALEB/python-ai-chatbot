"""
Nova's brain — a TF-IDF + cosine-similarity intent classifier in pure Python.

No external AI API and no heavy ML dependency: the same algorithm is ported
to JavaScript in static/index.html so the chat also works standalone
(GitHub Pages / preview file) with identical behaviour.

Pipeline
--------
message -> normalize (lowercase, strip accents) -> tokenize -> stopwords
        -> TF-IDF vector -> cosine similarity vs every training pattern
        -> best intent (if confidence >= threshold) else fallback

On top of classification the engine adds:
  * entity extraction   (project names, technologies)
  * session context     (follow-ups like "tell me more", "and the link?")
  * response variation  (random pick among the intent's responses)
  * quick-reply suggestions per intent
"""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "intents.json"

STOPWORDS = {
    # English
    "the", "a", "an", "is", "are", "was", "were", "do", "does", "did", "i",
    "you", "he", "she", "it", "we", "they", "me", "my", "your", "his", "her",
    "to", "of", "in", "on", "for", "and", "or", "with", "about",
    "could", "would", "please", "tell", "give", "show",
    "this", "that", "am", "be", "have", "has",
    # note: question words (what/who/how/...) are KEPT — they are useful
    # intent features ("how do you work" vs "what are his skills")
    # French
    "le", "la", "les", "de", "des", "du", "un", "une", "est", "sont", "je",
    "tu", "il", "elle", "nous", "vous", "ils", "mon", "ma", "mes", "ton",
    "ta", "tes", "son", "sa", "ses", "et", "ou", "pour", "avec", "sur",
    "dans", "que", "qui", "quoi", "comment", "quand", "ou", "pourquoi",
    "moi", "lui", "ce", "cette", "au", "aux", "en", "par", "pas", "plus",
}

PROJECT_ENTITIES = {
    "shophub": "project_shophub",
    "bookora": "project_bookora",
    "flowboard": "project_flowboard",
    "devtasks": "project_devtasks",
    "crm": "project_crm",
}

TECH_ENTITIES = [
    "react", "laravel", "node", "python", "mysql", "mongodb", "docker",
    "javascript", "php", "fastapi", "postgresql", "git", "websockets",
]

# Follow-up phrases resolved from session context instead of classification.
MORE_PHRASES = {
    "tell me more", "more", "more details", "details", "continue",
    "and then", "go on", "dis m en plus", "plus de details", "zid",
    "kammel", "oui", "yes", "ok", "okay",
}
LINK_PHRASES = {
    "link", "the link", "and the link", "url", "lien", "le lien",
    "et le lien", "lien dyalou", "where", "fin",
}

# Extra detail appended when the user asks "tell me more" after an intent.
MORE_DETAILS = {
    "projects": "Each project has a public GitHub repo and most have a live demo. The CRM is fully deployed (Vercel + Railway), FlowBoard is real-time over WebSockets, and DevTasks has 45 tests at 95.6% coverage. Ask me about any project by name!",
    "skills": "He also does JWT authentication, REST API design, Swagger docs, drag-and-drop UIs, real-time WebSockets, and automated testing with Jest, PHPUnit and Pytest. Design-wise he likes minimal navy/blue professional dashboards.",
    "internship": "The internship is a 6-week PFE (final-year project) starting 18 January 2027 in Casablanca. He's looking for a team where he can contribute real full-stack work — React/Laravel/Node/Python — and learn professional workflows.",
    "who_is_ismail": "He built 10+ projects in a short time, all public on GitHub with live demos, and he communicates in English, French and Darija. His goal: a PFE internship in Casablanca from 18 January 2027.",
    "best_project": "ShopHub details: 24 products with real photos, 30 seeded orders, reviews, stock management in DB transactions, admin dashboard with revenue charts, 10 backend tests (39 assertions).",
    "experience": "His projects include production concerns: auth with roles, ownership scoping, validation, rate limiting, tests, CI-style verification and real deployments — good preparation for a professional team.",
    "hire_why": "Concrete proof: DevTasks 45 tests / 95.6% coverage, Bookora availability logic with overlap tests, FlowBoard WebSocket integration tests, CRM live on Vercel + Railway with a real PostgreSQL database.",
}

LINK_DETAILS = {
    "projects": "GitHub: github.com/ISMAILAITTALEB — every project repo is there with its live demo link in the About section.",
    "project_shophub": "Live demo: ismailaittaleb.github.io/shophub-react-laravel-mysql · Code: github.com/ISMAILAITTALEB/shophub-react-laravel-mysql",
    "project_bookora": "Live demo: ismailaittaleb.github.io/bookora-booking-system · Code: github.com/ISMAILAITTALEB/bookora-booking-system",
    "project_flowboard": "Live demo: ismailaittaleb.github.io/flowboard-realtime · Code: github.com/ISMAILAITTALEB/flowboard-realtime",
    "project_devtasks": "Live explorer: ismailaittaleb.github.io/devtasks-rest-api · Code: github.com/ISMAILAITTALEB/devtasks-rest-api",
    "project_crm": "Live CRM: multi-crm-dashboard.vercel.app · Portfolio: ismail-portfolio-dun.vercel.app",
    "github": "github.com/ISMAILAITTALEB",
    "linkedin": "linkedin.com/in/ismail-ait-taleb-299803299",
    "contact": "Email aittalebismail14@gmail.com · LinkedIn linkedin.com/in/ismail-ait-taleb-299803299 · GitHub github.com/ISMAILAITTALEB",
    "internship": "To discuss the internship: aittalebismail14@gmail.com or LinkedIn linkedin.com/in/ismail-ait-taleb-299803299",
}


def normalize(text: str) -> str:
    """Lowercase + strip accents so 'compétences' == 'competences'."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text


# Cross-language synonym canonicalization: French/Darija keywords are mapped
# to a canonical English token so "ses projets" and "his projects" land in
# the same region of the TF-IDF space. Applied to training patterns AND
# user queries (and mirrored in the JavaScript port).
SYNONYMS = {
    "projets": "project", "projet": "project", "projects": "project",
    "competences": "skills", "competence": "skills", "skill": "skills",
    "stage": "internship", "stagiaire": "internship",
    "etudes": "education", "formation": "education", "ecole": "education",
    "contacter": "contact", "coordonnees": "contact", "ntasel": "contact",
    "recruter": "hire", "embaucher": "hire", "nkhdmouh": "hire",
    "salaire": "salary", "salariales": "salary",
    "profil": "profile", "chkoun": "who", "houwa": "is",
    "kay9elleb": "looking", "bgha": "want", "kay3ref": "know",
    "chnou": "what", "ach": "what", "kifach": "how", "fin": "where",
    "imta": "when", "3lach": "why", "ch7al": "howmuch",
    "blague": "joke", "nokta": "joke", "merci": "thanks",
    "choukran": "thanks", "bonjour": "hello", "salut": "hello",
    "salam": "hello", "ahlan": "hello", "labas": "hello",
    "kidayer": "hello", "kidayr": "hello",
    "revoir": "bye", "bslama": "bye", "bientot": "bye",
    "aide": "help", "lien": "link", "dyalou": "his",
    "saken": "located", "habite": "located", "ville": "city",
    "langues": "languages", "parle": "speak", "parlees": "spoken",
    "anglais": "english", "francais": "french",
    "meilleur": "best", "ahsen": "best", "points": "strengths",
    "forts": "strengths", "disponibilite": "availability",
    "commencer": "start", "bda": "start", "y9der": "can",
    "connait": "know", "savoir": "know", "technologies": "skills",
    "realisations": "project", "bna": "built", "khdem": "worked",
    "age": "age", "omrou": "age", "3omrou": "age",
    "donnees": "database", "bases": "database",
    "reservation": "booking", "boutique": "store",
    "ligne": "online", "temps": "time", "reel": "real",
    "fonctionnes": "work", "khdam": "work", "ia": "ai",
}


def _stem(token: str) -> str:
    """Very light stemming: plural -s and -ing/-ed suffixes."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", normalize(text))
    unigrams = []
    for t in tokens:
        if t in STOPWORDS:
            continue
        t = SYNONYMS.get(t, t)
        unigrams.append(_stem(t))
    # Word bigrams as extra features ("backend skills", "front end",
    # "good afternoon") — they sharpen short-phrase classification.
    bigrams = [f"{a}_{b}" for a, b in zip(unigrams, unigrams[1:])]
    return unigrams + bigrams


class TfidfClassifier:
    """TF-IDF vectorizer + cosine-similarity nearest-pattern classifier."""

    def __init__(self, intents: list[dict]):
        self.intents = intents
        self.docs: list[tuple[str, list[str]]] = []  # (tag, tokens)
        for intent in intents:
            for pattern in intent["patterns"]:
                tokens = tokenize(pattern)
                if tokens:
                    self.docs.append((intent["tag"], tokens))
        # Inverse document frequency with smoothing: ln((1+N)/(1+df)) + 1
        n = len(self.docs)
        df: Counter[str] = Counter()
        for _, tokens in self.docs:
            df.update(set(tokens))
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self.doc_vectors = [self._vectorize(tokens) for _, tokens in self.docs]
        # Intent centroids: mean TF-IDF vector of the intent's patterns,
        # L2-normalized. Scoring blends nearest-pattern + centroid cosine,
        # which generalises better to unseen phrasings than either alone.
        sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        counts: Counter[str] = Counter()
        for (tag, _), vec in zip(self.docs, self.doc_vectors):
            counts[tag] += 1
            for t, v in vec.items():
                sums[tag][t] += v
        self.centroids: dict[str, dict[str, float]] = {}
        for tag, vec in sums.items():
            mean = {t: v / counts[tag] for t, v in vec.items()}
            norm = math.sqrt(sum(v * v for v in mean.values())) or 1.0
            self.centroids[tag] = {t: v / norm for t, v in mean.items()}

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {
            t: (1.0 + math.log(c)) * self.idf.get(t, 0.0)
            for t, c in counts.items()
            if t in self.idf
        }
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0:
            return {}
        return {t: v / norm for t, v in vec.items()}

    def classify(self, text: str) -> tuple[str | None, float]:
        """Return (best_tag, confidence) — cosine similarity in [0, 1]."""
        query = self._vectorize(tokenize(text))
        if not query:
            return None, 0.0

        def cosine(vec: dict[str, float]) -> float:
            if len(query) < len(vec):
                return sum(v * vec.get(t, 0.0) for t, v in query.items())
            return sum(v * query.get(t, 0.0) for t, v in vec.items())

        nearest: dict[str, float] = defaultdict(float)
        for (tag, _), doc_vec in zip(self.docs, self.doc_vectors):
            score = cosine(doc_vec)
            if score > nearest[tag]:
                nearest[tag] = score

        best_tag, best_score = None, 0.0
        for tag, pattern_score in nearest.items():
            centroid_score = cosine(self.centroids[tag])
            score = 0.65 * pattern_score + 0.35 * centroid_score
            if score > best_score:
                best_tag, best_score = tag, score
        return best_tag, round(best_score, 4)


def extract_entities(text: str) -> dict[str, list[str]]:
    normalized = normalize(text)
    projects = [name for name in PROJECT_ENTITIES if name in normalized]
    techs = [t for t in TECH_ENTITIES if re.search(rf"\b{re.escape(t)}\b", normalized)]
    return {"projects": projects, "technologies": techs}


class NovaChatbot:
    """Stateful chatbot: classifier + context + response generation."""

    THRESHOLD = 0.22

    def __init__(self, data: dict | None = None, rng: random.Random | None = None):
        if data is None:
            data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        self.data = data
        self.intents = {i["tag"]: i for i in data["intents"]}
        self.classifier = TfidfClassifier(data["intents"])
        self.rng = rng or random.Random()
        self.sessions: dict[str, dict] = defaultdict(
            lambda: {"last_intent": None, "turns": 0}
        )

    # -- public API ---------------------------------------------------------
    def reply(self, message: str, session_id: str = "default") -> dict:
        session = self.sessions[session_id]
        session["turns"] += 1
        cleaned = " ".join(re.findall(r"[a-z0-9 ]+", normalize(message))).strip()
        entities = extract_entities(message)

        # 1) Context follow-ups ("tell me more", "and the link?")
        follow = self._follow_up(cleaned, session)
        if follow is not None:
            return follow

        # 2) Classify
        tag, confidence = self.classifier.classify(message)

        # 3) Entity override: mentioning a project by name is a strong signal
        if entities["projects"]:
            project_tag = PROJECT_ENTITIES[entities["projects"][0]]
            if tag != project_tag and confidence < 0.85:
                tag, confidence = project_tag, max(confidence, 0.9)

        # 4) Fallback below threshold
        if tag is None or confidence < self.THRESHOLD:
            return {
                "reply": self.rng.choice(self.data["fallback_responses"]),
                "intent": "fallback",
                "confidence": confidence,
                "suggestions": self.data["fallback_suggestions"],
                "entities": entities,
            }

        session["last_intent"] = tag
        intent = self.intents[tag]
        return {
            "reply": self.rng.choice(intent["responses"]),
            "intent": tag,
            "confidence": confidence,
            "suggestions": intent.get("suggestions", []),
            "entities": entities,
        }

    # -- internals ----------------------------------------------------------
    def _follow_up(self, cleaned: str, session: dict) -> dict | None:
        last = session.get("last_intent")
        if not last:
            return None
        if cleaned in MORE_PHRASES and last in MORE_DETAILS:
            return {
                "reply": MORE_DETAILS[last],
                "intent": f"{last}_more",
                "confidence": 1.0,
                "suggestions": self.intents[last].get("suggestions", []),
                "entities": {"projects": [], "technologies": []},
            }
        if cleaned in LINK_PHRASES and last in LINK_DETAILS:
            return {
                "reply": LINK_DETAILS[last],
                "intent": f"{last}_link",
                "confidence": 1.0,
                "suggestions": self.intents[last].get("suggestions", []),
                "entities": {"projects": [], "technologies": []},
            }
        # Generic follow-ups for intents without a canned detail/link
        if cleaned in MORE_PHRASES:
            return {
                "reply": "What else would you like to know? I can go deeper on "
                         "his projects, skills, internship or contact info.",
                "intent": "more",
                "confidence": 1.0,
                "suggestions": self.intents[last].get("suggestions", []),
                "entities": {"projects": [], "technologies": []},
            }
        if cleaned in LINK_PHRASES:
            return {
                "reply": "GitHub: github.com/ISMAILAITTALEB · LinkedIn: "
                         "linkedin.com/in/ismail-ait-taleb-299803299 · "
                         "Email: aittalebismail14@gmail.com",
                "intent": "link",
                "confidence": 1.0,
                "suggestions": self.intents[last].get("suggestions", []),
                "entities": {"projects": [], "technologies": []},
            }
        return None

    def intent_tags(self) -> list[str]:
        return sorted(self.intents)

    def stats(self) -> dict:
        return {
            "intents": len(self.data["intents"]),
            "patterns": sum(len(i["patterns"]) for i in self.data["intents"]),
            "vocabulary": len(self.classifier.idf),
            "languages": ["English", "French", "Darija"],
        }
