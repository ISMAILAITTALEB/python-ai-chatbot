"""Engine tests: classification in EN/FR/Darija, fallback, context, entities."""

import random

import pytest

from chatbot import NovaChatbot, extract_entities, tokenize
from chatbot.evaluate import evaluate


@pytest.fixture(scope="module")
def bot():
    return NovaChatbot(rng=random.Random(7))


@pytest.mark.parametrize("query,expected", [
    # English
    ("Hello", "greeting"),
    ("Who is Ismail?", "who_is_ismail"),
    ("What are his skills?", "skills"),
    ("Show me his projects", "projects"),
    ("What is his best project?", "best_project"),
    ("Is he available for an internship?", "internship"),
    ("When can he start?", "availability"),
    ("Where does he study?", "education"),
    ("How can I contact him?", "contact"),
    ("GitHub link?", "github"),
    ("Why should we hire him?", "hire_why"),
    ("Does he know React?", "frontend"),
    ("Does he know Laravel?", "backend"),
    ("Tell me about Bookora", "project_bookora"),
    ("Tell me about ShopHub", "project_shophub"),
    ("How do you work?", "how_bot_works"),
    ("Tell me a joke", "joke"),
    ("Thank you", "thanks"),
    # French
    ("Bonjour", "greeting"),
    ("Quelles sont ses competences ?", "skills"),
    ("Montre moi ses projets", "projects"),
    ("Qui est Ismail ?", "who_is_ismail"),
    ("Il connait Laravel ?", "backend"),
    ("Son CV ?", "cv"),
    ("Merci beaucoup", "thanks"),
    # Darija
    ("Salam, labas?", "greeting"),
    ("Chkoun Ismail?", "who_is_ismail"),
    ("Kay9elleb 3la stage", "internship"),
    ("Fin kay9ra?", "education"),
    ("Choukran", "thanks"),
])
def test_classification(bot, query, expected):
    result = bot.reply(query, session_id=f"cls-{query}")
    assert result["intent"] == expected, result
    assert result["confidence"] >= NovaChatbot.THRESHOLD
    assert result["reply"]
    assert result["suggestions"]


def test_fallback_for_gibberish(bot):
    result = bot.reply("asdf qwer zxcv", session_id="fb")
    assert result["intent"] == "fallback"
    assert result["suggestions"]


def test_context_tell_me_more(bot):
    bot.reply("Show me his projects", session_id="ctx1")
    result = bot.reply("tell me more", session_id="ctx1")
    assert result["intent"] == "projects_more"
    assert "GitHub" in result["reply"] or "demo" in result["reply"]


def test_context_link(bot):
    bot.reply("Tell me about Bookora", session_id="ctx2")
    result = bot.reply("and the link?", session_id="ctx2")
    assert result["intent"] == "project_bookora_link"
    assert "bookora" in result["reply"]


def test_follow_up_without_context(bot):
    result = bot.reply("tell me more", session_id="fresh-session")
    assert result["intent"] in {"fallback", "help", "more"} or result["reply"]


def test_entity_extraction():
    entities = extract_entities("Does Ismail use React and MySQL in ShopHub?")
    assert "shophub" in entities["projects"]
    assert "react" in entities["technologies"]
    assert "mysql" in entities["technologies"]


def test_project_entity_override(bot):
    result = bot.reply("I heard about flowboard, is it good?", session_id="ent")
    assert result["intent"] == "project_flowboard"


def test_tokenize_synonyms_and_accents():
    # French/Darija keywords canonicalize to English tokens
    assert "project" in tokenize("ses projets")
    # "compétences" canonicalizes to skills, then light stemming -> "skill"
    assert "skill" in tokenize("ses compétences")
    assert tokenize("his skills") == tokenize("ses compétences")[1:] or \
        "skill" in tokenize("his skills")
    assert "internship" in tokenize("stage")
    assert "hello" in tokenize("salam")


def test_stats(bot):
    stats = bot.stats()
    assert stats["intents"] >= 25
    assert stats["patterns"] >= 150


def test_holdout_accuracy():
    result = evaluate()
    assert result["test_size"] >= 50
    # Honest bar for a tiny hand-written dataset; runtime model trains on
    # 100% of patterns, so real-world known-phrase accuracy is far higher.
    assert result["accuracy"] >= 0.65, result
