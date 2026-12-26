"""
Inject the training data + engine constants into static/index.html.

The chat UI contains a JavaScript port of chatbot/engine.py. To keep the
two engines identical, this script reads data/intents.json and the
STOPWORDS / SYNONYMS / follow-up tables from the Python engine and embeds
them as JSON between markers in static/index.html.

Run after editing intents or engine constants:  python scripts/build_static.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chatbot.engine import (  # noqa: E402
    LINK_DETAILS,
    LINK_PHRASES,
    MORE_DETAILS,
    MORE_PHRASES,
    PROJECT_ENTITIES,
    STOPWORDS,
    SYNONYMS,
    TECH_ENTITIES,
)

INDEX = ROOT / "static" / "index.html"


def embed(html: str, name: str, payload) -> str:
    pattern = re.compile(
        rf"(// __{name}_START__\n).*?(\n// __{name}_END__)", re.DOTALL
    )
    # Function replacement: a plain string replacement would let re.sub
    # interpret backslash escapes (\n etc.) inside the JSON payload.
    dumped = json.dumps(payload, ensure_ascii=False)
    new_html, count = pattern.subn(
        lambda m: f"{m.group(1)}const {name} = {dumped};{m.group(2)}", html
    )
    if count != 1:
        raise SystemExit(f"marker {name} not found exactly once in {INDEX}")
    return new_html


def main() -> None:
    html = INDEX.read_text(encoding="utf-8")
    intents = json.loads((ROOT / "data" / "intents.json").read_text(encoding="utf-8"))
    html = embed(html, "INTENTS_DATA", intents)
    html = embed(html, "STOPWORDS", sorted(STOPWORDS))
    html = embed(html, "SYNONYMS", SYNONYMS)
    html = embed(html, "MORE_DETAILS", MORE_DETAILS)
    html = embed(html, "LINK_DETAILS", LINK_DETAILS)
    html = embed(html, "MORE_PHRASES", sorted(MORE_PHRASES))
    html = embed(html, "LINK_PHRASES", sorted(LINK_PHRASES))
    html = embed(html, "PROJECT_ENTITIES", PROJECT_ENTITIES)
    html = embed(html, "TECH_ENTITIES", TECH_ENTITIES)
    INDEX.write_text(html, encoding="utf-8")
    print(f"Embedded {len(intents['intents'])} intents / "
          f"{sum(len(i['patterns']) for i in intents['intents'])} patterns into {INDEX}")


if __name__ == "__main__":
    main()
