"""
Nova in your terminal.

Run:  python chat.py
Type 'quit' to exit. Try: "who is ismail", "ses projets",
"kay9elleb 3la stage", "tell me a joke", then "tell me more".
"""

from chatbot import NovaChatbot


def main() -> None:
    bot = NovaChatbot()
    stats = bot.stats()
    print("=" * 60)
    print("  Nova — AI assistant for Ismail Ait taleb")
    print(f"  {stats['intents']} intents · {stats['patterns']} patterns · "
          f"EN/FR/Darija · TF-IDF + cosine similarity")
    print("  Type 'quit' to exit.")
    print("=" * 60)
    print("Nova: Hello! 👋 Ask me about Ismail's skills, projects or internship.")

    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNova: Bslama! 👋")
            break
        if not message:
            continue
        if message.lower() in {"quit", "exit", "q"}:
            print("Nova: Goodbye! Contact Ismail: aittalebismail14@gmail.com")
            break
        result = bot.reply(message, session_id="cli")
        print(f"Nova: {result['reply']}")
        print(f"      [intent={result['intent']} confidence={result['confidence']:.0%}]")
        if result["suggestions"]:
            print("      Suggestions:", " · ".join(result["suggestions"]))


if __name__ == "__main__":
    main()
