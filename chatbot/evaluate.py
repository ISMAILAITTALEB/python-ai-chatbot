"""
Holdout evaluation of Nova's intent classifier.

For every intent, a stratified random ~25% of its patterns (seeded shuffle,
so the split is reproducible) are held out as a test set; the TF-IDF
classifier is trained on the remaining patterns only, then asked to classify
the unseen phrases. Prints overall accuracy + per-intent misses.

Run:  python -m chatbot.evaluate
"""

from __future__ import annotations

import json
import random

from .engine import DATA_PATH, NovaChatbot, TfidfClassifier


def holdout_split(
    intents: list[dict], seed: int = 42
) -> tuple[list[dict], list[tuple[str, str]]]:
    rng = random.Random(seed)
    train, test = [], []
    for intent in intents:
        patterns = list(intent["patterns"])
        rng.shuffle(patterns)
        n_test = max(1, round(len(patterns) * 0.25)) if len(patterns) >= 4 else 0
        train.append({**intent, "patterns": patterns[n_test:]})
        test.extend((intent["tag"], p) for p in patterns[:n_test])
    return train, test


def evaluate() -> dict:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    train, test = holdout_split(data["intents"])
    classifier = TfidfClassifier(train)

    correct, misses = 0, []
    for expected, pattern in test:
        predicted, confidence = classifier.classify(pattern)
        # Mirror the runtime fallback rule
        if confidence < NovaChatbot.THRESHOLD:
            predicted = "fallback"
        if predicted == expected:
            correct += 1
        else:
            misses.append((pattern, expected, predicted, confidence))

    accuracy = correct / len(test) if test else 0.0
    return {
        "test_size": len(test),
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "misses": misses,
    }


if __name__ == "__main__":
    result = evaluate()
    print("Nova intent classifier — holdout evaluation")
    print(f"  test phrases : {result['test_size']} (unseen during training)")
    print(f"  correct      : {result['correct']}")
    print(f"  accuracy     : {result['accuracy']:.1%}")
    if result["misses"]:
        print("  misses:")
        for pattern, expected, predicted, conf in result["misses"]:
            print(f"    {pattern!r}: expected={expected} got={predicted} ({conf:.2f})")
