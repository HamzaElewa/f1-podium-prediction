"""Smoke test: a scripted multi-turn conversation through the retrieval pipeline (no LLM).
Run: python -m eval.convo_smoke"""
import warnings

warnings.filterwarnings("ignore")
from f1rag.session import Assistant  # noqa: E402

SCRIPT = [
    "How many wins did Hamilton have at Silverstone before 2020?",
    "And in 2020?",
    "What about Norris?",
    "How many points did he score in 2019?",
    "What's the weather in Cairo tomorrow?",
    "How many races did Schumacher win?",
    "Michael",
    "Who won the 2019 German Grand Prix?",
    "Compare Norris and Ricciardo as teammates at McLaren",
    "How reliable was Williams between 2014 and 2021?",
    "Who gained the most places at Monza 2021?",
    "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
    "Which drivers changed teams between 2020 and 2021?",
    "Who won the 2008 championship?",
    "Tell me about Suzuka",
    "When was Alonso born?",
    "Predict Norris at Miami 2024 starting from P3",
    "Who won the 2025 Australian Grand Prix?",
    "Who won at Silverstone in 2020?",
    "the second one",
    "How many poles did Verstappen get?",
]


def main():
    s = Assistant().new_session()
    for m in SCRIPT:
        t = s.process(m)
        first = t["templates"][0]["rows"][:2] if t.get("templates") else None
        print(f"> {m}\n  [{t['type']}] intent={t.get('intent')} by={t.get('intent_info', {}).get('decided_by')} "
              f"entities={t.get('entities')}\n  reply={t.get('reply')}\n  rows={first}\n  cache={s.cache_view()}\n")


if __name__ == "__main__":
    main()
