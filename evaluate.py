"""Measure whether expected source documents appear in RAG search results."""

import json
from pathlib import Path

from rag import ROOT, retrieve_chunks


QUESTIONS_PATH = ROOT / "evaluation" / "questions.jsonl"
TOP_K = 5


def main() -> int:
    if not QUESTIONS_PATH.is_file():
        raise SystemExit(f"Evaluation file not found: {QUESTIONS_PATH}")
    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        cases = [json.loads(line) for line in file if line.strip()]
    if not cases:
        raise SystemExit("No evaluation questions found.")

    hits = 0
    print(f"Checking whether the expected source appears in the top {TOP_K} results:\n")
    for case in cases:
        results = retrieve_chunks(case["question"], TOP_K)
        found_sources = {result["source"] for result in results}
        hit = case["expected_source"] in found_sources
        hits += int(hit)
        print(f"{'PASS' if hit else 'MISS'}: {case['question']}")
        print(f"  expected source: {case['expected_source']}")
        print(f"  retrieved: {', '.join(sorted(found_sources)) or '(none)'}")

    rate = hits / len(cases) * 100
    print(f"\nRetrieval hit rate: {hits}/{len(cases)} ({rate:.1f}%)")
    print("This checks source retrieval, not whether the generated answer is factually correct.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
