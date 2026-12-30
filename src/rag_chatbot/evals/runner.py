"""Retrieval & answer-quality evaluation.

Dataset (JSONL), one object per line:
  {"question": "...", "expected_file": "handbook.pdf", "expected_pages": [2], "answerable": true}
Unanswerable questions use "answerable": false (the bot must abstain).

Exit code is non-zero when a metric falls below its --min-* threshold (use in CI).

Metrics
  hit@k        a retrieved context came from an expected file+page
  MRR          reciprocal rank of the first matching context
  abstain_acc  abstained exactly when the question is unanswerable
  grounded     share of answered questions the verifier judged fully supported
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from rag_chatbot.service import RagService, get_service


@dataclass
class EvalCase:
    question: str
    answerable: bool = True
    expected_file: str | None = None
    expected_pages: list[int] | None = None


@dataclass
class EvalReport:
    total: int
    hit_at_k: float
    mrr: float
    abstain_accuracy: float
    grounded_rate: float
    failures: list[dict]

    def to_markdown(self) -> str:
        rows = [
            ("Questions", str(self.total)),
            ("Hit@k (answerable)", f"{self.hit_at_k:.0%}"),
            ("MRR (answerable)", f"{self.mrr:.2f}"),
            ("Abstention accuracy", f"{self.abstain_accuracy:.0%}"),
            ("Grounded answers", f"{self.grounded_rate:.0%}"),
        ]
        out = ["| Metric | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
        for f in self.failures:
            out.append(f"\n- FAIL `{f['question']}`: {f['reason']}")
        return "\n".join(out)


def load_dataset(path: Path) -> list[EvalCase]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(EvalCase(**json.loads(line)))
    return cases


def _matches(chunk, case: EvalCase) -> bool:
    return chunk.filename == case.expected_file and (
        not case.expected_pages or chunk.page in case.expected_pages
    )


def evaluate(service: RagService, cases: list[EvalCase]) -> EvalReport:
    hits = rr_sum = abstain_ok = grounded = answered = 0
    answerable_n = 0
    failures: list[dict] = []
    for case in cases:
        candidates = service.retriever.retrieve(case.question)
        contexts = service.reranker.rerank(case.question, candidates)
        if case.answerable:
            answerable_n += 1
            rank = next((i for i, c in enumerate(contexts, 1) if _matches(c.chunk, case)), None)
            if rank:
                hits += 1
                rr_sum += 1 / rank
            else:
                failures.append(
                    {"question": case.question, "reason": "expected page not retrieved"}
                )
        answer = service.ask(case.question, session_id=f"eval-{hash(case.question)}")
        service.reset_session(f"eval-{hash(case.question)}")
        if answer.abstained == (not case.answerable):
            abstain_ok += 1
        else:
            failures.append(
                {
                    "question": case.question,
                    "reason": "abstained on an answerable question"
                    if answer.abstained
                    else "answered an unanswerable question",
                }
            )
        if not answer.abstained:
            answered += 1
            grounded += answer.grounded
    return EvalReport(
        total=len(cases),
        hit_at_k=hits / answerable_n if answerable_n else 0.0,
        mrr=rr_sum / answerable_n if answerable_n else 0.0,
        abstain_accuracy=abstain_ok / len(cases) if cases else 0.0,
        grounded_rate=grounded / answered if answered else 1.0,
        failures=failures,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-eval", description="Evaluate retrieval and answers")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval/qa.jsonl"))
    parser.add_argument("--json", action="store_true", help="Print raw JSON")
    parser.add_argument("--min-hit-rate", type=float, default=0.8)
    parser.add_argument("--min-abstain-accuracy", type=float, default=0.8)
    parser.add_argument("--min-grounded-rate", type=float, default=0.9)
    args = parser.parse_args(argv)
    report = evaluate(get_service(), load_dataset(args.dataset))
    print(json.dumps(asdict(report), indent=2) if args.json else report.to_markdown())
    passed = (
        report.hit_at_k >= args.min_hit_rate
        and report.abstain_accuracy >= args.min_abstain_accuracy
        and report.grounded_rate >= args.min_grounded_rate
    )
    if not passed:
        print("\nQuality gate FAILED (below thresholds).", file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
