from pathlib import Path

from rag_chatbot.evals.runner import evaluate, load_dataset

DATASET = Path(__file__).resolve().parent.parent / "data" / "eval" / "qa.jsonl"


def test_eval_pipeline_on_sample_corpus(loaded_service):
    report = evaluate(loaded_service, load_dataset(DATASET))
    assert report.total == 12
    assert report.hit_at_k >= 0.85
    assert report.abstain_accuracy >= 0.9
    assert report.grounded_rate == 1.0
    assert "Hit@k" in report.to_markdown()
