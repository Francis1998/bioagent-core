"""MedQA (USMLE-style) benchmark evaluation script.

Runs the bioagent reasoning engine on MedQA 4-option MCQs and reports accuracy.
Falls back to 3 synthetic demo questions when no data file is present.

Usage:
    python scripts/eval_medqa.py --max-samples 100 --output results/medqa_eval.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bioagent.config import settings
from bioagent.extraction.ner import EntityExtractor
from bioagent.llm.router import MedicalRouter
from bioagent.logging_config import configure_logging, get_logger
from bioagent.models import ClinicalQuery, FHIRPatientContext
from bioagent.reasoning.engine import ReasoningEngine
from bioagent.retrieval.local_kb import LocalKnowledgeBase, build_sample_index
from bioagent.retrieval.orchestrator import RetrievalOrchestrator
from bioagent.safety.pii_hasher import hash_pii

configure_logging("WARNING")
logger = get_logger(__name__)

SYNTHETIC = [
    {
        "id": "s001",
        "question": "A 65M with crushing chest pain radiating to left arm. ECG: ST elevation II/III/aVF. Troponin 2.4 ng/mL. Most likely diagnosis?",
        "options": {"A": "Myocardial Infarction", "B": "Pulmonary Embolism", "C": "Aortic Dissection", "D": "Pericarditis"},
        "answer": "A",
    },
    {
        "id": "s002",
        "question": "A 45F with T2DM, HbA1c 9.2% on metformin 1g BID. Which add-on is most appropriate?",
        "options": {"A": "GLP-1 receptor agonist", "B": "Statin", "C": "ACE inhibitor", "D": "Beta-blocker"},
        "answer": "A",
    },
    {
        "id": "s003",
        "question": "A 30F with fatigue, Hgb 8.2 g/dL, MCV 70 fL, low ferritin. Most likely diagnosis?",
        "options": {"A": "Iron Deficiency Anemia", "B": "Vitamin B12 Deficiency", "C": "Hemolytic Anemia", "D": "Aplastic Anemia"},
        "answer": "A",
    },
]


async def run_question(
    question: dict[str, Any],
    reasoner: ReasoningEngine,
    extractor: EntityExtractor,
    retriever: RetrievalOrchestrator,
    router: MedicalRouter,
) -> dict[str, Any]:
    q_text = question.get("question", "")
    options = question.get("options", {})
    correct_key = question.get("answer", "")
    correct_text = options.get(correct_key, "")
    options_str = "\n".join(f"{k}: {v}" for k, v in options.items())
    query_text = f"USMLE Question:\n{q_text}\n\nOptions:\n{options_str}\n\nIdentify the most likely correct answer."
    ctx = FHIRPatientContext(
        patient_id_hash=hash_pii(f"medqa-{question.get('id', 'x')}"),
        chief_complaint=q_text[:200],
        clinical_notes=q_text,
    )
    query = ClinicalQuery(patient_context=ctx, query=query_text)
    t0 = time.monotonic()
    entities = await extractor.extract(q_text)
    docs, _ = await retriever.retrieve(entities=entities, medications=[])
    hyps = await reasoner.reason(query=query, entities=entities, docs=docs, router=router)
    elapsed = time.monotonic() - t0
    top = hyps[0].label if hyps else "No hypothesis"
    correct = correct_text.lower() in top.lower() or top.lower() in correct_text.lower()
    return {"question_id": question.get("id"), "correct_answer": correct_text, "top_hypothesis": top, "correct": correct, "elapsed_seconds": round(elapsed, 3)}


async def main(data_path: str, max_samples: int, output_path: str) -> None:
    path = Path(data_path)
    if not path.exists():
        logger.warning("medqa_data_not_found", path=str(path), mode="demo")
        questions = SYNTHETIC
    else:
        questions = []
        with path.open() as f:
            for line in f:
                if len(questions) >= max_samples:
                    break
                line = line.strip()
                if line:
                    try:
                        questions.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    build_sample_index()
    extractor = EntityExtractor(use_fallback=True)
    retriever = RetrievalOrchestrator(local_kb=LocalKnowledgeBase())
    reasoner = ReasoningEngine(timeout_seconds=settings.agent_reasoning_timeout)
    router = MedicalRouter.from_settings()

    results = []
    correct_count = 0
    for i, q in enumerate(questions):
        try:
            r = await run_question(q, reasoner, extractor, retriever, router)
            results.append(r)
            if r["correct"]:
                correct_count += 1
            print(f"  [{i+1}/{len(questions)}] {'✓' if r['correct'] else '✗'}  {r['top_hypothesis'][:60]}")
        except Exception as exc:
            results.append({"question_id": q.get("id", i), "error": str(exc)})

    accuracy = correct_count / len(results) if results else 0.0
    summary = {"total": len(results), "correct": correct_count, "accuracy": round(accuracy, 4), "results": results}
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*55}")
    print("MedQA Evaluation Results")
    print(f"{'='*55}")
    print(f"Total   : {len(results)}")
    print(f"Correct : {correct_count}")
    print(f"Accuracy: {accuracy:.1%}")
    print(f"Output  : {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=settings.medqa_data_path)
    parser.add_argument("--max-samples", type=int, default=settings.eval_max_samples)
    parser.add_argument("--output", default="results/medqa_eval.json")
    args = parser.parse_args()
    asyncio.run(main(args.data_path, args.max_samples, args.output))
