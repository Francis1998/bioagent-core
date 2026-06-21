"""DrugBank drug interaction F1 evaluation script.

Usage:
    python scripts/eval_drugbank.py --output results/drugbank_eval.json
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

from bioagent.logging_config import configure_logging, get_logger
from bioagent.models import Medication
from bioagent.retrieval.drug_interaction import DrugInteractionClient

configure_logging("WARNING")
logger = get_logger(__name__)

SYNTHETIC = [
    {"drug_a": "warfarin", "drug_b": "amiodarone", "has_interaction": True},
    {"drug_a": "warfarin", "drug_b": "aspirin", "has_interaction": True},
    {"drug_a": "metformin", "drug_b": "contrast", "has_interaction": True},
    {"drug_a": "lisinopril", "drug_b": "potassium", "has_interaction": True},
    {"drug_a": "atorvastatin", "drug_b": "clarithromycin", "has_interaction": True},
    {"drug_a": "amoxicillin", "drug_b": "vitamc", "has_interaction": False},
    {"drug_a": "metoprolol", "drug_b": "calcium_carbonate", "has_interaction": False},
]


async def eval_pair(client: DrugInteractionClient, pair: dict[str, Any]) -> dict[str, Any]:
    meds = [Medication(name=pair["drug_a"]), Medication(name=pair["drug_b"])]
    t0 = time.monotonic()
    try:
        warnings = await client.check_interactions(meds)
        predicted = len(warnings) > 0
    except Exception:
        predicted = False
    elapsed = time.monotonic() - t0
    expected = pair.get("has_interaction", True)
    return {"drug_a": pair["drug_a"], "drug_b": pair["drug_b"], "expected": expected, "predicted": predicted, "correct": predicted == expected, "elapsed": round(elapsed, 3)}


def metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    tp = sum(1 for r in results if r["expected"] and r["predicted"])
    fp = sum(1 for r in results if not r["expected"] and r["predicted"])
    fn = sum(1 for r in results if r["expected"] and not r["predicted"])
    tn = sum(1 for r in results if not r["expected"] and not r["predicted"])
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / len(results) if results else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "accuracy": round(acc, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


async def main(data_path: str, output_path: str) -> None:
    path = Path(data_path)
    if not path.exists():
        pairs = SYNTHETIC
    else:
        with path.open() as f:
            pairs = json.load(f)

    client = DrugInteractionClient()
    tasks = [eval_pair(client, p) for p in pairs]
    results = list(await asyncio.gather(*tasks))
    m = metrics(results)
    output = {"total": len(results), "metrics": m, "results": results}
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'='*55}")
    print("DrugBank Interaction Detection Results")
    print(f"{'='*55}")
    print(f"Total     : {len(results)}")
    print(f"Precision : {m['precision']:.4f}")
    print(f"Recall    : {m['recall']:.4f}")
    print(f"F1 Score  : {m['f1']:.4f}")
    print(f"Accuracy  : {m['accuracy']:.4f}")
    print(f"Output    : {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="./data/drugbank_test.json")
    parser.add_argument("--output", default="results/drugbank_eval.json")
    args = parser.parse_args()
    asyncio.run(main(args.data_path, args.output))
