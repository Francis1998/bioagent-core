"""Local knowledge base ingestion script.

Usage:
    python scripts/ingest_kb.py --sample               # build built-in 5-doc KB
    python scripts/ingest_kb.py --input data/corpus.jsonl
    python scripts/ingest_kb.py --pubmed-terms "KRAS G12C" "sotorasib"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bioagent.logging_config import configure_logging, get_logger
from bioagent.retrieval.local_kb import build_sample_index
from bioagent.retrieval.pubmed import PubMedClient

configure_logging("INFO")
logger = get_logger(__name__)


def ingest_jsonl(input_path: str, output_dir: str) -> int:
    inp = Path(input_path)
    if not inp.exists():
        logger.error("file_not_found", path=str(inp))
        return 0
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "docs.jsonl")
    count = 0
    with inp.open() as fin, open(out, "a") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
                if "title" in doc and "text" in doc:
                    fout.write(json.dumps(doc) + "\n")
                    count += 1
            except json.JSONDecodeError:
                continue
    logger.info("ingest_done", count=count, output=out)
    return count


async def ingest_pubmed(terms: list[str], output_dir: str, max_per_term: int = 10) -> int:
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "docs.jsonl")
    client = PubMedClient(max_results=max_per_term)
    total = 0
    with open(out, "a") as fout:
        for term in terms:
            logger.info("fetching_pubmed", term=term)
            try:
                docs = await client.search([term])
                for doc in docs:
                    fout.write(json.dumps({"id": doc.doc_id, "title": doc.title, "text": doc.snippet, "url": doc.url, "mesh_terms": doc.mesh_terms, "source": "pubmed"}) + "\n")
                    total += 1
            except Exception as exc:
                logger.warning("pubmed_term_error", term=term, error=str(exc))
    logger.info("pubmed_ingest_done", total=total)
    return total


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--pubmed-terms", nargs="+", default=None)
    parser.add_argument("--output", default="./data/kb_index/")
    parser.add_argument("--max-per-term", type=int, default=10)
    args = parser.parse_args()

    if args.sample:
        build_sample_index(output_dir=args.output)
        print(f"Sample KB built at {args.output}")
        return
    if args.input:
        n = ingest_jsonl(args.input, args.output)
        print(f"Ingested {n} documents from {args.input}")
    if args.pubmed_terms:
        n = await ingest_pubmed(args.pubmed_terms, args.output, args.max_per_term)
        print(f"Ingested {n} documents from PubMed")
    if not args.input and not args.pubmed_terms and not args.sample:
        print("Use --sample, --input FILE, or --pubmed-terms TERM...")


if __name__ == "__main__":
    asyncio.run(main())
