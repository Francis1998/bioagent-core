"""Retrieval module: PubMed literature, drug interactions, and local KB.

Public API:
- PubMedClient: NCBI E-utilities client for biomedical literature.
- DrugInteractionClient: Dual-source (RxNorm + openFDA) interaction checker.
- LocalKnowledgeBase: BM25 + optional dense local document retriever.
- build_sample_index: Writes a 5-document sample JSONL index to disk.
- RetrievalOrchestrator: Parallel multi-source retrieval coordinator.
"""

from __future__ import annotations

from bioagent.retrieval.drug_interaction import DrugInteractionClient
from bioagent.retrieval.local_kb import LocalKnowledgeBase, build_sample_index
from bioagent.retrieval.orchestrator import RetrievalOrchestrator
from bioagent.retrieval.pubmed import PubMedClient

__all__ = [
    "DrugInteractionClient",
    "LocalKnowledgeBase",
    "build_sample_index",
    "PubMedClient",
    "RetrievalOrchestrator",
]
