"""Retrieval orchestrator: parallel PubMed, drug-interaction, and local-KB lookups.

Each retrieval source runs concurrently inside an asyncio task with a
per-source timeout.  Failures are logged as warnings and return an empty
list so the pipeline always continues.  Duplicate documents (same
``source:doc_id``) are deduplicated, keeping the highest relevance score.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from bioagent.logging_config import get_logger
from bioagent.models import (
    ClinicalEntity,
    DrugInteractionWarning,
    Medication,
    RetrievedDocument,
)

if TYPE_CHECKING:
    from bioagent.retrieval.drug_interaction import DrugInteractionClient
    from bioagent.retrieval.local_kb import LocalKnowledgeBase
    from bioagent.retrieval.pubmed import PubMedClient

logger = get_logger(__name__)


def _build_mesh_terms(entities: list[ClinicalEntity]) -> list[str]:
    """Build title-cased MeSH-style query terms from clinical entities.

    Args:
        entities: List of ClinicalEntity objects.

    Returns:
        Title-cased entity texts for DISEASE, CHEMICAL, and GENE labels.
    """
    return [
        e.text.title()
        for e in entities
        if e.label in {"DISEASE", "CHEMICAL", "GENE"}
    ]


class RetrievalOrchestrator:
    """Orchestrates parallel retrieval from PubMed, drug-interaction, and local KB.

    Defaults are instantiated lazily inside ``__init__`` when the optional
    constructor arguments are not provided.

    Args:
        pubmed: PubMedClient instance; created with defaults when None.
        drug_client: DrugInteractionClient instance; created when None.
        local_kb: LocalKnowledgeBase instance; created when None.
        timeout: Per-source retrieval timeout in seconds.
    """

    def __init__(
        self,
        pubmed: PubMedClient | None = None,
        drug_client: DrugInteractionClient | None = None,
        local_kb: LocalKnowledgeBase | None = None,
        timeout: int = 20,
    ) -> None:
        """Initialise the RetrievalOrchestrator.

        Args:
            pubmed: Optional PubMedClient; instantiated with defaults if None.
            drug_client: Optional DrugInteractionClient; instantiated if None.
            local_kb: Optional LocalKnowledgeBase; instantiated if None.
            timeout: Per-source timeout in seconds.
        """
        from bioagent.retrieval.drug_interaction import DrugInteractionClient
        from bioagent.retrieval.local_kb import LocalKnowledgeBase
        from bioagent.retrieval.pubmed import PubMedClient

        self.pubmed: PubMedClient = pubmed or PubMedClient()
        self.drug_client: DrugInteractionClient = (
            drug_client or DrugInteractionClient()
        )
        self.local_kb: LocalKnowledgeBase = local_kb or LocalKnowledgeBase()
        self.timeout: int = timeout

    async def retrieve(
        self,
        entities: list[ClinicalEntity],
        medications: list[Medication],
    ) -> tuple[list[RetrievedDocument], list[DrugInteractionWarning]]:
        """Retrieve documents and drug interactions in parallel.

        Runs PubMed search, drug-interaction check, and local KB search
        concurrently via three ``asyncio.create_task`` calls.  Results are
        deduplicated before returning.

        Args:
            entities: Extracted clinical entities for query building.
            medications: Active medications for pairwise interaction checking.

        Returns:
            Tuple of (deduplicated documents sorted by relevance, interaction
            warnings).
        """
        mesh_terms = _build_mesh_terms(entities)

        pubmed_task = asyncio.create_task(self._safe_pubmed(mesh_terms))
        interactions_task = asyncio.create_task(
            self._safe_interactions(medications)
        )
        local_kb_task = asyncio.create_task(self._safe_local_kb(entities))

        pubmed_docs, interactions, kb_docs = await asyncio.gather(
            pubmed_task, interactions_task, local_kb_task
        )

        all_docs = self._deduplicate_docs(pubmed_docs + kb_docs)
        return all_docs, interactions

    async def _safe_pubmed(
        self, mesh_terms: list[str]
    ) -> list[RetrievedDocument]:
        """Retrieve PubMed documents with timeout and error handling.

        Args:
            mesh_terms: MeSH terms for the PubMed ESearch query.

        Returns:
            List of RetrievedDocument objects, or empty list on any error.
        """
        try:
            return await asyncio.wait_for(
                self.pubmed.search(mesh_terms),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("pubmed_retrieval_timeout", timeout=self.timeout)
            return []
        except Exception as exc:
            logger.warning("pubmed_retrieval_error", error=str(exc))
            return []

    async def _safe_interactions(
        self, medications: list[Medication]
    ) -> list[DrugInteractionWarning]:
        """Check drug interactions with timeout and error handling.

        Args:
            medications: Active medication list to check pairwise.

        Returns:
            List of DrugInteractionWarning objects, or empty list on error.
        """
        try:
            return await asyncio.wait_for(
                self.drug_client.check_interactions(medications),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("drug_interaction_timeout", timeout=self.timeout)
            return []
        except Exception as exc:
            logger.warning("drug_interaction_error", error=str(exc))
            return []

    async def _safe_local_kb(
        self, entities: list[ClinicalEntity]
    ) -> list[RetrievedDocument]:
        """Search the local knowledge base with timeout and error handling.

        Runs the synchronous ``LocalKnowledgeBase.search`` in a thread pool
        to avoid blocking the event loop.

        Args:
            entities: Clinical entities to use as the search query.

        Returns:
            List of RetrievedDocument objects, or empty list on error.
        """
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self.local_kb.search, entities),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("local_kb_timeout", timeout=self.timeout)
            return []
        except Exception as exc:
            logger.warning("local_kb_error", error=str(exc))
            return []

    def _deduplicate_docs(
        self, docs: list[RetrievedDocument]
    ) -> list[RetrievedDocument]:
        """Deduplicate documents by ``(source, doc_id)``, keeping highest score.

        When the same document appears from multiple sources (or is retrieved
        twice with different scores), only the entry with the highest
        ``relevance_score`` is kept.

        Args:
            docs: List of potentially duplicate RetrievedDocument objects.

        Returns:
            Deduplicated list sorted by relevance score descending.
        """
        seen: dict[tuple[str, str], RetrievedDocument] = {}
        for doc in docs:
            key = (doc.source, doc.doc_id)
            if key not in seen or doc.relevance_score > seen[key].relevance_score:
                seen[key] = doc

        return sorted(
            seen.values(),
            key=lambda d: d.relevance_score,
            reverse=True,
        )
