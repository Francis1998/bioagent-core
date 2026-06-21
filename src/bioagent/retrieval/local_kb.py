"""Local knowledge-base retrieval using hybrid BM25 + optional dense scoring.

The KB is built from a JSONL file of curated biomedical documents.  A
BM25Okapi index is constructed on first access; an optional dense embedding
matrix (``embeddings.npy``) enables hybrid retrieval when present.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi  # type: ignore[import]

from bioagent.logging_config import get_logger
from bioagent.models import ClinicalEntity, RetrievedDocument

logger = get_logger(__name__)

_TOKEN_PATTERN: re.Pattern[str] = re.compile(r"[a-z0-9]+")


class LocalKnowledgeBase:
    """Hybrid BM25 + dense local knowledge-base retriever.

    Lazily loads a JSONL document index on first ``search`` call.  Scoring
    combines BM25 and optional dense cosine similarity with a configurable
    alpha weight.

    Args:
        index_path: Directory containing ``docs.jsonl`` and optionally
            ``embeddings.npy``.
        top_k: Maximum number of documents to return per query.
        alpha: BM25 weight in the hybrid score.  Must be in [0, 1].
            ``alpha * bm25_score + (1 - alpha) * dense_score``.
    """

    def __init__(
        self,
        index_path: str = "./data/kb_index/",
        top_k: int = 5,
        alpha: float = 0.5,
    ) -> None:
        """Initialise the LocalKnowledgeBase.

        Args:
            index_path: Filesystem path to the index directory.
            top_k: Number of top-scoring documents to return.
            alpha: BM25 weight in the hybrid relevance score.
        """
        self.index_path: Path = Path(index_path)
        self.top_k: int = top_k
        self.alpha: float = alpha
        self._docs: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._embeddings: NDArray[np.float32] | None = None
        self._loaded: bool = False

    def load(self) -> None:
        """Load the document index from disk.

        Reads ``docs.jsonl`` from ``index_path``, builds a ``BM25Okapi``
        index over the combined title + text fields, and loads
        ``embeddings.npy`` if present.  This method is a no-op on subsequent
        calls.
        """
        if self._loaded:
            return

        docs_path = self.index_path / "docs.jsonl"
        if not docs_path.exists():
            logger.warning("kb_docs_not_found", path=str(docs_path))
            self._loaded = True
            return

        self._docs = []
        with open(docs_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._docs.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    logger.warning("kb_invalid_jsonl_line", error=str(exc))

        if self._docs:
            corpus = [
                self._tokenize(
                    doc.get("text", "") + " " + doc.get("title", "")
                )
                for doc in self._docs
            ]
            self._bm25 = BM25Okapi(corpus)

        embeddings_path = self.index_path / "embeddings.npy"
        if embeddings_path.exists():
            try:
                self._embeddings = np.load(str(embeddings_path)).astype(np.float32)
            except Exception as exc:
                logger.warning("kb_embeddings_load_failed", error=str(exc))
                self._embeddings = None

        self._loaded = True
        logger.info("kb_loaded", docs=len(self._docs))

    def search(
        self, entities: list[ClinicalEntity], query_text: str = ""
    ) -> list[RetrievedDocument]:
        """Search the knowledge base using hybrid BM25 + dense scoring.

        Lazily loads the index on first call.  Tokenises a combined query
        from entity texts and the optional free-text string, scores all
        documents, and returns the top-k by hybrid relevance.

        Args:
            entities: Extracted clinical entities used to build the query.
            query_text: Optional additional free-text query string.

        Returns:
            Top-k RetrievedDocument objects sorted by hybrid relevance score
            descending.
        """
        self.load()

        if not self._docs or self._bm25 is None:
            return []

        combined = " ".join(e.text for e in entities) + " " + query_text
        tokens = self._tokenize(combined)
        if not tokens:
            return []

        bm25_scores: NDArray[np.float64] = np.array(
            self._bm25.get_scores(tokens), dtype=np.float64
        )
        bm25_norm = self._minmax_normalize(bm25_scores)

        hybrid: NDArray[np.float64]
        if (
            self._embeddings is not None
            and len(self._embeddings) == len(self._docs)
        ):
            query_vec = self._mean_bow_embedding(tokens)
            if query_vec is not None:
                dense_raw = self._embeddings @ query_vec
                dense_norm = self._minmax_normalize(
                    np.array(dense_raw, dtype=np.float64)
                )
                hybrid = self.alpha * bm25_norm + (1.0 - self.alpha) * dense_norm
            else:
                hybrid = bm25_norm
        else:
            hybrid = bm25_norm

        top_indices = np.argsort(hybrid)[::-1][: self.top_k]

        results: list[RetrievedDocument] = []
        for idx in top_indices:
            doc = self._docs[int(idx)]
            results.append(
                RetrievedDocument(
                    source=doc.get("source", "local_kb"),
                    doc_id=doc.get("doc_id", str(idx)),
                    title=doc.get("title", ""),
                    snippet=doc.get("text", "")[:500],
                    url=doc.get("url", ""),
                    relevance_score=float(hybrid[int(idx)]),
                    mesh_terms=doc.get("mesh_terms", []),
                    published_date=doc.get("published_date", ""),
                )
            )

        return results

    def _mean_bow_embedding(
        self, tokens: list[str]
    ) -> NDArray[np.float32] | None:
        """Compute a mean bag-of-words embedding vector for a token list.

        This is a placeholder for BioWordVec integration.  Currently returns
        ``None`` so the search path falls back to BM25-only scoring.

        Args:
            tokens: Tokenised query tokens.

        Returns:
            ``None`` — BioWordVec integration is pending.
        """
        return None

    def _tokenize(self, text: str) -> list[str]:
        """Tokenise text into lowercase alphanumeric tokens.

        Args:
            text: Input text string.

        Returns:
            List of lowercase alphanumeric token strings.
        """
        return _TOKEN_PATTERN.findall(text.lower())

    def _minmax_normalize(
        self, arr: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Min-max normalise an array to the [0, 1] range.

        Args:
            arr: Input numpy array of floating-point scores.

        Returns:
            Normalised array; returns a zero array when all values are equal.
        """
        min_val = float(arr.min())
        max_val = float(arr.max())
        if max_val - min_val < 1e-9:
            return np.zeros_like(arr)
        return (arr - min_val) / (max_val - min_val)


def build_sample_index(output_dir: str = "./data/kb_index/") -> None:
    """Write a 5-document JSONL knowledge-base index to disk.

    Creates the output directory if it does not exist.  Skips writing if
    ``docs.jsonl`` already exists to avoid overwriting a real index.

    The five sample documents cover:
    1. Metformin and renal contraindications
    2. Warfarin drug interactions (amiodarone, NSAIDs)
    3. Type 2 diabetes mellitus diagnostic criteria
    4. Acute myocardial infarction biomarkers
    5. Hypertension pharmacotherapy guidelines

    Args:
        output_dir: Filesystem path to the output index directory.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    docs_file = output_path / "docs.jsonl"
    if docs_file.exists():
        return

    sample_docs: list[dict[str, Any]] = [
        {
            "doc_id": "kb_001",
            "source": "local_kb",
            "title": "Metformin and Renal Function",
            "text": (
                "Metformin is contraindicated in patients with eGFR below "
                "30 mL/min/1.73m² due to risk of lactic acidosis. Dose reduction "
                "is recommended when eGFR is 30–45 mL/min/1.73m². Regular "
                "monitoring of renal function is essential in patients receiving "
                "metformin therapy, particularly in elderly patients and those "
                "with chronic kidney disease."
            ),
            "mesh_terms": ["Metformin", "Renal Insufficiency", "Lactic Acidosis"],
            "published_date": "2022",
        },
        {
            "doc_id": "kb_002",
            "source": "local_kb",
            "title": "Warfarin Drug Interactions",
            "text": (
                "Warfarin has numerous clinically significant drug interactions. "
                "NSAIDs including aspirin and ibuprofen increase bleeding risk by "
                "inhibiting platelet function and displacing warfarin from protein "
                "binding. Amiodarone inhibits CYP2C9, markedly potentiating warfarin "
                "anticoagulant effect and requiring INR monitoring with dose reduction. "
                "Rifampicin induces CYP enzymes and reduces warfarin efficacy. "
                "INR should be monitored closely when initiating or discontinuing "
                "any interacting medication."
            ),
            "mesh_terms": [
                "Warfarin",
                "Drug Interactions",
                "Anticoagulants",
                "INR",
                "Amiodarone",
            ],
            "published_date": "2023",
        },
        {
            "doc_id": "kb_003",
            "source": "local_kb",
            "title": "Diagnostic Criteria for Type 2 Diabetes Mellitus",
            "text": (
                "Type 2 diabetes mellitus (T2DM) is diagnosed by one of: fasting "
                "plasma glucose ≥126 mg/dL on two occasions, 2-hour plasma glucose "
                "≥200 mg/dL during an oral glucose tolerance test (OGTT), HbA1c "
                "≥6.5% (confirmed on repeat testing), or a random plasma glucose "
                "≥200 mg/dL with classic hyperglycaemic symptoms. Prediabetes is "
                "defined as fasting glucose 100–125 mg/dL or HbA1c 5.7–6.4%. "
                "Intensive lifestyle intervention reduces diabetes onset risk by 58%."
            ),
            "mesh_terms": [
                "Diabetes Mellitus Type 2",
                "HbA1c",
                "Glucose",
                "Diagnosis",
                "Prediabetes",
            ],
            "published_date": "2023",
        },
        {
            "doc_id": "kb_004",
            "source": "local_kb",
            "title": "Acute Myocardial Infarction Biomarkers",
            "text": (
                "Troponin I and troponin T are the preferred biomarkers for "
                "diagnosing acute myocardial infarction (AMI). High-sensitivity "
                "troponin assays enable earlier detection and rule-out within 0–3 "
                "hours. BNP and NT-proBNP indicate myocardial wall stress and are "
                "elevated in acute heart failure complicating AMI. Creatine kinase-MB "
                "(CK-MB) and LDH are older alternative markers. Serial measurements "
                "at 0, 3, and 6 hours after symptom onset improve diagnostic "
                "sensitivity for NSTEMI and aid risk stratification."
            ),
            "mesh_terms": [
                "Myocardial Infarction",
                "Troponin",
                "BNP",
                "Biomarkers",
                "LDH",
            ],
            "published_date": "2022",
        },
        {
            "doc_id": "kb_005",
            "source": "local_kb",
            "title": "Hypertension Pharmacotherapy",
            "text": (
                "First-line antihypertensive agents include ACE inhibitors "
                "(lisinopril, ramipril), angiotensin receptor blockers (losartan, "
                "valsartan), calcium channel blockers (amlodipine), and thiazide "
                "diuretics (hydrochlorothiazide, chlorthalidone). ACE inhibitors "
                "and ARBs are preferred in diabetic nephropathy for renoprotection. "
                "Beta-blockers (metoprolol, carvedilol) are indicated post-myocardial "
                "infarction and in heart failure with reduced ejection fraction. "
                "Combination therapy is often required to achieve BP targets below "
                "130/80 mmHg in high-risk patients."
            ),
            "mesh_terms": [
                "Hypertension",
                "Antihypertensive Agents",
                "Lisinopril",
                "Amlodipine",
                "Metoprolol",
                "Losartan",
            ],
            "published_date": "2023",
        },
    ]

    with open(docs_file, "w", encoding="utf-8") as fh:
        for doc in sample_docs:
            fh.write(json.dumps(doc) + "\n")

    logger.info(
        "kb_sample_index_built",
        output_dir=output_dir,
        docs=len(sample_docs),
    )
