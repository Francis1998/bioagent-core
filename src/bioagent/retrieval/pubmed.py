"""PubMed literature retrieval client using NCBI E-utilities API.

Uses ESearch to locate PMIDs matching a MeSH-term query and EFetch to
retrieve full article metadata.  All HTTP calls are wrapped with tenacity
exponential-backoff retry logic.
"""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from bioagent.logging_config import get_logger
from bioagent.models import RetrievedDocument

logger = get_logger(__name__)

_ESEARCH_URL: str = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
)
_EFETCH_URL: str = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
)


class PubMedClient:
    """Client for retrieving biomedical literature from PubMed via NCBI E-utilities.

    Builds a MeSH-term OR query, retrieves matching PMIDs via ESearch, then
    fetches article metadata via EFetch.  All network calls retry up to three
    times with exponential back-off on ``aiohttp.ClientError`` and
    ``asyncio.TimeoutError``.

    Args:
        api_key: NCBI Entrez API key for elevated rate limits (optional).
        email: Contact email required by NCBI policy (optional).
        max_results: Maximum number of articles to retrieve per query.
        timeout: HTTP request timeout in seconds.
    """

    def __init__(
        self,
        api_key: str = "",
        email: str = "",
        max_results: int = 5,
        timeout: int = 20,
    ) -> None:
        """Initialise the PubMedClient.

        Args:
            api_key: NCBI Entrez API key.
            email: Contact email for NCBI rate-limit policy.
            max_results: Maximum articles to return per search.
            timeout: HTTP timeout in seconds.
        """
        self.api_key: str = api_key
        self.email: str = email
        self.max_results: int = max_results
        self._timeout: aiohttp.ClientTimeout = aiohttp.ClientTimeout(total=timeout)

    async def search(self, mesh_terms: list[str]) -> list[RetrievedDocument]:
        """Search PubMed for articles matching the given MeSH terms.

        Builds a ``"term1"[MeSH Terms] OR "term2"[MeSH Terms]`` query from
        up to 5 terms, then calls ``_esearch`` to get PMIDs and ``_efetch``
        to retrieve article metadata.

        Args:
            mesh_terms: List of MeSH descriptor terms (at most 5 are used).

        Returns:
            List of RetrievedDocument objects from PubMed, possibly empty.
        """
        if not mesh_terms:
            return []

        terms = mesh_terms[:5]
        query = " OR ".join(f'"{t}"[MeSH Terms]' for t in terms)

        try:
            pmids = await self._esearch(query)
            if not pmids:
                return []
            return await self._efetch(pmids)
        except Exception as exc:
            logger.warning("pubmed_search_failed", error=str(exc))
            return []

    @retry(
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _esearch(self, query: str) -> list[str]:
        """Execute an ESearch request and return a list of matching PMIDs.

        Args:
            query: PubMed search query string (MeSH OR expression).

        Returns:
            List of PMID strings, possibly empty.

        Raises:
            aiohttp.ClientError: On HTTP errors after all three retries.
            asyncio.TimeoutError: On timeout after all three retries.
        """
        params: dict[str, str] = {
            "db": "pubmed",
            "retmode": "json",
            "retmax": str(self.max_results),
            "term": query,
        }
        if self.api_key:
            params["api_key"] = self.api_key
        if self.email:
            params["email"] = self.email

        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.get(_ESEARCH_URL, params=params) as resp:
                resp.raise_for_status()
                data: dict[str, Any] = await resp.json(content_type=None)

        esearch_result = data.get("esearchresult", {})
        id_list = esearch_result.get("idlist", [])
        return [str(pmid) for pmid in id_list]

    @retry(
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _efetch(self, pmids: list[str]) -> list[RetrievedDocument]:
        """Fetch article metadata for a list of PMIDs using EFetch.

        Args:
            pmids: List of PubMed ID strings to fetch.

        Returns:
            List of RetrievedDocument objects parsed from the JSON response.

        Raises:
            aiohttp.ClientError: On HTTP errors after all three retries.
            asyncio.TimeoutError: On timeout after all three retries.
        """
        params: dict[str, str] = {
            "db": "pubmed",
            "retmode": "json",
            "id": ",".join(pmids),
        }
        if self.api_key:
            params["api_key"] = self.api_key
        if self.email:
            params["email"] = self.email

        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.get(_EFETCH_URL, params=params) as resp:
                resp.raise_for_status()
                data: dict[str, Any] = await resp.json(content_type=None)

        article_set = data.get("PubmedArticleSet", {})
        articles: Any
        if isinstance(article_set, dict):
            articles = article_set.get("PubmedArticle", [])
        else:
            articles = []

        if not isinstance(articles, list):
            articles = [articles]

        docs: list[RetrievedDocument] = []
        for article in articles:
            if not isinstance(article, dict):
                continue
            doc = self._parse_article(article)
            if doc is not None:
                docs.append(doc)

        return docs

    def _parse_article(self, article: dict[str, Any]) -> RetrievedDocument | None:
        """Parse a single PubmedArticle dict into a RetrievedDocument.

        Args:
            article: PubmedArticle dict from the EFetch JSON response.

        Returns:
            RetrievedDocument instance, or None if essential fields are missing.
        """
        try:
            citation = article.get("MedlineCitation", {})
            if not isinstance(citation, dict):
                return None

            pmid_raw = citation.get("PMID", {})
            pmid = self._extract_text(pmid_raw)
            if not pmid:
                return None

            article_data = citation.get("Article", {})
            if not isinstance(article_data, dict):
                return None

            title = self._extract_text(article_data.get("ArticleTitle", ""))

            abstract_data = article_data.get("Abstract", {})
            abstract_text = ""
            if isinstance(abstract_data, dict):
                abstract_text = self._extract_text(
                    abstract_data.get("AbstractText", "")
                )
            snippet = abstract_text[:500] if abstract_text else ""

            journal = article_data.get("Journal", {})
            pub_date: Any = {}
            if isinstance(journal, dict):
                journal_issue = journal.get("JournalIssue", {})
                if isinstance(journal_issue, dict):
                    pub_date = journal_issue.get("PubDate", {})
            year = (
                self._extract_text(pub_date.get("Year", ""))
                if isinstance(pub_date, dict)
                else ""
            )

            mesh_list = citation.get("MeshHeadingList", {})
            mesh_terms: list[str] = []
            if isinstance(mesh_list, dict):
                headings = mesh_list.get("MeshHeading", [])
                if not isinstance(headings, list):
                    headings = [headings]
                for heading in headings[:10]:
                    if isinstance(heading, dict):
                        descriptor = heading.get("DescriptorName", {})
                        term = self._extract_text(descriptor)
                        if term:
                            mesh_terms.append(term)

            return RetrievedDocument(
                source="PubMed",
                doc_id=pmid,
                title=title,
                snippet=snippet,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                relevance_score=0.0,
                mesh_terms=mesh_terms,
                published_date=year,
            )
        except Exception as exc:
            logger.warning("pubmed_parse_article_failed", error=str(exc))
            return None

    def _extract_text(self, value: Any) -> str:
        """Recursively extract plain text from a PubMed JSON field value.

        Handles three forms returned by EFetch JSON:
        - ``str`` — returned directly.
        - ``dict`` with a ``"#text"`` key — recurses into that key.
        - ``list`` — joins all elements with a space.

        Args:
            value: Raw value from the PubMed JSON response.

        Returns:
            Extracted plain text string, or empty string if value is None.
        """
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            return self._extract_text(value.get("#text", ""))
        if isinstance(value, list):
            return " ".join(self._extract_text(item) for item in value)
        return str(value) if value is not None else ""
