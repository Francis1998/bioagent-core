"""Drug-drug interaction detection client using RxNorm and openFDA APIs.

Interactions are only surfaced as validated warnings when confirmed by at
least two independent data sources (RxNorm + openFDA), reducing the false
positive rate before results reach clinicians.
"""

from __future__ import annotations

import asyncio
import itertools
from typing import Any

import aiohttp
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from bioagent.logging_config import get_logger
from bioagent.models import DrugInteractionWarning, Medication, Severity

logger = get_logger(__name__)

_RXNORM_URL: str = "https://rxnav.nlm.nih.gov/REST/interaction/list.json"
_OPENFDA_URL: str = "https://api.fda.gov/drug/label.json"

_SEVERITY_MAP: dict[str, str] = {
    "minor": "LOW",
    "moderate": "MODERATE",
    "major": "HIGH",
    "contraindicated": "CRITICAL",
}


class DrugInteractionClient:
    """Client for checking drug-drug interactions via RxNorm and openFDA APIs.

    Only interactions confirmed by at least two independent sources are
    returned as ``validated=True`` warnings, preventing unsupported alerts
    from reaching the clinical output.

    Args:
        openfda_api_key: openFDA API key for higher rate limits (optional).
        timeout: HTTP request timeout in seconds.
    """

    def __init__(
        self,
        openfda_api_key: str = "",
        timeout: int = 20,
    ) -> None:
        """Initialise the DrugInteractionClient.

        Args:
            openfda_api_key: openFDA API key for elevated rate limits.
            timeout: HTTP timeout in seconds for each API call.
        """
        self.openfda_api_key: str = openfda_api_key
        self._timeout: aiohttp.ClientTimeout = aiohttp.ClientTimeout(total=timeout)

    async def check_interactions(
        self, medications: list[Medication]
    ) -> list[DrugInteractionWarning]:
        """Check all pairwise drug-drug interactions for a medication list.

        Args:
            medications: Active medication list (minimum 2 required for any
                interactions to be checked).

        Returns:
            List of dual-source-validated DrugInteractionWarning objects.
        """
        if len(medications) < 2:
            return []

        pairs = list(itertools.combinations(medications, 2))
        tasks = [self._check_pair(drug_a, drug_b) for drug_a, drug_b in pairs]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        warnings: list[DrugInteractionWarning] = []
        for result in results:
            if isinstance(result, list):
                warnings.extend(result)
            elif isinstance(result, Exception):
                logger.warning("drug_interaction_pair_error", error=str(result))

        return warnings

    async def _check_pair(
        self, drug_a: Medication, drug_b: Medication
    ) -> list[DrugInteractionWarning]:
        """Check interactions between a specific drug pair.

        Queries both RxNorm and openFDA concurrently.  Only surfaces a
        warning if at least two sources return confirming data.

        Args:
            drug_a: First medication.
            drug_b: Second medication.

        Returns:
            List of validated DrugInteractionWarning objects for this pair.
        """
        rxnorm_result, openfda_result = await asyncio.gather(
            self._query_rxnorm(drug_a, drug_b),
            self._query_openfda(drug_a, drug_b),
            return_exceptions=True,
        )

        rxnorm_data: list[dict[str, Any]] | None = (
            rxnorm_result
            if isinstance(rxnorm_result, list) and rxnorm_result
            else None
        )
        openfda_data: list[dict[str, Any]] | None = (
            openfda_result
            if isinstance(openfda_result, list) and openfda_result
            else None
        )

        sources_found: list[str] = []
        if rxnorm_data is not None:
            sources_found.append("RxNorm")
        if openfda_data is not None:
            sources_found.append("openFDA")

        if len(sources_found) < 2:
            return []

        warnings: list[DrugInteractionWarning] = []

        if rxnorm_data:
            for interaction in rxnorm_data:
                severity_raw = str(interaction.get("severity", "")).lower()
                severity_str = _SEVERITY_MAP.get(severity_raw, "UNKNOWN")
                severity = Severity(severity_str)

                mechanism = ""
                min_concept = interaction.get("minConceptItem", {})
                if isinstance(min_concept, dict):
                    mechanism = min_concept.get("name", "")

                warnings.append(
                    DrugInteractionWarning(
                        drug_a=drug_a.name,
                        drug_b=drug_b.name,
                        severity=severity,
                        mechanism=mechanism,
                        clinical_consequence=str(
                            interaction.get("description", "")
                        ),
                        sources=sources_found,
                        validated=True,
                    )
                )

        if not warnings:
            warnings.append(
                DrugInteractionWarning(
                    drug_a=drug_a.name,
                    drug_b=drug_b.name,
                    severity=Severity.UNKNOWN,
                    mechanism="",
                    clinical_consequence=(
                        "Potential interaction identified from drug label data. "
                        "Clinical review recommended."
                    ),
                    sources=sources_found,
                    validated=True,
                )
            )

        return warnings

    @retry(
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _query_rxnorm(
        self, drug_a: Medication, drug_b: Medication
    ) -> list[dict[str, Any]] | None:
        """Query the RxNorm interaction API for a drug pair.

        Args:
            drug_a: First medication.
            drug_b: Second medication.

        Returns:
            List of interaction dicts if found, or None on no results / error.

        Raises:
            aiohttp.ClientError: On HTTP errors after all three retries.
            asyncio.TimeoutError: On timeout after all three retries.
        """
        params: dict[str, str] = {
            "drugList": f"{drug_a.name};{drug_b.name}",
        }

        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.get(_RXNORM_URL, params=params) as resp:
                if resp.status == 404:
                    return None
                resp.raise_for_status()
                data: dict[str, Any] = await resp.json(content_type=None)

        full_group = data.get("fullInteractionTypeGroup", [])
        if not full_group:
            return None

        interactions: list[dict[str, Any]] = []
        for group in full_group:
            if not isinstance(group, dict):
                continue
            for interaction_type in group.get("fullInteractionType", []):
                if not isinstance(interaction_type, dict):
                    continue
                for pair in interaction_type.get("interactionPair", []):
                    if not isinstance(pair, dict):
                        continue
                    interactions.append(
                        {
                            "severity": pair.get("severity", ""),
                            "description": pair.get("description", ""),
                            "minConceptItem": interaction_type.get(
                                "minConceptItem", {}
                            ),
                        }
                    )

        return interactions if interactions else None

    @retry(
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _query_openfda(
        self, drug_a: Medication, drug_b: Medication
    ) -> list[dict[str, Any]] | None:
        """Query the openFDA drug label API for a potential drug pair interaction.

        Args:
            drug_a: First medication (searched in generic_name field).
            drug_b: Second medication (searched in warnings section).

        Returns:
            List of result dicts if found, or None on no results / error.

        Raises:
            aiohttp.ClientError: On HTTP errors after all three retries.
            asyncio.TimeoutError: On timeout after all three retries.
        """
        query = (
            f'openfda.generic_name:"{drug_a.name}" AND warnings:"{drug_b.name}"'
        )
        params: dict[str, str] = {"search": query, "limit": "1"}
        if self.openfda_api_key:
            params["api_key"] = self.openfda_api_key

        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            async with session.get(_OPENFDA_URL, params=params) as resp:
                if resp.status in {400, 404}:
                    return None
                resp.raise_for_status()
                data: dict[str, Any] = await resp.json(content_type=None)

        results = data.get("results", [])
        return results if results else None

    @staticmethod
    def _map_rxnorm_severity(severity: str) -> str:
        """Map an RxNorm severity string to the internal severity label.

        Args:
            severity: RxNorm severity label (e.g. ``"minor"``, ``"moderate"``).

        Returns:
            Internal severity string: ``"LOW"``, ``"MODERATE"``, ``"HIGH"``,
            ``"CRITICAL"``, or ``"UNKNOWN"``.
        """
        return _SEVERITY_MAP.get(severity.lower(), "UNKNOWN")
