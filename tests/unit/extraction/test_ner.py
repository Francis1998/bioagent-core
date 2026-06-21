"""Tests for the EntityExtractor (fallback/regex mode)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from bioagent.extraction.ner import EntityExtractor
from bioagent.models import ClinicalEntity

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.fixtures import FixtureRequest
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from pytest_mock.plugin import MockerFixture


@pytest.fixture()
def extractor() -> EntityExtractor:
    """Return EntityExtractor in regex fallback mode."""
    return EntityExtractor(use_fallback=True)


class TestEntityExtractor:
    """Tests for regex-based entity extraction."""

    @pytest.mark.asyncio()
    async def test_extract_disease(self, extractor: EntityExtractor) -> None:
        """Diabetes must be extracted as DISEASE."""
        entities = await extractor.extract("Patient with diabetes and hypertension")
        texts = {e.text.lower() for e in entities}
        assert "diabetes" in texts

    @pytest.mark.asyncio()
    async def test_extract_chemical(self, extractor: EntityExtractor) -> None:
        """Metformin must be extracted as CHEMICAL."""
        entities = await extractor.extract("Taking metformin 500mg daily")
        labels = {e.label for e in entities}
        assert "CHEMICAL" in labels

    @pytest.mark.asyncio()
    async def test_empty_text_returns_empty(self, extractor: EntityExtractor) -> None:
        """Empty text must return empty list."""
        assert await extractor.extract("") == []

    @pytest.mark.asyncio()
    async def test_no_duplicates(self, extractor: EntityExtractor) -> None:
        """Same term repeated must appear only once."""
        entities = await extractor.extract("diabetes diabetes diabetes")
        texts = [e.text.lower() for e in entities]
        assert texts.count("diabetes") == 1

    @pytest.mark.asyncio()
    async def test_entities_sorted_by_position(self, extractor: EntityExtractor) -> None:
        """Entities must be sorted by start_char ascending."""
        entities = await extractor.extract("hypertension and diabetes with metformin")
        positions = [e.start_char for e in entities if e.start_char is not None]
        assert positions == sorted(positions)

    def test_get_mesh_terms(self, extractor: EntityExtractor) -> None:
        """get_mesh_terms must only return DISEASE/CHEMICAL/GENE entities."""
        entities = [ClinicalEntity(text="diabetes", label="DISEASE"), ClinicalEntity(text="metformin", label="CHEMICAL"), ClinicalEntity(text="bacteria", label="ORGANISM")]
        mesh = extractor.get_mesh_terms(entities)
        assert "Diabetes" in mesh
        assert "Metformin" in mesh
        assert "Bacteria" not in mesh
