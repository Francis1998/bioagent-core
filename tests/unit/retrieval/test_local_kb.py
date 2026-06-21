"""Tests for LocalKnowledgeBase hybrid retrieval."""

from __future__ import annotations

import json
import os
import tempfile
from typing import TYPE_CHECKING

import pytest

from bioagent.models import ClinicalEntity
from bioagent.retrieval.local_kb import LocalKnowledgeBase, build_sample_index

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.fixtures import FixtureRequest
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from pytest_mock.plugin import MockerFixture


@pytest.fixture()
def sample_dir() -> str:
    """Create a temporary directory with a sample KB index."""
    with tempfile.TemporaryDirectory() as tmpdir:
        build_sample_index(output_dir=tmpdir)
        yield tmpdir


class TestLocalKnowledgeBase:
    """Tests for LocalKnowledgeBase search."""

    def test_loads_sample_index(self, sample_dir: str) -> None:
        """LocalKnowledgeBase must load sample docs without error."""
        kb = LocalKnowledgeBase(index_path=sample_dir, top_k=3)
        kb.load()
        assert len(kb._docs) > 0

    def test_search_returns_results(self, sample_dir: str) -> None:
        """A relevant query must return at least one document."""
        kb = LocalKnowledgeBase(index_path=sample_dir, top_k=3)
        kb.load()
        results = kb.search([ClinicalEntity(text="diabetes", label="DISEASE")])
        assert len(results) > 0

    def test_scores_in_unit_interval(self, sample_dir: str) -> None:
        """Relevance scores must be in [0, 1]."""
        kb = LocalKnowledgeBase(index_path=sample_dir, top_k=5)
        kb.load()
        for doc in kb.search([ClinicalEntity(text="metformin", label="CHEMICAL")]):
            assert 0.0 <= doc.relevance_score <= 1.0

    def test_missing_path_returns_empty(self) -> None:
        """Non-existent index path must return empty results without raising."""
        kb = LocalKnowledgeBase(index_path="/nonexistent/path/")
        results = kb.search([ClinicalEntity(text="diabetes", label="DISEASE")])
        assert results == []


class TestBuildSampleIndex:
    """Tests for build_sample_index utility."""

    def test_creates_docs_jsonl(self) -> None:
        """build_sample_index must create docs.jsonl."""
        with tempfile.TemporaryDirectory() as tmpdir:
            build_sample_index(output_dir=tmpdir)
            assert os.path.exists(os.path.join(tmpdir, "docs.jsonl"))

    def test_docs_are_valid_json(self) -> None:
        """Every line in docs.jsonl must be valid JSON with title and text."""
        with tempfile.TemporaryDirectory() as tmpdir:
            build_sample_index(output_dir=tmpdir)
            with open(os.path.join(tmpdir, "docs.jsonl")) as f:
                for line in f:
                    doc = json.loads(line)
                    assert "title" in doc
                    assert "text" in doc
