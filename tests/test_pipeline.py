"""
tests/test_pipeline.py
----------------------
Unit tests for the Multi-Modal RAG pipeline components.

Run with:
    pytest tests/test_pipeline.py -v
"""

import sys
import json
import tempfile
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────
@pytest.fixture
def sample_image():
    """Create a small test image."""
    img = Image.new("RGB", (200, 300), color=(30, 40, 60))
    return img


@pytest.fixture
def sample_metadata():
    return {
        "0": {
            "filename": "apollo_guidance_computer.pdf",
            "doc_title": "Apollo Guidance Computer",
            "page_num": 1,
            "total_pages": 45,
            "text_snippet": "This report describes the Apollo Guidance Computer design...",
            "pdf_path": "/data/pdfs/apollo_guidance_computer.pdf",
        },
        "1": {
            "filename": "apollo_guidance_computer.pdf",
            "doc_title": "Apollo Guidance Computer",
            "page_num": 2,
            "total_pages": 45,
            "text_snippet": "The navigation equations are based on Newtonian mechanics...",
            "pdf_path": "/data/pdfs/apollo_guidance_computer.pdf",
        },
    }


# ──────────────────────────────────────────────
# Utils tests
# ──────────────────────────────────────────────
class TestUtils:
    def test_pil_to_base64_roundtrip(self, sample_image):
        from utils import pil_to_base64, base64_to_pil

        b64 = pil_to_base64(sample_image)
        assert isinstance(b64, str)
        assert len(b64) > 100  # Should have meaningful content

        restored = base64_to_pil(b64)
        assert restored.size == sample_image.size
        assert restored.mode == "RGB"

    def test_resize_image_for_display(self, sample_image):
        from utils import resize_image_for_display

        # Image is 200x300 — below max, so should stay the same
        resized = resize_image_for_display(sample_image, max_width=800, max_height=1200)
        assert resized.size == (200, 300)

        # Create a large image — should be resized
        large = Image.new("RGB", (2000, 3000))
        resized_large = resize_image_for_display(large, max_width=800, max_height=1200)
        assert resized_large.width <= 800
        assert resized_large.height <= 1200

    def test_format_file_size(self):
        from utils import format_file_size

        assert format_file_size(500) == "500.0 B"
        assert format_file_size(1024) == "1.0 KB"
        assert format_file_size(1024 * 1024) == "1.0 MB"

    def test_check_dependencies(self):
        from utils import check_dependencies

        deps = check_dependencies()
        assert isinstance(deps, dict)
        assert "torch" in deps
        assert "byaldi" in deps
        assert "PIL" in deps
        # PIL should always be available (it's a test dep)
        assert deps["PIL"] is True


# ──────────────────────────────────────────────
# RetrievalResult tests
# ──────────────────────────────────────────────
class TestRetrievalResult:
    def test_citation_format(self, sample_image, sample_metadata):
        from retriever import RetrievalResult

        result = RetrievalResult(
            doc_id=0,
            score=0.87,
            page_image=sample_image,
            metadata=sample_metadata["0"],
        )

        assert "Apollo Guidance Computer" in result.citation
        assert "1" in result.citation  # page_num

    def test_base64_image_lazy(self, sample_image, sample_metadata):
        from retriever import RetrievalResult

        result = RetrievalResult(
            doc_id=0,
            score=0.87,
            page_image=sample_image,
            metadata=sample_metadata["0"],
        )

        assert result._base64_cache is None  # Not computed yet
        b64 = result.base64_image
        assert isinstance(b64, str)
        assert len(b64) > 0
        # Second call should use cache
        assert result._base64_cache is not None
        assert result.base64_image == b64

    def test_repr(self, sample_image, sample_metadata):
        from retriever import RetrievalResult

        result = RetrievalResult(
            doc_id=5,
            score=0.73,
            page_image=sample_image,
            metadata=sample_metadata["0"],
        )

        r = repr(result)
        assert "doc_id=5" in r
        assert "0.730" in r


# ──────────────────────────────────────────────
# Generator tests (mocked Gemini)
# ──────────────────────────────────────────────
class TestAnswerGenerator:
    def test_mock_response_without_api_key(self, sample_image, sample_metadata):
        """When no API key is set, generator should return mock response."""
        from retriever import RetrievalResult
        from generator import AnswerGenerator

        results = [
            RetrievalResult(0, 0.9, sample_image, sample_metadata["0"]),
            RetrievalResult(1, 0.75, sample_image, sample_metadata["1"]),
        ]

        gen = AnswerGenerator()
        gen._is_configured = False  # Force mock mode
        gen.model = None

        response = gen.generate("What is the Apollo computer?", results)
        assert isinstance(response, str)
        assert len(response) > 0
        assert "DEMO MODE" in response or "Apollo" in response or "API Key" in response

    def test_empty_results(self):
        from generator import AnswerGenerator

        gen = AnswerGenerator()
        gen._is_configured = False
        response = gen.generate("any question", [])
        assert "No relevant document pages" in response or len(response) > 0

    def test_append_citations(self, sample_image, sample_metadata):
        from retriever import RetrievalResult
        from generator import AnswerGenerator

        results = [RetrievalResult(0, 0.9, sample_image, sample_metadata["0"])]
        gen = AnswerGenerator()

        answer_without_citations = "The guidance computer used rope memory."
        final = gen._append_citations(answer_without_citations, results)
        assert "Sources" in final
        assert "Apollo Guidance Computer" in final

        # Should not double-append if sources already present
        answer_with_sources = "The computer was advanced.\n\n📚 Sources\n  1. ..."
        final2 = gen._append_citations(answer_with_sources, results)
        assert final2.count("Sources") == 1


# ──────────────────────────────────────────────
# Evaluation suite tests
# ──────────────────────────────────────────────
class TestEvaluator:
    def test_benchmark_queries_structure(self):
        from evaluate import BENCHMARK_QUERIES

        assert len(BENCHMARK_QUERIES) > 0
        for q in BENCHMARK_QUERIES:
            assert "id" in q
            assert "type" in q
            assert "query" in q
            assert "difficulty" in q
            assert q["difficulty"] in ("easy", "medium", "hard")
            assert q["type"] in ("text", "chart", "table", "equation", "synthesis")

    def test_eval_result_dataclass(self):
        from evaluate import EvalResult

        r = EvalResult(
            query_id="T1",
            query="test query",
            query_type="text",
            difficulty="easy",
        )
        assert r.answer == ""
        assert r.error is None
        assert r.retrieved_pages == []


# ──────────────────────────────────────────────
# Integration smoke test (no GPU required)
# ──────────────────────────────────────────────
class TestIntegrationSmoke:
    def test_download_dataset_imports(self):
        from download_dataset import NASA_REPORTS, ARXIV_FALLBACKS

        assert len(NASA_REPORTS) > 0
        for name, url, desc in NASA_REPORTS:
            assert name.endswith(".pdf")
            assert url.startswith("https://")
            assert len(desc) > 5

    def test_ingester_device_detection(self):
        """ColPaliIngester should detect CPU if CUDA unavailable."""
        import torch
        from ingest import ColPaliIngester

        ingester = ColPaliIngester(index_name="test_index")
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        assert ingester.device == expected


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])