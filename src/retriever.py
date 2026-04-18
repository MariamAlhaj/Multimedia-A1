"""
Multi-Modal Retrieval Engine using ColPali Late-Interaction Scoring.

ColBERT-style "late interaction":
  - Each query token gets an embedding
  - Each document page is represented by patch embeddings
  - MaxSim: for each query token, find the most similar patch
  - Final score = sum of MaxSim scores across all query tokens

"""

import os
import json
import base64
from io import BytesIO
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from loguru import logger
from dotenv import load_dotenv
from byaldi import RAGMultiModalModel

load_dotenv()

COLPALI_MODEL = os.getenv("COLPALI_MODEL", "vidore/colpali-v1.2")
INDEX_DIR = Path(os.getenv("INDEX_DIR", "./index"))
TOP_K = int(os.getenv("TOP_K", "3"))


class RetrievalResult:
    """
    Represents a single retrieved document page.

    Attributes:
        doc_id: Page identifier in the index
        score: Late-interaction MaxSim score (higher = more relevant)
        page_image: PIL Image of the page
        metadata: Source attribution info (filename, page number, etc.)
        base64_image: Base64-encoded image for Streamlit display
    """

    def __init__(
        self,
        doc_id: int,
        score: float,
        page_image: Image.Image,
        metadata: dict,
    ):
        self.doc_id = doc_id
        self.score = score
        self.page_image = page_image
        self.metadata = metadata
        self._base64_cache: Optional[str] = None

    @property
    def base64_image(self) -> str:
        """Lazy-compute base64 encoding of the page image."""
        if self._base64_cache is None:
            buf = BytesIO()
            self.page_image.save(buf, format="PNG")
            self._base64_cache = base64.b64encode(buf.getvalue()).decode()
        return self._base64_cache

    @property
    def citation(self) -> str:
        """Human-readable citation string."""
        meta = self.metadata
        return (
            f" {meta.get('doc_title', meta.get('filename', 'Unknown'))}, "
            f"p. {meta.get('page_num', '?')} / {meta.get('total_pages', '?')}"
        )

    def __repr__(self):
        return f"RetrievalResult(doc_id={self.doc_id}, score={self.score:.3f}, source={self.citation})"


class MultiModalRetriever:
    """
    Retrieves the most relevant PDF pages for a natural language query
    using ColPali's late-interaction multi-vector similarity.

    Pipeline:
        query (text) → ColPali query encoder → query token embeddings
            → MaxSim vs stored page patch embeddings (FAISS)
            → Top-K pages ranked by late-interaction score
            → Pages decoded as images + metadata for VLM generation
    """

    def __init__(self, index_name: str = "nasa_index"):
        self.index_name = index_name
        self.index_path = INDEX_DIR / index_name
        self.model: Optional[RAGMultiModalModel] = None
        self.metadata: dict = {}

    def load(self) -> "MultiModalRetriever":
        """Load the ColPali model and FAISS index from disk."""
        logger.info(f"Loading retrieval index: {self.index_name}")

        self.model = RAGMultiModalModel.from_index(
            index_path=self.index_name,
            index_root=".byaldi",
            verbose=0,
            device="cpu",
        )

        # Load page metadata
        meta_path = Path("index") / self.index_name / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                self.metadata = json.load(f)
            logger.info(f"✅ Loaded metadata for {len(self.metadata)} pages")
        else:
            logger.warning("No metadata.json found. Citations will be limited.")

        return self

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[RetrievalResult]:
        """
        Retrieve the top-K most relevant pages for a query.

        Args:
            query: Natural language question
            top_k: Number of pages to return

        Returns:
            List of RetrievalResult objects, ranked by MaxSim score
        """
        if self.model is None:
            raise RuntimeError("Call .load() before retrieving.")

        logger.info(f"Query: '{query}' | top_k={top_k}")

        # ColPali late-interaction search
        results = self.model.search(query, k=top_k)

        logger.info(f"Retrieved {len(results)} pages")

        retrieval_results = []
        for r in results:
            doc_id = r.doc_id
            score = r.score
            page_image = r.base64  # Byaldi returns base64 or PIL depending on version

            # Decode image
            if isinstance(page_image, str):
                img_data = base64.b64decode(page_image)
                page_image = Image.open(BytesIO(img_data)).convert("RGB")
            elif isinstance(page_image, bytes):
                page_image = Image.open(BytesIO(page_image)).convert("RGB")

            # Get metadata
            meta = self.metadata.get(str(doc_id), {
                "filename": f"document_{doc_id}",
                "doc_title": f"Document {doc_id}",
                "page_num": r.page_num if hasattr(r, 'page_num') else "?",
                "total_pages": "?",
                "text_snippet": "",
            })

            result = RetrievalResult(
                doc_id=doc_id,
                score=score,
                page_image=page_image,
                metadata=meta,
            )
            retrieval_results.append(result)
            logger.debug(f"   {result}")

        return retrieval_results

    def retrieve_with_fallback(self, query: str, top_k: int = TOP_K) -> list[RetrievalResult]:
        """
        Retrieve pages with automatic re-ranking fallback.

        If the top result score is very low (< 0.5), widens the search
        and applies a simple heuristic re-ranker based on query keyword overlap
        in the page's text snippet.
        """
        results = self.retrieve(query, top_k=max(top_k * 2, 6))

        if results and results[0].score < 0.5:
            logger.warning("Low retrieval confidence — applying keyword re-ranking")
            query_tokens = set(query.lower().split())
            for r in results:
                snippet_tokens = set(r.metadata.get("text_snippet", "").lower().split())
                overlap = len(query_tokens & snippet_tokens)
                r.score += overlap * 0.05  # small boost for keyword overlap
            results.sort(key=lambda x: x.score, reverse=True)

        return results[:top_k]