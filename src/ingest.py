"""
src/ingest.py
-------------
Multi-Modal Ingestion Pipeline using ColPali.

ColPali treats each PDF page as a visual image, generating multi-vector
patch embeddings via a PaliGemma-based vision encoder + ColBERT projection.

This completely eliminates:
  - OCR pipelines
  - Layout detection models
  - Text chunking strategies
  - Figure/table captioning models

All information — text, tables, charts, equations, images — is captured
as visual patch embeddings in a unified latent space.

Usage:
    python src/ingest.py --pdf_dir data/pdfs/ --index_name nasa_index
"""

import os
import json
import time
import argparse
from pathlib import Path
from typing import Optional

import torch
from loguru import logger
from dotenv import load_dotenv
from byaldi import RAGMultiModalModel

load_dotenv()


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
COLPALI_MODEL = os.getenv("COLPALI_MODEL", "vidore/colpali-v1.2")
INDEX_DIR = Path(os.getenv("INDEX_DIR", "./index"))


class ColPaliIngester:
    """
    Handles the full ingestion pipeline:
      1. Load ColPali model (vidore/colpali-v1.2)
      2. Convert PDF pages → image patches
      3. Generate multi-vector embeddings per page
      4. Store index in FAISS for fast retrieval

    Attributes:
        model: Byaldi RAGMultiModalModel wrapper around ColPali
        index_name: Unique identifier for this document collection
        index_path: Directory where the FAISS index is persisted
        metadata: Dict mapping doc_id → {filename, page_num, ...}
    """

    def __init__(self, index_name: str = "nasa_index", device: Optional[str] = None):
        self.index_name = index_name
        self.index_path = INDEX_DIR / index_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.metadata: dict = {}
        self.model: Optional[RAGMultiModalModel] = None

        logger.info(f" Device: {self.device}")
        logger.info(f" ColPali checkpoint: {COLPALI_MODEL}")

    def load_model(self) -> None:
        """Load the ColPali model from HuggingFace Hub."""
        logger.info(f"Loading ColPali model ({COLPALI_MODEL})...")
        start = time.time()

        self.model = RAGMultiModalModel.from_pretrained(
            COLPALI_MODEL,
            verbose=1,
            device="cpu",

        )

        elapsed = time.time() - start
        logger.info(f"ColPali loaded in {elapsed:.1f}s")

    def load_existing_index(self) -> bool:
        """Load a previously built index if it exists."""
        index_json = self.index_path / ".byaldi" / f"{self.index_name}.json"
        if self.index_path.exists() and index_json.exists():
            logger.info(f"Loading existing index from: {self.index_path}")
            self.model = RAGMultiModalModel.from_index(
                str(self.index_path / ".byaldi" / self.index_name)
            )
            # Load metadata
            meta_path = self.index_path / "metadata.json"
            if meta_path.exists():
                with open(meta_path) as f:
                    self.metadata = json.load(f)
            logger.info(f"Loaded index with {len(self.metadata)} pages")
            return True
        return False
    

    def index_documents(self, pdf_dir: str, overwrite: bool = False) -> dict:
        """
        Index all PDFs in the given directory using ColPali.

        Each PDF page is:
          1. Rendered as a high-resolution image (300 DPI)
          2. Divided into 16×16 patches by PaliGemma's ViT encoder
          3. Projected to a 128-dim ColBERT-style multi-vector space
          4. Stored in FAISS for late-interaction MaxSim retrieval

        Args:
            pdf_dir: Path to directory containing PDF files
            overwrite: If True, rebuild index even if one exists

        Returns:
            metadata dict with page-level information
        """
        import os
        os.environ["PATH"] = r"D:\poppler-25.12.0\Library\bin" + os.pathsep + os.environ.get("PATH", "")    
            
        pdf_dir = Path(pdf_dir)
        pdf_files = sorted(pdf_dir.glob("*.pdf"))

        if not pdf_files:
            raise FileNotFoundError(f"No PDFs found in {pdf_dir}")

        logger.info(f" Found {len(pdf_files)} PDFs to index:")
        for p in pdf_files:
            logger.info(f"   {p.name}")

        if self.model is None:
            self.load_model()

        # ColPali / Byaldi indexes an entire directory at once
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        logger.info("\n Starting ColPali indexing pipeline...")
        logger.info("   Each page → image → ViT patches → multi-vector embeddings → FAISS")
        start = time.time()

        self.model.index(
            input_path=str(pdf_dir),
            index_name=self.index_name,
            store_collection_with_index=True,   # Store page images alongside embeddings
            overwrite=overwrite,
        )

        elapsed = time.time() - start
        logger.info(f" Indexing complete in {elapsed:.1f}s")

        # Build metadata mapping: page_id → source info
        self.metadata = self._build_metadata(pdf_files)
        self._save_metadata()

        return self.metadata

    def _build_metadata(self, pdf_files: list[Path]) -> dict:
        """Build a page-level metadata registry for citation attribution."""
        import fitz  # PyMuPDF

        metadata = {}
        page_id = 0

        for pdf_path in pdf_files:
            try:
                doc = fitz.open(str(pdf_path))
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    # Extract a short text snippet for citation display
                    text_snippet = page.get_text()[:300].strip().replace("\n", " ")

                    metadata[str(page_id)] = {
                        "filename": pdf_path.name,
                        "doc_title": pdf_path.stem.replace("_", " ").title(),
                        "page_num": page_num + 1,
                        "total_pages": len(doc),
                        "text_snippet": text_snippet,
                        "pdf_path": str(pdf_path),
                    }
                    page_id += 1
                doc.close()
            except Exception as e:
                logger.warning(f"  Could not read metadata from {pdf_path.name}: {e}")

        logger.info(f" Metadata built for {len(metadata)} pages across {len(pdf_files)} documents")
        return metadata

    def _save_metadata(self) -> None:
        """Persist metadata to disk alongside the index."""
        meta_path = INDEX_DIR / self.index_name / "metadata.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w") as f:
            json.dump(self.metadata, f, indent=2)
        logger.info(f" Metadata saved to {meta_path}")

    def get_stats(self) -> dict:
        """Return indexing statistics."""
        return {
            "index_name": self.index_name,
            "index_path": str(self.index_path),
            "total_pages": len(self.metadata),
            "unique_documents": len(set(v["filename"] for v in self.metadata.values())),
            "device": self.device,
            "colpali_model": COLPALI_MODEL,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Index PDFs using ColPali multi-modal embeddings"
    )
    parser.add_argument("--pdf_dir", default="./data/pdfs", help="Directory of PDF files")
    parser.add_argument("--index_name", default="nasa_index", help="Name for the FAISS index")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing index")
    args = parser.parse_args()

    ingester = ColPaliIngester(index_name=args.index_name)

    # Try loading existing index first
    if not args.overwrite and ingester.load_existing_index():
        logger.info("  Using existing index. Pass --overwrite to rebuild.")
    else:
        ingester.index_documents(pdf_dir=args.pdf_dir, overwrite=args.overwrite)

    stats = ingester.get_stats()
    logger.info("\n Index Statistics:")
    for k, v in stats.items():
        logger.info(f"   {k}: {v}")


if __name__ == "__main__":
    main()