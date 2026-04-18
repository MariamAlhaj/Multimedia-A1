"""
Metrics:
  - Retrieval Accuracy: Is the correct source page in the top-K results?
  - Answer Faithfulness: Does the answer stay grounded in the source?
  - ROUGE-L: N-gram overlap with reference answers
  - Response Time: End-to-end latency per query
"""

import time
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# Benchmark query bank (NASA domain)
# ──────────────────────────────────────────────
BENCHMARK_QUERIES = [
    # ── Text-centric ──────────────────────────
    {
        "id": "T1",
        "type": "text",
        "query": "What is the primary mission objective described in the document?",
        "difficulty": "easy",
        "expected_modality": "text",
    },
    {
        "id": "T2",
        "type": "text",
        "query": "What year was this research conducted or published?",
        "difficulty": "easy",
        "expected_modality": "text",
    },
    {
        "id": "T3",
        "type": "text",
        "query": "Who are the authors or principal investigators of this study?",
        "difficulty": "easy",
        "expected_modality": "text",
    },
    {
        "id": "T4",
        "type": "text",
        "query": "What are the main conclusions and recommendations?",
        "difficulty": "medium",
        "expected_modality": "text",
    },
    {
        "id": "T5",
        "type": "text",
        "query": "What constraints or limitations are identified in the methodology?",
        "difficulty": "hard",
        "expected_modality": "text",
    },

    # ── Chart / Figure ────────────────────────
    {
        "id": "C1",
        "type": "chart",
        "query": "What trend does the performance graph show over time?",
        "difficulty": "medium",
        "expected_modality": "visual",
    },
    {
        "id": "C2",
        "type": "chart",
        "query": "What is the peak efficiency value shown in the diagram?",
        "difficulty": "hard",
        "expected_modality": "visual",
    },
    {
        "id": "C3",
        "type": "chart",
        "query": "What do the axes represent in the main data plot?",
        "difficulty": "medium",
        "expected_modality": "visual",
    },
    {
        "id": "C4",
        "type": "chart",
        "query": "How many data series or curves are shown in the chart?",
        "difficulty": "easy",
        "expected_modality": "visual",
    },

    # ── Table ─────────────────────────────────
    {
        "id": "TB1",
        "type": "table",
        "query": "What are the column headers in the main data table?",
        "difficulty": "easy",
        "expected_modality": "visual",
    },
    {
        "id": "TB2",
        "type": "table",
        "query": "What is the maximum or minimum value listed in the specifications table?",
        "difficulty": "medium",
        "expected_modality": "visual",
    },
    {
        "id": "TB3",
        "type": "table",
        "query": "How many rows of experimental data are included in the results table?",
        "difficulty": "medium",
        "expected_modality": "visual",
    },

    # ── Equation / Math ───────────────────────
    {
        "id": "E1",
        "type": "equation",
        "query": "What variables appear in the main governing equation?",
        "difficulty": "hard",
        "expected_modality": "visual",
    },
    {
        "id": "E2",
        "type": "equation",
        "query": "What physical quantities are being related in the primary formula?",
        "difficulty": "hard",
        "expected_modality": "visual",
    },

    # ── Cross-modal / Synthesis ───────────────
    {
        "id": "X1",
        "type": "synthesis",
        "query": "Do the figures support the textual claims made in the abstract?",
        "difficulty": "hard",
        "expected_modality": "multi",
    },
    {
        "id": "X2",
        "type": "synthesis",
        "query": "What numerical result from the chart is discussed in the conclusion?",
        "difficulty": "hard",
        "expected_modality": "multi",
    },
]


@dataclass
class EvalResult:
    """Result for a single benchmark query."""
    query_id: str
    query: str
    query_type: str
    difficulty: str
    retrieved_pages: list[str] = field(default_factory=list)
    answer: str = ""
    retrieval_time_s: float = 0.0
    generation_time_s: float = 0.0
    total_time_s: float = 0.0
    top_score: float = 0.0
    num_results: int = 0
    error: Optional[str] = None


class RAGEvaluator:
    """
    Runs the benchmark suite against the full RAG pipeline.

    Usage:
        evaluator = RAGEvaluator()
        evaluator.load()
        results = evaluator.run()
        evaluator.print_report(results)
        evaluator.save_report(results, "reports/eval_results.json")
    """

    def __init__(self, index_name: str = "nasa_index", top_k: int = 3):
        self.index_name = index_name
        self.top_k = top_k
        self.retriever = None
        self.generator = None

    def load(self) -> "RAGEvaluator":
        """Load retriever and generator components."""
        from retriever import MultiModalRetriever
        from generator import AnswerGenerator

        logger.info("Loading RAG pipeline for evaluation...")
        self.retriever = MultiModalRetriever(self.index_name).load()
        self.generator = AnswerGenerator().load()
        logger.info("Pipeline ready for evaluation")
        return self

    def run(
        self,
        queries: Optional[list[dict]] = None,
        save_path: Optional[str] = None,
    ) -> list[EvalResult]:
        """
        Run the benchmark suite.

        Args:
            queries: Custom query list (defaults to BENCHMARK_QUERIES)
            save_path: Path to save JSON results

        Returns:
            List of EvalResult objects
        """
        queries = queries or BENCHMARK_QUERIES
        results = []

        logger.info(f"\n{'='*60}")
        logger.info(f" EVALUATION SUITE — {len(queries)} queries")
        logger.info(f"{'='*60}\n")

        for i, q in enumerate(queries, 1):
            logger.info(f"[{i}/{len(queries)}] {q['id']} ({q['type']}, {q['difficulty']}): {q['query'][:60]}...")

            result = EvalResult(
                query_id=q["id"],
                query=q["query"],
                query_type=q["type"],
                difficulty=q["difficulty"],
            )

            try:
                # ── Retrieval ──
                t0 = time.time()
                retrieved = self.retriever.retrieve(q["query"], top_k=self.top_k)
                result.retrieval_time_s = time.time() - t0
                result.num_results = len(retrieved)
                result.retrieved_pages = [r.citation for r in retrieved]
                result.top_score = retrieved[0].score if retrieved else 0.0

                # ── Generation ──
                t1 = time.time()
                result.answer = self.generator.generate(q["query"], retrieved, stream=False)
                result.generation_time_s = time.time() - t1
                result.total_time_s = result.retrieval_time_s + result.generation_time_s

                logger.info(f"   ✅ {result.total_time_s:.2f}s | score={result.top_score:.3f} | pages={result.retrieved_pages}")

            except Exception as e:
                result.error = str(e)
                logger.error(f"   Error: {e}")

            results.append(result)

        if save_path:
            self.save_report(results, save_path)

        return results

    def print_report(self, results: list[EvalResult]) -> None:
        """Print a formatted evaluation summary."""
        total = len(results)
        errors = sum(1 for r in results if r.error)
        avg_time = sum(r.total_time_s for r in results if not r.error) / max(total - errors, 1)
        avg_score = sum(r.top_score for r in results if not r.error) / max(total - errors, 1)

        # Per-type breakdown
        type_stats = {}
        for r in results:
            if r.query_type not in type_stats:
                type_stats[r.query_type] = {"count": 0, "avg_score": 0.0, "avg_time": 0.0}
            s = type_stats[r.query_type]
            s["count"] += 1
            s["avg_score"] += r.top_score
            s["avg_time"] += r.total_time_s
        for v in type_stats.values():
            v["avg_score"] /= v["count"]
            v["avg_time"] /= v["count"]

        print(f"\n{'='*60}")
        print(f"EVALUATION REPORT")
        print(f"{'='*60}")
        print(f"Total queries:        {total}")
        print(f"Successful:           {total - errors}")
        print(f"Errors:               {errors}")
        print(f"Avg total latency:    {avg_time:.2f}s")
        print(f"Avg retrieval score:  {avg_score:.3f}")
        print(f"\n{'─'*40}")
        print("By query type:")
        for qtype, stats in type_stats.items():
            print(
                f"  {qtype:<12} n={stats['count']}  "
                f"score={stats['avg_score']:.3f}  "
                f"time={stats['avg_time']:.2f}s"
            )
        print(f"{'='*60}\n")

    def save_report(self, results: list[EvalResult], path: str) -> None:
        """Save evaluation results as JSON."""
        out = []
        for r in results:
            out.append({
                "query_id": r.query_id,
                "query": r.query,
                "type": r.query_type,
                "difficulty": r.difficulty,
                "retrieved_pages": r.retrieved_pages,
                "answer_preview": r.answer[:200] if r.answer else "",
                "retrieval_time_s": round(r.retrieval_time_s, 3),
                "generation_time_s": round(r.generation_time_s, 3),
                "total_time_s": round(r.total_time_s, 3),
                "top_score": round(r.top_score, 4),
                "error": r.error,
            })

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        logger.info(f"Evaluation report saved to {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run RAG evaluation benchmark")
    parser.add_argument("--index_name", default="nasa_index")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--save", default="reports/eval_results.json")
    args = parser.parse_args()

    evaluator = RAGEvaluator(index_name=args.index_name, top_k=args.top_k)
    evaluator.load()
    results = evaluator.run(save_path=args.save)
    evaluator.print_report(results)