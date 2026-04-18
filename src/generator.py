"""
Vision Language Model Answer Generator using Google Gemini 1.5 Flash.

Takes retrieved page images + user query → generates a grounded,
citation-backed answer by directly reasoning over the visual content.

Gemini 1.5 Flash is chosen for:
  - Excellent vision understanding of charts, tables, equations
  - 1M token context window (can handle multiple full-page images)
  - Cost-effective for high-volume QA
  - Native multimodal input (no image-to-text conversion needed)
"""

import os
from io import BytesIO
from typing import Optional, Generator

import google.generativeai as genai
from PIL import Image
from loguru import logger
from dotenv import load_dotenv

from retriever import RetrievalResult

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)


# ──────────────────────────────────────────────
# System prompt for grounded, faithful answers
# ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are a precise, expert document analyst specializing in NASA technical reports.

You will be given:
1. A user's question
2. One or more page images from NASA technical documents, retrieved as the most relevant context

Your task:
- Answer the question STRICTLY based on what you can see in the provided page images.
- Be specific: reference data, numbers, charts, figures, or tables you observe.
- If a chart or diagram is relevant, describe what it shows and extract values.
- If a table is present, extract and quote specific rows/cells relevant to the question.
- Structure your answer clearly. Use bullet points for multi-part answers.
- End your answer with a "Sources" section listing which pages you used.

IMPORTANT RULES:
- Only use information visible in the provided images.
- If the answer is NOT present in the images, say: "The provided document pages do not contain sufficient information to answer this question."
- Never hallucinate facts not visible in the images.
- Keep answers concise but complete (150-400 words typically).
"""


class AnswerGenerator:
    """
    Generates context-grounded answers using Gemini 1.5 Flash (VLM).

    The generator:
      1. Takes the retrieved page images (from ColPali)
      2. Sends them + the query to Gemini with a grounding system prompt
      3. Returns a faithful, citation-backed answer
    """

    def __init__(self, model_name: str = "gemini-1.5-flash-8b"):
        self.model_name = model_name
        self.model: Optional[genai.GenerativeModel] = None
        self._is_configured = bool(GOOGLE_API_KEY)

    def load(self) -> "AnswerGenerator":
        """Initialize the Gemini model."""
        if not self._is_configured:
            logger.warning("GOOGLE_API_KEY not set. Generator will use mock responses.")
            return self

        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=SYSTEM_PROMPT,
            generation_config=genai.types.GenerationConfig(
                temperature=0.1,        # Low temperature for factual grounding
                max_output_tokens=1024,
                top_p=0.95,
            ),
        )
        logger.info(f"Gemini model loaded: {self.model_name}")
        return self

    def generate(
        self,
        query: str,
        retrieval_results: list[RetrievalResult],
        stream: bool = False,
    ) -> str | Generator:
        """
        Generate a grounded answer from retrieved page images.

        Args:
            query: The user's natural language question
            retrieval_results: Top-K retrieved pages from ColPali
            stream: If True, returns a streaming generator

        Returns:
            Answer string (or generator if stream=True)
        """
        if not retrieval_results:
            return "No relevant document pages were found for your query. Please try rephrasing or uploading a different document."

        if not self._is_configured or self.model is None:
            return self._mock_response(query, retrieval_results)

        # Build multimodal message: [page_image_1, page_image_2, ..., query_text]
        content_parts = []

        for i, result in enumerate(retrieval_results):
            # Add page image
            content_parts.append(
                f"\n--- Page {i+1}: {result.citation} (relevance score: {result.score:.3f}) ---\n"
            )
            content_parts.append(result.page_image)

        content_parts.append(f"\n\n Question: {query}\n\nAnswer:")

        logger.info(f"Generating answer with {len(retrieval_results)} context pages...")

        try:
            if stream:
                response = self.model.generate_content(content_parts, stream=True)
                return self._stream_response(response, retrieval_results)
            else:
                response = self.model.generate_content(content_parts)
                answer = response.text
                answer = self._append_citations(answer, retrieval_results)
                return answer

        except Exception as e:
            logger.error(f" Gemini generation failed: {e}")
            return f"Answer generation failed: {str(e)}\n\nPlease check your API key and try again."

    def _stream_response(
        self,
        response,
        retrieval_results: list[RetrievalResult],
    ) -> Generator:
        """Yield chunks of the streaming response."""
        full_text = ""
        for chunk in response:
            if chunk.text:
                full_text += chunk.text
                yield chunk.text
        # After streaming completes, we could log the full answer
        logger.debug(f"Streamed answer length: {len(full_text)} chars")

    def _append_citations(
        self, answer: str, retrieval_results: list[RetrievalResult]
    ) -> str:
        """Append source citations if not already included by the model."""
        if "Sources" in answer or "Sources:" in answer:
            return answer  # Model included its own citations

        citations = "\n\n---\n **Sources**\n"
        for i, r in enumerate(retrieval_results, 1):
            citations += f"  {i}. {r.citation} (score: {r.score:.3f})\n"
        return answer + citations

    def _mock_response(
        self, query: str, retrieval_results: list[RetrievalResult]
    ) -> str:
        """Fallback mock response when API key is not configured (for demo/testing)."""
        logger.warning("Using MOCK response — set GOOGLE_API_KEY for real answers")

        citations = "\n".join(
            f"  {i+1}. {r.citation}" for i, r in enumerate(retrieval_results)
        )

        return (
            f"**[DEMO MODE — API Key Required]**\n\n"
            f"Your question: *{query}*\n\n"
            f"The system successfully retrieved {len(retrieval_results)} relevant page(s) "
            f"from the NASA document collection using ColPali multi-modal embeddings.\n\n"
            f"To generate real answers, add your `GOOGLE_API_KEY` to the `.env` file.\n\n"
            f"**Retrieved pages:**\n{citations}"
        )