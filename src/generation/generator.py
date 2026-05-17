from __future__ import annotations

from dataclasses import dataclass

from src.config import AppConfig, get_config
from src.generation.prompt_templates import SYSTEM_INSTRUCTION, build_rag_prompt, format_citations
from src.retrieval.schemas import RetrievalResult


@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    prompt: str
    citations: str
    model: str


class GeminiRAGGenerator:
    def __init__(
        self,
        config: AppConfig | None = None,
        model_name: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> None:
        self.config = config or get_config()
        self.model_name = model_name or self.config.gemini_model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    def generate(
        self,
        query: str,
        results: list[RetrievalResult],
        max_context_chars: int = 12_000,
        answer_style: str = "balanced",
    ) -> RAGAnswer:
        if not self.config.gemini_api_key or self.config.gemini_api_key == "YOUR_KEY_HERE":
            raise ValueError("GEMINI_API_KEY is required to call Gemini.")

        prompt = build_rag_prompt(
            query=query,
            results=results,
            max_context_chars=max_context_chars,
            answer_style=answer_style,
        )
        citations = format_citations(results)

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError("Install google-genai to use GeminiRAGGenerator.") from exc

        # Gemini chỉ nhận prompt đã được grounding bằng context retrieval, không tự đi tìm nguồn ngoài.
        client = genai.Client(api_key=self.config.gemini_api_key)
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            ),
        )
        answer = getattr(response, "text", None) or str(response)
        return RAGAnswer(answer=answer.strip(), prompt=prompt, citations=citations, model=self.model_name)
