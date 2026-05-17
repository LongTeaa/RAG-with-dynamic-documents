from __future__ import annotations

from collections.abc import Sequence

from src.retrieval.schemas import RetrievalResult


SYSTEM_INSTRUCTION = """Bạn là trợ lý RAG trả lời bằng tiếng Việt.
Chỉ sử dụng thông tin trong phần CONTEXT được cung cấp.
Nếu context không đủ để trả lời, hãy nói rõ rằng không tìm thấy thông tin trong tài liệu.
Không bịa nguồn, không dùng kiến thức bên ngoài để bổ sung chi tiết.
Khi dùng thông tin từ context, trích dẫn bằng marker dạng [1], [2],... tương ứng với từng nguồn.
"""


def build_rag_prompt(
    query: str,
    results: Sequence[RetrievalResult],
    max_context_chars: int = 12_000,
    answer_style: str = "balanced",
) -> str:
    context = build_context(results=results, max_context_chars=max_context_chars)
    style_instruction = answer_style_instruction(answer_style)
    return f"""QUESTION:
{query}

CONTEXT:
{context}

INSTRUCTIONS:
- Trả lời trực tiếp câu hỏi bằng tiếng Việt có dấu.
- {style_instruction}
- Mỗi ý quan trọng cần có citation như [1], [2],...
- Chỉ citation các nguồn thật sự được dùng.
- Nếu các nguồn mâu thuẫn, nêu rõ sự khác biệt giữa các nguồn.
- Nếu context chỉ trả lời được một phần câu hỏi, hãy nói rõ phần nào có trong tài liệu và phần nào chưa có.
- Không kết thúc bằng một cụm từ dang dở; viết thành câu hoàn chỉnh.
- Nếu context không có thông tin phù hợp, trả lời: "Không tìm thấy thông tin phù hợp trong tài liệu đã index."
"""


def answer_style_instruction(answer_style: str) -> str:
    styles = {
        "concise": "Viết ngắn gọn trong 1-3 câu nếu context đủ rõ.",
        "balanced": "Viết vừa đủ chi tiết: dùng một đoạn tổng hợp hoặc 3-5 gạch đầu dòng khi có nhiều ý.",
        "detailed": "Viết chi tiết hơn với tổng quan ngắn, các ý chính, và kết luận ngắn; nếu context hỗ trợ, dùng 4-7 gạch đầu dòng.",
    }
    return styles.get(answer_style, styles["balanced"])


def build_context(results: Sequence[RetrievalResult], max_context_chars: int = 12_000) -> str:
    parts: list[str] = []
    used_chars = 0

    for index, result in enumerate(results, start=1):
        source_header = format_source_header(index=index, result=result)
        text = result.text.strip()
        block = f"{source_header}\n{text}"
        remaining = max_context_chars - used_chars
        if remaining <= 0:
            break
        if len(block) > remaining:
            block = block[:remaining].rstrip()
        parts.append(block)
        used_chars += len(block)

    return "\n\n".join(parts) if parts else "Không có context được truy xuất."


def format_source_header(index: int, result: RetrievalResult) -> str:
    metadata = result.metadata
    title = metadata.get("title") or metadata.get("parent_doc_name") or "Untitled"
    chunk_id = metadata.get("chunk_id") or ""
    url = metadata.get("url") or ""
    version = metadata.get("version") or ""
    date = metadata.get("date") or ""

    fields = [f"[{index}] title={title}"]
    if date:
        fields.append(f"date={date}")
    if version:
        fields.append(f"version={version}")
    if chunk_id:
        fields.append(f"chunk_id={chunk_id}")
    if url:
        fields.append(f"url={url}")
    return " | ".join(fields)


def format_citations(results: Sequence[RetrievalResult]) -> str:
    lines: list[str] = []
    for index, result in enumerate(results, start=1):
        metadata = result.metadata
        title = metadata.get("title") or metadata.get("parent_doc_name") or "Untitled"
        url = metadata.get("url") or ""
        chunk_id = metadata.get("chunk_id") or ""
        suffix = f" - {url}" if url else ""
        lines.append(f"[{index}] {title}{suffix} ({chunk_id})")
    return "\n".join(lines)
