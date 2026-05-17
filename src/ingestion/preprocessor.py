from __future__ import annotations

import re
import unicodedata


class TextPreprocessor:
    def clean(self, text: str) -> str:
        # Chuẩn hóa text trước khi hash/chunk để cùng một nội dung không sinh version giả do khác xuống dòng/khoảng trắng.
        normalized = self.normalize_unicode(text)
        normalized = self.normalize_line_breaks(normalized)
        normalized = self.remove_control_characters(normalized)
        normalized = self.normalize_spaces(normalized)
        return normalized.strip()

    def normalize_unicode(self, text: str) -> str:
        # NFC giữ tiếng Việt có dấu ổn định hơn giữa các nguồn PDF/DOCX/TXT khác nhau.
        return unicodedata.normalize("NFC", text)

    def normalize_line_breaks(self, text: str) -> str:
        # Gom các kiểu newline về một chuẩn để chunking và content_hash nhất quán.
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        return "\n".join(line.strip() for line in text.split("\n"))

    def remove_control_characters(self, text: str) -> str:
        # Loại ký tự điều khiển dễ xuất hiện khi extract PDF/OCR, nhưng giữ tab/newline hữu ích cho bảng/text.
        return "".join(
            char
            for char in text
            if char == "\n" or char == "\t" or not unicodedata.category(char).startswith("C")
        )

    def normalize_spaces(self, text: str) -> str:
        # Giảm nhiễu khoảng trắng mà vẫn giữ ranh giới dòng/đoạn cho semantic chunking.
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        return text
