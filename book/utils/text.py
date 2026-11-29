"""Hàm xử lý văn bản dùng chung cho các chương phần (b)."""

import html
import re

HTML_TAG = re.compile(r"<[^>]+>")
WHITESPACE = re.compile(r"\s+")
# Một "từ" là chuỗi chữ cái, cho phép một dấu nháy bên trong (don't, it's)
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def light_clean(text: str) -> str:
    """Làm sạch tối thiểu: giải mã thực thể HTML, bỏ thẻ HTML, chữ thường, gộp khoảng trắng."""
    text = HTML_TAG.sub(" ", html.unescape(text))
    return WHITESPACE.sub(" ", text.lower()).strip()


def simple_tokens(text: str) -> list[str]:
    """Tách từ bằng biểu thức chính quy sau khi làm sạch tối thiểu."""
    return WORD.findall(light_clean(text))
