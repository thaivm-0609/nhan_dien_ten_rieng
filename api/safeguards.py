"""Regex fallback cho các định dạng cố định mà NER hay gán nhầm thành tên riêng."""

from __future__ import annotations

import re
from typing import Dict, List, Pattern, Sequence, Tuple

PatternSpec = Tuple[str, Pattern[str]]

PATTERNS: Sequence[PatternSpec] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("URL", re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)),
    (
        "PHONE",
        re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{3,4}[\s.-]\d{3,4}(?:[\s.-]\d{3,4})?(?!\w)"),
    ),
)


def find_protected_spans(text: str) -> List[Dict[str, object]]:
    """Tìm email, URL và số điện thoại trong văn bản.

    Args:
        text: Văn bản gốc người dùng gửi lên.

    Returns:
        Danh sách span ``type``, ``text``, ``start``, ``end`` không chồng nhau.
        Nếu hai mẫu chồng nhau, mẫu xuất hiện trước trong danh sách pattern được giữ.
    """
    found: List[Dict[str, object]] = []
    occupied: List[Tuple[int, int]] = []
    for kind, pattern in PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            if any(start < right and end > left for left, right in occupied):
                continue
            occupied.append((start, end))
            found.append(
                {
                    "type": kind,
                    "text": match.group(),
                    "start": start,
                    "end": end,
                }
            )
    found.sort(key=lambda item: int(item["start"]))
    return found


def _overlaps(start: int, end: int, spans: Sequence[Dict[str, object]]) -> bool:
    return any(start < int(span["end"]) and end > int(span["start"]) for span in spans)


def apply_safeguards(
    text: str,
    entities: Sequence[Dict[str, object]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Gỡ thực thể NER chồng lên email, URL hoặc số điện thoại.

    Mô hình chuỗi đôi khi nuốt ``user@org.com`` vào nhãn PER/ORG. Những span
    này không thuộc tập CoNLL PER/ORG/LOC/MISC nên bị loại khỏi kết quả.

    Args:
        text: Văn bản gốc, dùng để quét regex.
        entities: Thực thể mô hình trả về, mỗi phần tử có ``start`` và ``end``.

    Returns:
        Cặp ``(thực thể đã lọc, cờ safeguard)``.
    """
    flags = find_protected_spans(text)
    if not flags:
        return list(entities), []
    kept = [
        entity
        for entity in entities
        if not _overlaps(int(entity["start"]), int(entity["end"]), flags)
    ]
    return kept, flags
