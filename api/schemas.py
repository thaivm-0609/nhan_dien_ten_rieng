"""Schema request/response cho API nhận dạng thực thể."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Văn bản tin tức cần bóc thực thể."""

    text: str = Field(..., description="Chuỗi tin tức tiếng Anh.")


class EntityOut(BaseModel):
    """Một thực thể đã chuẩn hóa về span ký tự trên văn bản gốc."""

    text: str
    label: str
    start: int
    end: int
    confidence: float


class SafeguardFlag(BaseModel):
    """Đoạn email, URL hoặc số điện thoại được lớp regex phát hiện."""

    type: str
    text: str
    start: int
    end: int


class PredictResponse(BaseModel):
    """Kết quả dự đoán kèm thời gian xử lý của một request."""

    text: str
    entities: List[EntityOut]
    safeguards: List[SafeguardFlag]
    elapsed_ms: float


class HealthResponse(BaseModel):
    """Trạng thái tiến trình và checkpoint đang nạp."""

    status: str
    model_loaded: bool
    model_version: str
    device: str
    checkpoint: str
    use_crf: bool
    use_char: bool
