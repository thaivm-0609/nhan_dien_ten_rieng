"""Dịch vụ FastAPI: kiểm tra sức khỏe và dự đoán NER trên tin tức."""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.safeguards import apply_safeguards  # noqa: E402
from api.schemas import (  # noqa: E402
    EntityOut,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    SafeguardFlag,
)
from src import __version__  # noqa: E402
from src.data_loader import Vocabulary, encode_chars  # noqa: E402
from src.model import BiLSTMCRF, load_model_from_checkpoint  # noqa: E402
from src.utils import (  # noqa: E402
    bio_tags_to_entities,
    load_config,
    resolve_device,
    resolve_path,
)

LOGGER = logging.getLogger(__name__)
MODEL_VERSION = __version__
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SENTENCE_PATTERN = re.compile(r".+?(?:[.!?](?=\s|$)|$)", re.DOTALL)
MAX_CHUNK_TOKENS = 128


class NERPipeline:
    """Gói mô hình, vocab và hậu xử lý cho một request văn bản.

    Args:
        model: BiLSTM-CRF đã ``eval``.
        word_vocab: Vocab từ lưu trong checkpoint.
        char_vocab: Vocab ký tự lưu trong checkpoint.
        id2label: Bảng nhãn.
        device: Thiết bị đang giữ trọng số.
        checkpoint: Đường dẫn file đã nạp, để trả về ở ``/health``.
    """

    def __init__(
        self,
        model: BiLSTMCRF,
        word_vocab: Vocabulary,
        char_vocab: Vocabulary,
        id2label: List[str],
        device: torch.device,
        checkpoint: str,
    ) -> None:
        self.model = model
        self.word_vocab = word_vocab
        self.char_vocab = char_vocab
        self.id2label = id2label
        self.device = device
        self.checkpoint = checkpoint

    def predict(self, text: str) -> Tuple[List[dict], List[dict]]:
        """Tách câu, dự đoán BIO và áp regex safeguard.

        Args:
            text: Tin tức đã được kiểm tra không rỗng.

        Returns:
            Cặp ``(entities, safeguard_flags)``.
        """
        chunks = _chunk_text(text)
        if not chunks:
            return [], apply_safeguards(text, [])[1]
        token_rows: List[List[int]] = []
        char_rows: List[List[List[int]]] = []
        for _base, tokens in chunks:
            token_rows.append([self.word_vocab.encode(token) for token, _, _ in tokens])
            char_rows.append([encode_chars(token, self.char_vocab) for token, _, _ in tokens])
        batch = _collate_inference(token_rows, char_rows, self.device)
        with torch.inference_mode():
            output = self.model(
                batch["token_ids"],
                batch["char_ids"],
                batch["lengths"],
                tags=None,
                decode=True,
            )
        emissions = output["emissions"]
        if not isinstance(emissions, torch.Tensor):
            raise RuntimeError("Emission của mô hình không phải tensor.")
        probabilities = torch.softmax(emissions, dim=-1)
        predictions = output["predictions"]
        if predictions is None:
            raise RuntimeError("Không nhận được chuỗi nhãn.")

        entities: List[dict] = []
        for row, (base, tokens) in enumerate(chunks):
            pred_ids = predictions[row]
            spans = [(base + start, base + end) for _, start, end in tokens]
            tags = [self.id2label[index] for index in pred_ids]
            confidences = [
                float(probabilities[row, step, label_id])
                for step, label_id in enumerate(pred_ids)
            ]
            entities.extend(bio_tags_to_entities(text, spans, tags, confidences))
        return apply_safeguards(text, entities)


def _chunk_text(text: str) -> List[Tuple[int, List[Tuple[str, int, int]]]]:
    """Tách văn bản thành các khúc token không dài quá ``MAX_CHUNK_TOKENS``.

    Offset token được cộng vào vị trí của câu trong văn bản gốc để span trả về
    khớp chuỗi người dùng gửi lên.

    Args:
        text: Văn bản gốc.

    Returns:
        Danh sách ``(offset_câu, [(token, start, end)])`` với start/end cục bộ trong câu.
    """
    chunks: List[Tuple[int, List[Tuple[str, int, int]]]] = []
    for sentence_start, sentence in _split_sentences(text):
        tokens = [
            (match.group(), match.start(), match.end())
            for match in TOKEN_PATTERN.finditer(sentence)
        ]
        for offset in range(0, len(tokens), MAX_CHUNK_TOKENS):
            piece = tokens[offset : offset + MAX_CHUNK_TOKENS]
            if piece:
                chunks.append((sentence_start, piece))
    return chunks


def _split_sentences(text: str) -> List[Tuple[int, str]]:
    """Tách câu theo dấu kết thúc hoặc cuối chuỗi, giữ offset gốc."""
    spans: List[Tuple[int, str]] = []
    for match in SENTENCE_PATTERN.finditer(text):
        raw = match.group()
        stripped = raw.strip()
        if not stripped:
            continue
        leading = len(raw) - len(raw.lstrip())
        spans.append((match.start() + leading, stripped))
    return spans


def _collate_inference(
    token_rows: List[List[int]],
    char_rows: List[List[List[int]]],
    device: torch.device,
) -> dict:
    """Pad batch suy luận. Không tạo nhãn vàng."""
    lengths = [len(row) for row in token_rows]
    max_len = max(lengths)
    max_chars = max(len(chars) for row in char_rows for chars in row)
    token_ids = torch.zeros(len(token_rows), max_len, dtype=torch.long)
    char_ids = torch.zeros(len(token_rows), max_len, max_chars, dtype=torch.long)
    for row_index, tokens in enumerate(token_rows):
        token_ids[row_index, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        for col_index, chars in enumerate(char_rows[row_index]):
            char_ids[row_index, col_index, : len(chars)] = torch.tensor(chars, dtype=torch.long)
    return {
        "token_ids": token_ids.to(device),
        "char_ids": char_ids.to(device),
        "lengths": torch.tensor(lengths, dtype=torch.long, device=device),
    }


def resolve_checkpoint(config: dict) -> Optional[Path]:
    """Ưu tiên biến môi trường ``NER_CHECKPOINT``, sau đó ``best.pt``.

    Args:
        config: Dictionary cấu hình.

    Returns:
        Đường dẫn checkpoint nếu file tồn tại, ngược lại ``None``.
    """
    override = os.environ.get("NER_CHECKPOINT")
    if override:
        path = Path(override)
        if not path.is_absolute():
            path = resolve_path(override)
        return path if path.is_file() else None
    directory = resolve_path(config["training"]["checkpoint_dir"])
    for name in ("best.pt", "bilstm_crf.pt"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def load_pipeline() -> Optional[NERPipeline]:
    """Nạp checkpoint phục vụ API. Trả ``None`` nếu chưa train."""
    config = load_config()
    device = resolve_device(str(config["training"]["device"]))
    checkpoint_path = resolve_checkpoint(config)
    if checkpoint_path is None:
        LOGGER.warning("Chưa có checkpoint. Endpoint /predict sẽ trả HTTP 503.")
        return None
    model, checkpoint = load_model_from_checkpoint(str(checkpoint_path), device)
    pipeline = NERPipeline(
        model=model,
        word_vocab=Vocabulary(checkpoint["word_itos"]),
        char_vocab=Vocabulary(checkpoint["char_itos"]),
        id2label=list(checkpoint["id2label"]),
        device=device,
        checkpoint=str(checkpoint_path),
    )
    LOGGER.info("Đã nạp %s trên %s.", checkpoint_path, device)
    return pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Nạp mô hình một lần khi process khởi động."""
    app.state.pipeline = load_pipeline()
    yield


app = FastAPI(
    title="Giám sát tin tức - Nhận dạng tên riêng",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    """Đổi lỗi không lường trước thành HTTP 500, giữ nguyên mã của ``HTTPException``."""
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    LOGGER.exception("Lỗi khi xử lý %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Lỗi nội bộ khi xử lý yêu cầu."})


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Báo trạng thái service và biến thể mô hình đang nạp."""
    pipeline: Optional[NERPipeline] = getattr(app.state, "pipeline", None)
    if pipeline is None:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            model_version=MODEL_VERSION,
            device="cpu",
            checkpoint="",
            use_crf=False,
            use_char=False,
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=MODEL_VERSION,
        device=str(pipeline.device),
        checkpoint=pipeline.checkpoint,
        use_crf=pipeline.model.use_crf,
        use_char=pipeline.model.use_char,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Nhận một đoạn tin và trả về các thực thể PER, ORG, LOC, MISC.

    Raises:
        HTTPException: 400 nếu văn bản rỗng, 503 nếu chưa có checkpoint.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Văn bản đầu vào không được để trống.")
    pipeline: Optional[NERPipeline] = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Mô hình chưa sẵn sàng. Hãy huấn luyện và đặt checkpoint best.pt.",
        )
    started = time.perf_counter()
    try:
        entities, flags = pipeline.predict(text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - started) * 1000
    return PredictResponse(
        text=text,
        entities=[EntityOut(**entity) for entity in entities],
        safeguards=[SafeguardFlag(**flag) for flag in flags],
        elapsed_ms=elapsed_ms,
    )
