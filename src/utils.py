"""Tiện ích dùng chung: seed, cấu hình, đường dẫn và chuyển nhãn BIO thành span."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

LOGGER = logging.getLogger(__name__)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def project_root() -> Path:
    """Trả về thư mục gốc của dự án (cha của thư mục ``src``)."""
    return Path(__file__).resolve().parents[1]


def resolve_path(value: str, root: Optional[Path] = None) -> Path:
    """Đổi đường dẫn trong config thành đường dẫn tuyệt đối theo thư mục dự án.

    Args:
        value: Đường dẫn tương đối hoặc tuyệt đối đọc từ config.
        root: Thư mục gốc. Mặc định là thư mục dự án.

    Returns:
        Đường dẫn tuyệt đối.
    """
    path = Path(value)
    if path.is_absolute():
        return path
    base = root if root is not None else project_root()
    return (base / path).resolve()


def load_config(path: Optional[str] = None) -> dict:
    """Đọc file YAML cấu hình.

    Mọi đường dẫn dữ liệu trong dự án phải đi qua hàm này thay vì ghi cứng.

    Args:
        path: Đường dẫn tới file config. Nếu bỏ trống, dùng ``configs/config.yaml``.

    Returns:
        Dictionary cấu hình.

    Raises:
        FileNotFoundError: Không tìm thấy file config.
        ValueError: File không phải mapping YAML hợp lệ.
    """
    if path is None:
        config_path = project_root() / "configs" / "config.yaml"
    else:
        config_path = Path(path)
        if not config_path.is_absolute():
            config_path = project_root() / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"File cấu hình không hợp lệ: {config_path}")
    return config


def set_seed(seed: int = 42) -> None:
    """Cố định seed cho ``random``, NumPy và PyTorch.

    Args:
        seed: Giá trị seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(preferred: str) -> torch.device:
    """Chọn thiết bị chạy mô hình, tự fallback về CPU khi không có CUDA.

    Args:
        preferred: Giá trị ``training.device`` trong config, thường là ``cuda``.

    Returns:
        ``torch.device`` thực tế sẽ dùng.
    """
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if preferred == "cuda":
        LOGGER.warning("Không phát hiện GPU CUDA. Chuyển sang CPU.")
    return torch.device("cpu")


def parse_bool_flag(value: Optional[str], default: bool) -> bool:
    """Đọc cờ CLI dạng ``true``/``false``.

    Args:
        value: Chuỗi người dùng truyền vào, hoặc ``None`` nếu không truyền.
        default: Giá trị lấy từ config khi CLI bỏ trống.

    Returns:
        Giá trị boolean đã chuẩn hóa.
    """
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Không đọc được giá trị boolean: {value}")


def checkpoint_name(use_crf: bool, use_char: bool) -> str:
    """Tên file checkpoint tương ứng với một cấu hình ablation.

    Args:
        use_crf: Có dùng lớp CRF hay không.
        use_char: Có dùng CharLSTM embedding hay không.

    Returns:
        Tên file ``.pt`` (không gồm thư mục).
    """
    if use_crf and use_char:
        return "bilstm_crf.pt"
    if use_char and not use_crf:
        return "bilstm_only.pt"
    if use_crf and not use_char:
        return "bilstm_crf_no_char.pt"
    return "bilstm_no_char.pt"


def bio_tags_to_entities(
    text: str,
    token_spans: Sequence[Tuple[int, int]],
    tags: Sequence[str],
    confidences: Sequence[float],
) -> List[Dict[str, object]]:
    """Gom nhãn BIO cấp token thành các thực thể dạng span ký tự.

    Nhãn ``I-*`` không đi sau ``B-*`` cùng loại được sửa thành thực thể mới
    để chuỗi dự đoán lỗi vẫn cho span hợp lệ.

    Args:
        text: Văn bản gốc.
        token_spans: Cặp ``(start, end)`` của từng token trên ``text``.
        tags: Nhãn BIO tương ứng từng token.
        confidences: Độ tin cậy emission của từng token.

    Returns:
        Danh sách thực thể gồm ``text``, ``label``, ``start``, ``end``,
        ``confidence``.
    """
    if not (len(token_spans) == len(tags) == len(confidences)):
        raise ValueError("token_spans, tags và confidences phải cùng độ dài.")

    entities: List[Dict[str, object]] = []
    current: Optional[Dict[str, object]] = None

    def close_current() -> None:
        nonlocal current
        if current is None:
            return
        scores = current.pop("_scores")
        current["confidence"] = float(sum(scores) / len(scores))
        current["text"] = text[int(current["start"]) : int(current["end"])]
        entities.append(current)
        current = None

    for (start, end), tag, score in zip(token_spans, tags, confidences):
        if tag == "O" or "-" not in tag:
            close_current()
            continue
        prefix, label = tag.split("-", 1)
        continue_entity = (
            current is not None and prefix == "I" and current["label"] == label
        )
        if continue_entity:
            current["end"] = end
            current["_scores"].append(float(score))
            continue
        close_current()
        current = {
            "label": label,
            "start": start,
            "end": end,
            "_scores": [float(score)],
        }
    close_current()
    return entities


def configure_logging() -> None:
    """Bật logging mức INFO cho các script dòng lệnh."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    """Chuyển mọi tensor của một batch sang thiết bị train hoặc suy luận.

    Args:
        batch: Dict tensor trả về từ ``collate_batch``.
        device: CPU hoặc CUDA.

    Returns:
        Dict mới, không sửa batch gốc.
    """
    return {key: value.to(device) for key, value in batch.items()}
