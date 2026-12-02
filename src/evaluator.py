"""Đánh giá Strict Span Macro-F1 bằng seqeval và so sánh ablation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seqeval.metrics import classification_report, f1_score, precision_score, recall_score  # noqa: E402

from src.data_loader import Vocabulary, make_dataloader, read_conll  # noqa: E402
from src.model import load_model_from_checkpoint  # noqa: E402
from src.utils import (  # noqa: E402
    configure_logging,
    load_config,
    move_batch,
    resolve_device,
    resolve_path,
)

LOGGER = logging.getLogger(__name__)

ABLATION_FILES = (
    {"name": "BiLSTM-CRF", "file": "bilstm_crf.pt", "use_crf": True, "use_char": True},
    {"name": "BiLSTM-Only", "file": "bilstm_only.pt", "use_crf": False, "use_char": True},
    {
        "name": "BiLSTM-CRF không Char",
        "file": "bilstm_crf_no_char.pt",
        "use_crf": True,
        "use_char": False,
    },
)


def _call_metric(function, y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]]) -> float:
    """Gọi metric seqeval, tương thích bản chưa nhận ``zero_division``."""
    try:
        value = function(y_true, y_pred, average="macro", zero_division=0)
    except TypeError:
        value = function(y_true, y_pred, average="macro")
    return float(value)


def score_sequences(
    y_true: Sequence[Sequence[str]],
    y_pred: Sequence[Sequence[str]],
) -> Dict[str, object]:
    """Tính precision, recall, macro-F1 mức span và báo cáo theo loại thực thể.

    seqeval so khớp cả biên span lẫn loại nhãn, đúng kiểu Strict Span F1 của
    CoNLL. ``average="macro"`` lấy trung bình không trọng số trên PER/ORG/LOC/MISC.

    Args:
        y_true: Nhãn vàng theo câu.
        y_pred: Nhãn dự đoán theo câu.

    Returns:
        Dict ``precision``, ``recall``, ``f1`` và ``report``.
    """
    if not y_true:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "report": "Không có câu để đánh giá."}
    try:
        report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    except TypeError:
        report = classification_report(y_true, y_pred, digits=4)
    return {
        "precision": _call_metric(precision_score, y_true, y_pred),
        "recall": _call_metric(recall_score, y_true, y_pred),
        "f1": _call_metric(f1_score, y_true, y_pred),
        "report": report,
    }


def collect_sequences(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    id2label: List[str],
    device: torch.device,
) -> tuple[List[List[str]], List[List[str]]]:
    """Suy luận trên một DataLoader và trả về nhãn BIO dạng chuỗi.

    Args:
        model: Mô hình đã nạp trọng số.
        loader: DataLoader không xáo trộn.
        id2label: Bảng nhãn lưu trong checkpoint hoặc processed.
        device: Thiết bị chạy.

    Returns:
        Cặp danh sách câu gold và pred.
    """
    model.eval()
    y_true: List[List[str]] = []
    y_pred: List[List[str]] = []
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)
            output = model(
                batch["token_ids"],
                batch["char_ids"],
                batch["lengths"],
                tags=None,
                decode=True,
            )
            predictions = output["predictions"]
            if predictions is None:
                raise RuntimeError("Mô hình không trả về chuỗi dự đoán.")
            for row, pred_ids in zip(batch["tags"].cpu(), predictions):
                gold_ids = [int(value) for value in row.tolist() if int(value) != -100]
                if len(gold_ids) != len(pred_ids):
                    raise RuntimeError(
                        f"Lệch độ dài gold/pred: {len(gold_ids)} so với {len(pred_ids)}."
                    )
                y_true.append([id2label[index] for index in gold_ids])
                y_pred.append([id2label[index] for index in pred_ids])
    return y_true, y_pred


def evaluate_split(
    config: dict,
    checkpoint_path: Path,
    split: str = "test",
) -> Dict[str, object]:
    """Đánh giá một checkpoint trên tập valid hoặc test.

    Args:
        config: Dictionary cấu hình.
        checkpoint_path: File ``.pt`` đã lưu lúc train.
        split: ``valid`` hoặc ``test``.

    Returns:
        Dict điểm số, đường dẫn checkpoint và báo cáo seqeval.

    Raises:
        FileNotFoundError: Checkpoint hoặc file CoNLL không tồn tại.
        ValueError: ``split`` không hợp lệ.
    """
    if split == "test":
        data_path = resolve_path(config["data"]["test_path"])
    elif split == "valid":
        data_path = resolve_path(config["data"]["valid_path"])
    else:
        raise ValueError("split phải là 'valid' hoặc 'test'.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Không thấy checkpoint: {checkpoint_path}")

    device = resolve_device(str(config["training"]["device"]))
    model, checkpoint = load_model_from_checkpoint(str(checkpoint_path), device)
    id2label = list(checkpoint["id2label"])
    word_vocab = Vocabulary(checkpoint["word_itos"])
    char_vocab = Vocabulary(checkpoint["char_itos"])
    label2id = {label: index for index, label in enumerate(id2label)}
    sentences = read_conll(data_path)
    loader = make_dataloader(
        sentences,
        word_vocab,
        char_vocab,
        label2id,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
    )
    y_true, y_pred = collect_sequences(model, loader, id2label, device)
    scores = score_sequences(y_true, y_pred)
    scores.update(
        {
            "split": split,
            "checkpoint": str(checkpoint_path),
            "num_sentences": len(sentences),
            "use_crf": bool(checkpoint["model_config"]["use_crf"]),
            "use_char": bool(checkpoint["model_config"]["use_char"]),
        }
    )
    return scores


def _default_checkpoint(config: dict) -> Path:
    directory = resolve_path(config["training"]["checkpoint_dir"])
    for name in ("best.pt", "bilstm_crf.pt"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return directory / "best.pt"


def _print_scores(title: str, scores: Dict[str, object]) -> None:
    print(f"\n=== {title} ===")
    print(f"Checkpoint: {scores['checkpoint']}")
    print(
        "Strict Span Macro | "
        f"P={scores['precision']:.4f} "
        f"R={scores['recall']:.4f} "
        f"F1={scores['f1']:.4f}"
    )
    print(scores["report"])


def run_ablation(config: dict, split: str) -> List[Dict[str, object]]:
    """Đánh giá ba checkpoint ablation nếu file đã được train.

    Các cấu hình:
        1. BiLSTM-CRF đầy đủ (từ + ký tự + CRF).
        2. BiLSTM-Only (softmax, không CRF).
        3. BiLSTM-CRF không Char embedding.

    Args:
        config: Dictionary cấu hình.
        split: Tập đánh giá.

    Returns:
        Danh sách kết quả của những checkpoint tìm thấy.
    """
    directory = resolve_path(config["training"]["checkpoint_dir"])
    results: List[Dict[str, object]] = []
    for spec in ABLATION_FILES:
        path = directory / str(spec["file"])
        if not path.is_file():
            LOGGER.warning("Bỏ qua %s vì chưa có %s.", spec["name"], path)
            continue
        scores = evaluate_split(config, path, split=split)
        scores["name"] = spec["name"]
        results.append(scores)
        _print_scores(str(spec["name"]), scores)
    if not results:
        raise FileNotFoundError(
            "Chưa có checkpoint ablation. Hãy train lần lượt ba cấu hình:\n"
            "  python src/trainer.py --config configs/config.yaml\n"
            "  python src/trainer.py --config configs/config.yaml --use-crf false\n"
            "  python src/trainer.py --config configs/config.yaml --use-char false"
        )
    return results


def _dump_report(config: dict, payload: object, filename: str) -> None:
    directory = resolve_path(config["training"]["checkpoint_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / filename
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    LOGGER.info("Đã ghi báo cáo %s", destination)


def main() -> None:
    """Điểm vào đánh giá một checkpoint hoặc cả ba cấu hình ablation."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Đánh giá Strict Span Macro-F1.")
    parser.add_argument("--config", default=None, help="Đường dẫn file YAML.")
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    parser.add_argument("--checkpoint", default=None, help="File .pt cần đánh giá.")
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="So sánh BiLSTM-CRF, BiLSTM-Only và BiLSTM-CRF không Char.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.ablation:
        results = run_ablation(config, args.split)
        _dump_report(config, results, "ablation_report.json")
        return
    checkpoint = Path(args.checkpoint) if args.checkpoint else _default_checkpoint(config)
    if not checkpoint.is_absolute():
        checkpoint = resolve_path(str(checkpoint))
    scores = evaluate_split(config, checkpoint, split=args.split)
    _print_scores("Evaluation", scores)
    _dump_report(config, scores, "eval_report.json")


if __name__ == "__main__":
    main()
