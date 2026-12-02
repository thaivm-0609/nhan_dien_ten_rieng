"""Vòng lặp huấn luyện, kiểm định và lưu checkpoint BiLSTM-CRF."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import LABEL2ID, load_resources, make_dataloader, read_conll  # noqa: E402
from src.evaluator import score_sequences  # noqa: E402
from src.model import build_model, model_hyperparameters  # noqa: E402
from src.utils import (  # noqa: E402
    checkpoint_name,
    configure_logging,
    load_config,
    move_batch,
    parse_bool_flag,
    resolve_device,
    resolve_path,
    set_seed,
)

LOGGER = logging.getLogger(__name__)


def _align_tags(
    tag_rows: torch.Tensor,
    predictions: List[List[int]],
    id2label: List[str],
) -> Tuple[List[List[str]], List[List[str]]]:
    """Cắt nhãn pad và đổi chỉ số thành chuỗi BIO để tính span F1.

    Args:
        tag_rows: Nhãn vàng ``(batch, seq_len)``, pad bằng ``-100``.
        predictions: Nhãn dự đoán đã cắt theo độ dài thật.
        id2label: Bảng chỉ số sang tên nhãn.

    Returns:
        Cặp ``(gold, pred)`` dạng list câu, mỗi câu là list chuỗi nhãn.
    """
    gold: List[List[str]] = []
    pred: List[List[str]] = []
    for row, pred_ids in zip(tag_rows, predictions):
        gold_ids = [int(value) for value in row.tolist() if int(value) != -100]
        if len(gold_ids) != len(pred_ids):
            raise RuntimeError(
                f"Lệch độ dài gold/pred: {len(gold_ids)} so với {len(pred_ids)}."
            )
        gold.append([id2label[index] for index in gold_ids])
        pred.append([id2label[index] for index in pred_ids])
    return gold, pred


def run_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    id2label: List[str],
    optimizer: torch.optim.Optimizer | None = None,
) -> Dict[str, float]:
    """Chạy một epoch train hoặc validate.

    Args:
        model: Mô hình BiLSTM-CRF.
        loader: DataLoader tương ứng.
        device: CPU hoặc CUDA.
        id2label: Bảng nhãn để tính F1 khi validate.
        optimizer: Có optimizer thì train; ``None`` thì đánh giá, không cập nhật.

    Returns:
        ``loss`` trung bình và, ở chế độ đánh giá, thêm precision/recall/f1.
    """
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    steps = 0
    gold: List[List[str]] = []
    pred: List[List[str]] = []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch in loader:
            batch = move_batch(batch, device)
            output = model(
                batch["token_ids"],
                batch["char_ids"],
                batch["lengths"],
                tags=batch["tags"],
                decode=not training,
            )
            loss = output["loss"]
            if loss is None:
                raise RuntimeError("Loss không được tính khi đã truyền nhãn vàng.")
            if training and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            else:
                gold_batch, pred_batch = _align_tags(
                    batch["tags"], output["predictions"], id2label
                )
                gold.extend(gold_batch)
                pred.extend(pred_batch)
            total_loss += float(loss.item())
            steps += 1
    metrics: Dict[str, float] = {"loss": total_loss / max(steps, 1)}
    if not training:
        scores = score_sequences(gold, pred)
        metrics.update(
            {
                "precision": scores["precision"],
                "recall": scores["recall"],
                "f1": scores["f1"],
            }
        )
    return metrics


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    word_itos: List[str],
    char_itos: List[str],
    id2label: List[str],
    epoch: int,
    val_metrics: Dict[str, float],
) -> None:
    """Ghi state dict, vocab và siêu tham số để API nạp lại không cần GloVe.

    Args:
        path: File đích ``.pt``.
        model: Mô hình đang train.
        word_itos: Vocab từ theo chỉ số.
        char_itos: Vocab ký tự theo chỉ số.
        id2label: Bảng nhãn.
        epoch: Epoch vừa hoàn thành, bắt đầu từ 1.
        val_metrics: Chỉ số validation của epoch này.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model_hyperparameters(model),
            "word_itos": word_itos,
            "char_itos": char_itos,
            "id2label": id2label,
            "epoch": epoch,
            "val_f1": val_metrics.get("f1"),
            "val_loss": val_metrics.get("loss"),
        },
        path,
    )


def train(config: dict, use_crf: bool, use_char: bool, epochs: int | None = None) -> Path:
    """Huấn luyện một cấu hình và giữ checkpoint có macro-F1 validation cao nhất.

    Args:
        config: Dictionary đọc từ YAML.
        use_crf: Bật hoặc tắt CRF cho lần chạy này.
        use_char: Bật hoặc tắt CharLSTM cho lần chạy này.
        epochs: Ghi đè ``training.epochs`` nếu khác ``None``.

    Returns:
        Đường dẫn checkpoint tốt nhất của cấu hình.
    """
    set_seed(42)
    device = resolve_device(str(config["training"]["device"]))
    resources = load_resources(config)
    label2id = {label: index for index, label in enumerate(resources.id2label)}
    if label2id != LABEL2ID:
        LOGGER.warning("label_map khác tập nhãn mặc định. Dùng bản đã lưu trong processed.")

    train_sentences = read_conll(resolve_path(config["data"]["train_path"]))
    valid_sentences = read_conll(resolve_path(config["data"]["valid_path"]))
    batch_size = int(config["training"]["batch_size"])
    train_loader = make_dataloader(
        train_sentences,
        resources.word_vocab,
        resources.char_vocab,
        label2id,
        batch_size=batch_size,
        shuffle=True,
    )
    valid_loader = make_dataloader(
        valid_sentences,
        resources.word_vocab,
        resources.char_vocab,
        label2id,
        batch_size=batch_size,
        shuffle=False,
    )
    model = build_model(
        config,
        vocab_size=len(resources.word_vocab),
        char_vocab_size=len(resources.char_vocab),
        num_labels=len(resources.id2label),
        pretrained_embeddings=resources.embeddings,
        use_crf=use_crf,
        use_char=use_char,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    total_epochs = int(config["training"]["epochs"] if epochs is None else epochs)
    checkpoint_dir = resolve_path(config["training"]["checkpoint_dir"])
    named_path = checkpoint_dir / checkpoint_name(use_crf, use_char)
    best_f1 = -1.0
    parameter_count = sum(param.numel() for param in model.parameters())
    LOGGER.info(
        "Train trên %s | use_crf=%s | use_char=%s | tham số=%s",
        device,
        use_crf,
        use_char,
        parameter_count,
    )
    if resources.embeddings is None:
        LOGGER.warning("Không nạp được GloVe. Word embedding khởi tạo ngẫu nhiên.")

    for epoch in range(1, total_epochs + 1):
        started = time.perf_counter()
        train_metrics = run_epoch(model, train_loader, device, resources.id2label, optimizer)
        valid_metrics = run_epoch(model, valid_loader, device, resources.id2label, optimizer=None)
        elapsed = time.perf_counter() - started
        LOGGER.info(
            "Epoch %s/%s | train_loss=%.4f | val_loss=%.4f | val_f1=%.4f | %.1fs",
            epoch,
            total_epochs,
            train_metrics["loss"],
            valid_metrics["loss"],
            valid_metrics["f1"],
            elapsed,
        )
        if valid_metrics["f1"] > best_f1:
            best_f1 = valid_metrics["f1"]
            save_checkpoint(
                named_path,
                model,
                resources.word_vocab.itos,
                resources.char_vocab.itos,
                resources.id2label,
                epoch,
                valid_metrics,
            )
            if use_crf and use_char:
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    model,
                    resources.word_vocab.itos,
                    resources.char_vocab.itos,
                    resources.id2label,
                    epoch,
                    valid_metrics,
                )
            LOGGER.info("Lưu checkpoint mới tại %s (val_f1=%.4f).", named_path, best_f1)
    return named_path


def main() -> None:
    """Điểm vào ``python src/trainer.py --config configs/config.yaml``."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Huấn luyện BiLSTM-CRF trên CoNLL-2003.")
    parser.add_argument("--config", default=None, help="Đường dẫn file YAML.")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch.")
    parser.add_argument("--use-crf", default=None, help="true hoặc false, ghi đè config.")
    parser.add_argument("--use-char", default=None, help="true hoặc false. Mặc định true.")
    args = parser.parse_args()
    config = load_config(args.config)
    use_crf = parse_bool_flag(args.use_crf, bool(config["model"]["use_crf"]))
    use_char = parse_bool_flag(args.use_char, True)
    train(config, use_crf=use_crf, use_char=use_char, epochs=args.epochs)


if __name__ == "__main__":
    main()
