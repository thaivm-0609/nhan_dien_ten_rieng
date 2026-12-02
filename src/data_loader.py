"""Đọc CoNLL-2003 IOB2, dựng vocab từ/ký tự và DataLoader PyTorch."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import (  # noqa: E402
    PAD_TOKEN,
    UNK_TOKEN,
    configure_logging,
    load_config,
    resolve_path,
)

LOGGER = logging.getLogger(__name__)

LABELS: List[str] = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-MISC",
    "I-MISC",
]
LABEL2ID: Dict[str, int] = {label: index for index, label in enumerate(LABELS)}
MAX_WORD_LEN = 40
Sentence = List[Tuple[str, str]]


class Vocabulary:
    """Từ điển hai chiều giữa chuỗi và chỉ số.

    Chỉ số ``0`` luôn là ``<PAD>``, chỉ số ``1`` luôn là ``<UNK>``.

    Args:
        itos: Danh sách token theo thứ tự chỉ số.
    """

    def __init__(self, itos: Sequence[str]) -> None:
        if len(itos) < 2 or itos[0] != PAD_TOKEN or itos[1] != UNK_TOKEN:
            raise ValueError("Vocabulary phải bắt đầu bằng <PAD> và <UNK>.")
        self.itos: List[str] = list(itos)
        self.stoi: Dict[str, int] = {token: index for index, token in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    def encode(self, token: str) -> int:
        """Đổi token thành chỉ số, dùng ``<UNK>`` nếu chưa thấy."""
        return self.stoi.get(token, self.unk_id)

    def save(self, path: Path) -> None:
        """Ghi vocab ra JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump({"itos": self.itos}, handle, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        """Đọc vocab từ JSON."""
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(payload["itos"])


@dataclass
class ProcessedResources:
    """Vocab và embedding đã chuẩn bị cho train/eval/inference."""

    word_vocab: Vocabulary
    char_vocab: Vocabulary
    id2label: List[str]
    embeddings: Optional[torch.Tensor]


def read_conll(path: Path) -> List[Sentence]:
    """Đọc một file CoNLL-2003.

    Mỗi dòng dữ liệu có các cột ``Token POS Chunk NER``. Dòng trống ngăn câu.
    Dòng ``-DOCSTART-`` bị bỏ qua. Nhãn lấy ở cột cuối để chịu được biến thể
    ít cột hơn, miễn là còn token và nhãn.

    Args:
        path: Đường dẫn file ``eng.train``, ``eng.testa`` hoặc ``eng.testb``.

    Returns:
        Danh sách câu. Mỗi câu là list cặp ``(token, ner_tag)``.

    Raises:
        FileNotFoundError: File không tồn tại.
        ValueError: Dòng sai định dạng hoặc nhãn không thuộc tập CoNLL-2003.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Không thấy dữ liệu CoNLL tại {path}. "
            "Hãy đặt eng.train / eng.testa / eng.testb vào data/raw/."
        )
    sentences: List[Sentence] = []
    current: Sentence = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                if current:
                    sentences.append(current)
                    current = []
                continue
            parts = line.split()
            if parts[0] == "-DOCSTART-":
                if current:
                    sentences.append(current)
                    current = []
                continue
            if len(parts) < 2:
                raise ValueError(f"{path}:{line_no}: dòng không đủ cột: {line}")
            token, tag = parts[0], parts[-1]
            if tag not in LABEL2ID:
                raise ValueError(f"{path}:{line_no}: nhãn không hỗ trợ: {tag}")
            current.append((token, tag))
    if current:
        sentences.append(current)
    return [sentence for sentence in sentences if sentence]


def build_word_vocab(sentences: Iterable[Sentence]) -> Vocabulary:
    """Dựng vocab từ trên tập train, giữ nguyên hoa thường.

    Args:
        sentences: Các câu ``(token, tag)``.

    Returns:
        Vocabulary từ.
    """
    itos = [PAD_TOKEN, UNK_TOKEN]
    seen = set(itos)
    for sentence in sentences:
        for token, _ in sentence:
            if token not in seen:
                seen.add(token)
                itos.append(token)
    return Vocabulary(itos)


def build_char_vocab(sentences: Iterable[Sentence]) -> Vocabulary:
    """Dựng vocab ký tự từ dữ liệu train và bảng ASCII in được.

    ASCII được thêm sẵn để câu suy luận có ký tự lạ vẫn tách được phần lớn
    dạng từ, thay vì dồn mọi ký tự mới vào ``<UNK>``.

    Args:
        sentences: Các câu train.

    Returns:
        Vocabulary ký tự.
    """
    itos = [PAD_TOKEN, UNK_TOKEN]
    seen = set(itos)
    for code in range(32, 127):
        char = chr(code)
        if char not in seen:
            seen.add(char)
            itos.append(char)
    for sentence in sentences:
        for token, _ in sentence:
            for char in token:
                if char not in seen:
                    seen.add(char)
                    itos.append(char)
    return Vocabulary(itos)


def encode_chars(token: str, char_vocab: Vocabulary, max_word_len: int = MAX_WORD_LEN) -> List[int]:
    """Đổi một token thành dãy chỉ số ký tự, cắt ở ``max_word_len``.

    Args:
        token: Token gốc.
        char_vocab: Vocab ký tự.
        max_word_len: Số ký tự tối đa giữ lại.

    Returns:
        Danh sách chỉ số ký tự, luôn có ít nhất một phần tử.
    """
    chars = list(token[:max_word_len])
    if not chars:
        return [char_vocab.unk_id]
    return [char_vocab.encode(char) for char in chars]


def load_glove_matrix(
    glove_path: Path,
    word_vocab: Vocabulary,
    embed_dim: int,
) -> torch.Tensor:
    """Căn hàng GloVe theo vocab từ.

    Khóa tra cứu thử đúng nguyên bản rồi tới dạng chữ thường vì ``glove.6B``
    không phân biệt hoa thường. Hàng ``<PAD>`` bằng 0. Từ không có trong GloVe
    giữ vector khởi tạo ngẫu nhiên nhỏ.

    Args:
        glove_path: File ``glove.6B.100d.txt``.
        word_vocab: Vocab từ đã dựng.
        embed_dim: Chiều embedding khai báo trong config.

    Returns:
        Tensor float ``(vocab_size, embed_dim)``.

    Raises:
        FileNotFoundError: Chưa tải GloVe.
    """
    if not glove_path.is_file():
        raise FileNotFoundError(
            f"Không thấy GloVe tại {glove_path}. "
            "Tải glove.6B.zip và giải nén glove.6B.100d.txt vào data/embeddings/."
        )
    table: Dict[str, np.ndarray] = {}
    with glove_path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip().split(" ")
            if len(parts) != embed_dim + 1:
                continue
            table[parts[0]] = np.asarray(parts[1:], dtype=np.float32)

    matrix = np.random.uniform(-0.05, 0.05, size=(len(word_vocab), embed_dim)).astype(np.float32)
    matrix[0] = 0.0
    hits = 0
    for index, token in enumerate(word_vocab.itos):
        if index == 0:
            continue
        vector = table.get(token)
        if vector is None:
            vector = table.get(token.lower())
        if vector is not None:
            matrix[index] = vector
            hits += 1
    coverage = hits / max(len(word_vocab) - 1, 1)
    LOGGER.info(
        "GloVe phủ %s/%s từ (%.1f%%).",
        hits,
        len(word_vocab) - 1,
        coverage * 100,
    )
    return torch.from_numpy(matrix)


def _processed_paths(processed_dir: Path) -> Dict[str, Path]:
    return {
        "word": processed_dir / "word_vocab.json",
        "char": processed_dir / "char_vocab.json",
        "label": processed_dir / "label_map.json",
        "embedding": processed_dir / "word_embeddings.pt",
        "stats": processed_dir / "stats.json",
    }


def prepare_resources(config: dict) -> ProcessedResources:
    """Đọc tập train, ghi vocab/nhãn/embedding vào ``data.processed_dir``.

    Vocab chỉ học từ tập train. Embedding được ghi nếu file GloVe tồn tại;
    nếu chưa có, pipeline vẫn lưu vocab và để trainer tự khởi tạo ngẫu nhiên.

    Args:
        config: Dictionary cấu hình đã nạp.

    Returns:
        Tài nguyên vừa dựng.
    """
    train_path = resolve_path(config["data"]["train_path"])
    processed_dir = resolve_path(config["data"]["processed_dir"])
    glove_path = resolve_path(config["data"]["glove_path"])
    embed_dim = int(config["model"]["word_embed_dim"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    sentences = read_conll(train_path)
    word_vocab = build_word_vocab(sentences)
    char_vocab = build_char_vocab(sentences)
    paths = _processed_paths(processed_dir)
    word_vocab.save(paths["word"])
    char_vocab.save(paths["char"])
    with paths["label"].open("w", encoding="utf-8") as handle:
        json.dump({"id2label": LABELS}, handle, ensure_ascii=False, indent=2)

    embeddings: Optional[torch.Tensor] = None
    if glove_path.is_file():
        embeddings = load_glove_matrix(glove_path, word_vocab, embed_dim)
        torch.save(embeddings, paths["embedding"])
    elif paths["embedding"].exists():
        paths["embedding"].unlink()

    label_counts: Dict[str, int] = {label: 0 for label in LABELS}
    token_count = 0
    for sentence in sentences:
        for _, tag in sentence:
            label_counts[tag] += 1
            token_count += 1
    stats = {
        "num_sentences": len(sentences),
        "num_tokens": token_count,
        "word_vocab_size": len(word_vocab),
        "char_vocab_size": len(char_vocab),
        "label_counts": label_counts,
        "glove_loaded": embeddings is not None,
    }
    with paths["stats"].open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    LOGGER.info(
        "Đã xử lý %s câu / %s token. Word vocab=%s, char vocab=%s.",
        len(sentences),
        token_count,
        len(word_vocab),
        len(char_vocab),
    )
    return ProcessedResources(word_vocab, char_vocab, list(LABELS), embeddings)


def _load_embedding_matrix(path: Path) -> torch.Tensor:
    """Đọc ma trận embedding đã lưu, tương thích cả PyTorch chưa có ``weights_only``."""
    try:
        matrix = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        matrix = torch.load(path, map_location="cpu")
    if not isinstance(matrix, torch.Tensor):
        raise ValueError(f"File embedding không phải tensor: {path}")
    return matrix


def load_resources(config: dict) -> ProcessedResources:
    """Nạp vocab đã xử lý. Tự dựng lại nếu chưa chạy bước data.

    Args:
        config: Dictionary cấu hình.

    Returns:
        Vocab, bảng nhãn và embedding nếu file embedding còn khớp kích thước.
    """
    processed_dir = resolve_path(config["data"]["processed_dir"])
    paths = _processed_paths(processed_dir)
    required = [paths["word"], paths["char"], paths["label"]]
    if not all(path.is_file() for path in required):
        LOGGER.info("Chưa có dữ liệu processed. Tiến hành dựng vocab từ tập train.")
        return prepare_resources(config)

    word_vocab = Vocabulary.load(paths["word"])
    char_vocab = Vocabulary.load(paths["char"])
    with paths["label"].open(encoding="utf-8") as handle:
        id2label = list(json.load(handle)["id2label"])
    embeddings: Optional[torch.Tensor] = None
    embed_dim = int(config["model"]["word_embed_dim"])
    if paths["embedding"].is_file():
        embeddings = _load_embedding_matrix(paths["embedding"])
        if tuple(embeddings.shape) != (len(word_vocab), embed_dim):
            LOGGER.warning("Bỏ embedding đã lưu vì không khớp vocab hoặc số chiều.")
            embeddings = None
    return ProcessedResources(word_vocab, char_vocab, id2label, embeddings)


class NERDataset(Dataset):
    """Tập câu đã chuyển token, ký tự và nhãn sang chỉ số.

    Args:
        sentences: Câu nguồn dạng ``(token, tag)``.
        word_vocab: Vocab từ.
        char_vocab: Vocab ký tự.
        label2id: Ánh xạ nhãn BIO sang chỉ số.
    """

    def __init__(
        self,
        sentences: Sequence[Sentence],
        word_vocab: Vocabulary,
        char_vocab: Vocabulary,
        label2id: Dict[str, int],
    ) -> None:
        self.examples: List[Dict[str, List]] = []
        for sentence in sentences:
            token_ids = [word_vocab.encode(token) for token, _ in sentence]
            char_ids = [encode_chars(token, char_vocab) for token, _ in sentence]
            tags = [label2id[tag] for _, tag in sentence]
            self.examples.append(
                {"token_ids": token_ids, "char_ids": char_ids, "tags": tags}
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, List]:
        return self.examples[index]


def collate_batch(batch: Sequence[Dict[str, List]]) -> Dict[str, torch.Tensor]:
    """Pad một batch câu về cùng độ dài từ và độ dài ký tự.

    Nhãn pad là ``-100`` để cross-entropy bỏ qua. CRF dùng mask độ dài,
    không học trên các vị trí này.

    Args:
        batch: Danh sách mẫu từ ``NERDataset``.

    Returns:
        Dict tensor ``token_ids``, ``char_ids``, ``tags``, ``lengths``.
    """
    lengths = [len(item["token_ids"]) for item in batch]
    max_len = max(lengths)
    max_chars = max(len(chars) for item in batch for chars in item["char_ids"])
    batch_size = len(batch)

    token_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    char_ids = torch.zeros(batch_size, max_len, max_chars, dtype=torch.long)
    tags = torch.full((batch_size, max_len), -100, dtype=torch.long)
    for row, item in enumerate(batch):
        size = lengths[row]
        token_ids[row, :size] = torch.tensor(item["token_ids"], dtype=torch.long)
        tags[row, :size] = torch.tensor(item["tags"], dtype=torch.long)
        for col, chars in enumerate(item["char_ids"]):
            char_ids[row, col, : len(chars)] = torch.tensor(chars, dtype=torch.long)
    return {
        "token_ids": token_ids,
        "char_ids": char_ids,
        "tags": tags,
        "lengths": torch.tensor(lengths, dtype=torch.long),
    }


def make_dataloader(
    sentences: Sequence[Sentence],
    word_vocab: Vocabulary,
    char_vocab: Vocabulary,
    label2id: Dict[str, int],
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
) -> DataLoader:
    """Tạo DataLoader an toàn trên Windows (``num_workers=0``).

    Args:
        sentences: Câu đã đọc từ CoNLL.
        word_vocab: Vocab từ.
        char_vocab: Vocab ký tự.
        label2id: Bảng nhãn.
        batch_size: Cỡ batch lấy từ config.
        shuffle: Bật khi train.
        seed: Seed của generator xáo trộn.

    Returns:
        ``DataLoader`` trả về dict tensor.
    """
    dataset = NERDataset(sentences, word_vocab, char_vocab, label2id)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_batch,
        generator=generator if shuffle else None,
    )


def main() -> None:
    """Điểm vào ``python src/data_loader.py``: dựng và lưu tài nguyên processed."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Tiền xử lý CoNLL-2003 và GloVe.")
    parser.add_argument("--config", default=None, help="Đường dẫn configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    prepare_resources(config)


if __name__ == "__main__":
    main()
