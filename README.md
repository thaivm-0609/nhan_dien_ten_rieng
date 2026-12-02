# Nhận dạng tên riêng trên tin tức (BiLSTM-CRF)

Hệ thống giám sát và phân tích tin tức tiếng Anh. Mô hình nhận dạng thực thể tên riêng (NER) theo chuẩn CoNLL-2003, kiến trúc **Char-BiLSTM + GloVe + BiLSTM + CRF**.

Nhãn trong code: `O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `B-MISC`, `I-MISC`. File CoNLL gốc dùng lược đồ IOB: `B-` chủ yếu xuất hiện khi hai thực thể cùng loại đứng liền nhau, còn lại thực thể bắt đầu bằng `I-`.

Mục tiêu vận hành:

- Strict Span Macro-F1 trên tập test ≥ 0.88, tính bằng `seqeval` (`average="macro"`).
- Latency dự đoán API dưới 150 ms mỗi câu trên CPU.

Mọi đường dẫn dữ liệu, siêu tham số và cổng API đọc từ `configs/config.yaml`. Đổi máy thì sửa file này, không sửa đường dẫn trong code.

## Cấu trúc

```text
.
├── api/                 # FastAPI: /health, /predict, regex safeguard
├── configs/config.yaml  # đường dẫn, siêu tham số, cổng API
├── data/
│   ├── raw/             # eng.train, eng.testa, eng.testb (không commit)
│   ├── embeddings/      # glove.6B.100d.txt (không commit)
│   └── processed/       # vocab, nhãn, ma trận GloVe đã căn (không commit)
├── src/                 # data_loader, model, trainer, evaluator
├── tests/
├── ui/app.py            # dashboard Streamlit
├── checkpoints/         # best.pt và báo cáo eval (không commit file .pt/.json)
├── Makefile
└── requirements.txt
```

`.gitignore` bỏ qua dữ liệu thô, GloVe, thư mục processed và checkpoint. Mỗi máy tự tải dữ liệu rồi train.

## Cài đặt

Python 3.10 trở lên. Đã chạy với Python 3.13 trên Windows. Mọi lệnh chạy tại thư mục gốc repo, sau khi bật virtual environment. PowerShell không có `make`.

Chọn **một** hướng dẫn, đúng với máy đang cài:

- Máy không có GPU NVIDIA, hoặc không muốn dùng GPU: làm mục **Máy không có GPU**.
- Máy có GPU NVIDIA và driver CUDA: làm mục **Máy có GPU**.

Không trộn hai cách. `pip install -r requirements.txt` một mình luôn lấy `torch` bản `+cpu` từ PyPI, kể cả khi máy có card đồ họa.

`configs/config.yaml` để `training.device: cuda`. Máy không có CUDA vẫn chạy được: `resolve_device` tự chuyển sang CPU và ghi cảnh báo. Không cần sửa config khi đổi máy.

### Máy không có GPU

Cài bản PyTorch CPU, nhẹ hơn và không cần driver NVIDIA.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Dòng kiểm tra phải có hậu tố `+cpu` và in `False`. Train, đánh giá và API chạy trên CPU. Log train sẽ ghi `Train trên cpu`.

`make setup` tương đương `pip install -r requirements.txt` sau khi đã có virtual environment. Trên máy không có GPU, cài torch từ chỉ mục CPU trước, rồi mới `make setup`, để pip không kéo một bản torch khác.

### Máy có GPU

Cài wheel CUDA **trước** `requirements.txt`. Nếu cài `requirements.txt` trước, pip giữ bản `+cpu` (hiện mới hơn wheel CUDA) và báo `Requirement already satisfied`, GPU sẽ không được dùng.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Dòng kiểm tra phải in `2.14.1+cu126`, `True` và tên GPU. Wheel này có kernel từ compute capability 5.0, gồm GTX 1660 Super (7.5) và các GPU Turing trở lên. Log train sẽ ghi `Train trên cuda`.

Virtual environment đã lỡ cài bản `+cpu` thì gỡ rồi cài lại đúng wheel:

```powershell
pip uninstall -y torch
pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
```

`make setup` không cài wheel CUDA. Trên máy có GPU, chạy lệnh `pip install torch==2.14.1+cu126` ở trên trước, rồi mới `make setup`.

## Dữ liệu

CoNLL-2003 và GloVe không nằm trong repo.

Đặt ba file vào `data/raw/`, giữ nguyên tên:

- `eng.train`
- `eng.testa` (validation)
- `eng.testb` (test)

Mỗi dòng có bốn cột `Token POS Chunk NER`. Câu cách nhau bởi dòng trống. Dòng `-DOCSTART-` bị bỏ qua. Nhãn lấy ở cột cuối.

Link tải dataset. Ba file đúng tên có tại mirror `synalp/NER`:

- [eng.train](https://github.com/synalp/NER/blob/master/corpus/CoNLL-2003/eng.train)
- [eng.testa](https://github.com/synalp/NER/blob/master/corpus/CoNLL-2003/eng.testa)
- [eng.testb](https://github.com/synalp/NER/blob/master/corpus/CoNLL-2003/eng.testb)

Văn bản gốc thuộc Reuters RCV1. Không commit các file này.

GloVe 100 chiều, bản chữ thường, 400.000 từ:

1. Tải [glove.6B.zip](https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip) (khoảng 822 MB). Trang mô tả: [https://github.com/stanfordnlp/glove](https://github.com/stanfordnlp/glove).
2. Giải nén và chỉ giữ `glove.6B.100d.txt` trong `data/embeddings/`.

Khi căn embedding, token được tra đúng chuỗi gốc rồi mới tới dạng chữ thường. `<PAD>` là vector 0. Từ không có trong GloVe nhận vector ngẫu nhiên trong khoảng \([-0.05, 0.05]\) và vẫn được học. Ma trận này chỉ là khởi tạo của `nn.Embedding`; train cập nhật tiếp, API không đọc lại file GloVe.

```powershell
python src/data_loader.py
```

Lệnh ghi vào `data/processed/`:

- `word_vocab.json`, `char_vocab.json` (chỉ học từ `eng.train`; chỉ số 0 là `<PAD>`, 1 là `<UNK>`)
- `label_map.json`
- `word_embeddings.pt`
- `stats.json`

Chưa có GloVe thì vocab vẫn được ghi. Trainer cảnh báo và khởi tạo embedding ngẫu nhiên. F1 khi đó không đạt 0.88. `python src/trainer.py` tự gọi bước này nếu chưa có vocab.

## Huấn luyện

Siêu tham số trong `configs/config.yaml`: batch 32, Adam với learning rate 0.001, weight decay `1e-5`, 20 epoch. Checkpoint giữ lại là epoch có Strict Span Macro-F1 cao nhất trên `eng.testa`.

```powershell
python src/trainer.py --config configs/config.yaml
```

Sinh ra:

- `checkpoints/bilstm_crf.pt`
- `checkpoints/best.pt` (bản API nạp)

Hai file này cùng một epoch của cấu hình đầy đủ (word + char + CRF). `best.pt` không bị ghi đè bởi ablation.

Thử nhanh một epoch:

```powershell
python src/trainer.py --config configs/config.yaml --epochs 1
```

Ablation, mỗi lệnh một lần train riêng:

```powershell
python src/trainer.py --config configs/config.yaml --use-crf false
python src/trainer.py --config configs/config.yaml --use-char false
```

Sinh ra `checkpoints/bilstm_only.pt` (softmax từng token, không CRF) và `checkpoints/bilstm_crf_no_char.pt`.

Log bắt đầu train ghi thiết bị thực tế, dạng `Train trên cuda` hoặc `Train trên cpu`.

## Kết quả lần train hiện tại

Cấu hình đầy đủ, GloVe đã nạp, chọn theo validation. Checkpoint không có trên git; số dưới đây là lần chạy đã chấm bằng `src/evaluator.py` trên `eng.testb`.

| | Giá trị |
|---|---|
| Epoch được giữ | 11 / 20 |
| Macro-F1 validation (`eng.testa`) | 0.9104 |
| Validation loss | 0.782 |
| Macro-F1 test | 0.8466 |
| Precision / Recall test (macro) | 0.8529 / 0.8406 |
| Micro-F1 test | 0.8614 |

F1 theo loại thực thể trên test (5.648 span):

| Nhãn | F1 | Số thực thể |
|---|---:|---:|
| PER | 0.9005 | 1.617 |
| LOC | 0.8939 | 1.668 |
| ORG | 0.8344 | 1.661 |
| MISC | 0.7577 | 702 |

Macro-F1 test **0.8466** chưa đạt mục tiêu 0.88. PER và LOC quanh 0.89–0.90. MISC và ORG kéo trung bình macro xuống. Validation cao hơn test khoảng 0.064.

## Đánh giá

```powershell
python src/evaluator.py --config configs/config.yaml
python src/evaluator.py --config configs/config.yaml --split valid
python src/evaluator.py --config configs/config.yaml --ablation
```

Mặc định chấm `eng.testb` với `checkpoints/best.pt`. `--checkpoint` trỏ file `.pt` khác. `--ablation` cần đủ ba file `bilstm_crf.pt`, `bilstm_only.pt`, `bilstm_crf_no_char.pt`; file nào thiếu thì bỏ qua, thiếu cả ba thì báo lỗi.

Báo cáo in ra stdout và ghi `checkpoints/eval_report.json` hoặc `checkpoints/ablation_report.json`.

## API

```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Process nạp checkpoint một lần lúc khởi động, theo thứ tự: biến môi trường `NER_CHECKPOINT`, rồi `checkpoints/best.pt`, rồi `checkpoints/bilstm_crf.pt`.

- `GET /health`: `status`, `model_loaded`, `model_version`, `device`, `checkpoint`, `use_crf`, `use_char`. Chưa có checkpoint thì `status` là `degraded`.
- `POST /predict`: body `{"text": "US President Biden met with Apple CEO Tim Cook in Washington."}`.

Response có `text`, `entities` (`text`, `label`, `start`, `end`, `confidence`), `safeguards` và `elapsed_ms`.

Văn bản rỗng hoặc chỉ khoảng trắng trả HTTP 400. Chưa có checkpoint trả HTTP 503. Lỗi không lường trước trả HTTP 500.

Văn bản được tách câu theo `.` `!` `?`, rồi tách khúc tối đa 128 token, vì mô hình học trên câu CoNLL. Độ tin cậy là xác suất softmax của nhãn đã chọn tại từng token, lấy trung bình trên span. `api/safeguards.py` gỡ span NER nếu chồng lên email, URL hoặc số điện thoại; các đoạn đó nằm ở `safeguards`, không gán thành PER, ORG, LOC hay MISC.

## Dashboard

Chạy API trước, rồi:

```powershell
streamlit run ui/app.py
```

Giao diện hai cột:

- Trái: chọn bài mẫu hoặc dán tin tiếng Anh.
- Phải: bài được highlight (`PER` xanh dương, `ORG` đỏ, `LOC` xanh lá, `MISC` vàng), phân bố nhãn và top 5 thực thể.

Địa chỉ API mặc định lấy cổng trong `configs/config.yaml` và gọi `127.0.0.1`. Có thể sửa trên sidebar.

## Kiểm thử

```powershell
pytest tests/
```

`tests/test_data.py` kiểm tra định dạng CoNLL và span BIO. `tests/test_model.py` kiểm tra forward, Viterbi hoặc softmax, và backward của ba biến thể. `tests/test_api.py` kiểm tra HTTP 400, 503 và một pipeline nhỏ không cần checkpoint thật.

## Ghi chú triển khai

- Char-BiLSTM lấy hidden state cuối của hai hướng. Vector ký tự có chiều `2 * char_lstm_hidden_dim` (50 × 2 = 100) rồi nối với embedding từ 100 chiều.
- BiLSTM ngữ cảnh 2 lớp, hidden 256 mỗi hướng, dropout 0.5.
- CRF dùng `pytorch-crf`: loss là negative log-likelihood, suy luận bằng Viterbi. Tắt CRF thì mỗi token dùng cross-entropy và `argmax`.
- Padding từ và ký tự dùng chỉ số 0. Nhãn pad là `-100` và không đi vào loss.
- DataLoader đặt `num_workers=0` để chạy trên Windows.
