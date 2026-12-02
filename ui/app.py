"""Dashboard Streamlit: highlight thực thể và thống kê tin tức."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import streamlit as st
import yaml

LABEL_COLORS = {
    "PER": "#2563eb",
    "ORG": "#dc2626",
    "LOC": "#16a34a",
    "MISC": "#ca8a04",
}

SAMPLES = {
    "Chính trị và công nghệ": (
        "US President Biden met with Apple CEO Tim Cook in Washington."
    ),
    "Thể thao": (
        "Lionel Messi scored for Inter Miami against LA Galaxy in Los Angeles."
    ),
    "Kinh doanh": (
        "Microsoft announced a partnership with OpenAI in San Francisco on Tuesday."
    ),
    "Có email và URL": (
        "Email press@reuters.com or visit https://www.reuters.com for the full report from London."
    ),
}


def default_api_url() -> str:
    """Lấy cổng API từ config. Host client luôn là máy local."""
    config_path = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
    port = 8000
    if config_path.is_file():
        with config_path.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        port = int(config.get("api", {}).get("port", 8000))
    return f"http://127.0.0.1:{port}"


def render_highlighted(text: str, entities: list) -> str:
    """Bọc thực thể bằng span màu theo loại nhãn.

    Args:
        text: Bài báo gốc.
        entities: Thực thể trả về từ API, đã có ``start``, ``end``, ``label``.

    Returns:
        Đoạn HTML an toàn để nhúng vào markdown.
    """
    pieces = []
    cursor = 0
    ordered = sorted(entities, key=lambda item: int(item["start"]))
    for entity in ordered:
        start = int(entity["start"])
        end = int(entity["end"])
        if start < cursor or end > len(text):
            continue
        pieces.append(html.escape(text[cursor:start]))
        label = str(entity["label"])
        color = LABEL_COLORS.get(label, "#6b7280")
        snippet = html.escape(text[start:end])
        confidence = float(entity.get("confidence", 0.0))
        pieces.append(
            "<span style=\""
            f"background:{color}22;color:{color};font-weight:600;"
            "border-radius:4px;padding:0 4px;\" "
            f"title=\"{html.escape(label)} {confidence:.2f}\">"
            f"{snippet} <sub>{html.escape(label)}</sub></span>"
        )
        cursor = end
    pieces.append(html.escape(text[cursor:]))
    return (
        "<div style=\"line-height:1.8;font-size:1.05rem;\">"
        + "".join(pieces)
        + "</div>"
    )


def call_predict(api_url: str, text: str) -> dict:
    """Gọi ``POST /predict`` và đổi lỗi mạng thành ``RuntimeError`` dễ đọc."""
    try:
        response = requests.post(
            f"{api_url.rstrip('/')}/predict",
            json={"text": text},
            timeout=30,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            "Không kết nối được API. Hãy chạy `uvicorn api.main:app --port 8000` trước."
        ) from exc
    if response.status_code != 200:
        detail = response.text
        try:
            detail = response.json().get("detail", detail)
        except ValueError:
            pass
        raise RuntimeError(f"API trả HTTP {response.status_code}: {detail}")
    return response.json()


def fetch_health(api_url: str) -> Optional[dict]:
    """Đọc ``/health``. Trả ``None`` nếu service chưa bật."""
    try:
        response = requests.get(f"{api_url.rstrip('/')}/health", timeout=3)
    except requests.RequestException:
        return None
    if response.status_code != 200:
        return None
    return response.json()


def main() -> None:
    """Dựng bố cục hai cột: nhập bài bên trái, highlight và thống kê bên phải."""
    st.set_page_config(page_title="Giám sát tin tức NER", layout="wide")
    st.title("Giám sát và phân tích tin tức")
    st.caption(
        "Nhận dạng thực thể tên riêng bằng BiLSTM-CRF trên CoNLL-2003. "
        "Mục tiêu: Strict Span Macro-F1 ≥ 0.88, latency dưới 150 ms mỗi câu trên CPU."
    )

    api_url = st.sidebar.text_input("Địa chỉ API", value=default_api_url())
    health = fetch_health(api_url)
    if health is None:
        st.sidebar.error("API chưa phản hồi.")
    else:
        status = "Sẵn sàng" if health.get("model_loaded") else "Chưa nạp checkpoint"
        st.sidebar.success(f"{status} | phiên bản {health.get('model_version', '-')}")
        st.sidebar.write(f"Thiết bị: `{health.get('device', '-')}`")

    st.sidebar.markdown("**Chú giải màu**")
    for label, color in LABEL_COLORS.items():
        st.sidebar.markdown(
            f"<span style=\"color:{color};font-weight:600;\">{label}</span>",
            unsafe_allow_html=True,
        )

    if "analysis" not in st.session_state:
        st.session_state.analysis = None

    left, right = st.columns(2)
    with left:
        st.subheader("Bài viết")
        sample_name = st.selectbox("Bài mẫu", list(SAMPLES) + ["(tự nhập)"])
        default_text = SAMPLES.get(sample_name, "")
        article = st.text_area(
            "Nội dung tin tức",
            value=default_text,
            height=280,
            key=f"article-{sample_name}",
        )
        analyze = st.button(
            "Phân tích thực thể",
            type="primary",
            disabled=not bool(article.strip()),
        )
        if analyze:
            try:
                st.session_state.analysis = call_predict(api_url, article)
            except RuntimeError as exc:
                st.session_state.analysis = {"error": str(exc)}

    with right:
        st.subheader("Thực thể được đánh dấu")
        payload = st.session_state.analysis
        if not payload:
            st.info("Nhập bài hoặc chọn bài mẫu, rồi bấm phân tích.")
        elif payload.get("error"):
            st.error(payload["error"])
        else:
            entities = payload.get("entities", [])
            st.markdown(
                render_highlighted(payload.get("text", ""), entities),
                unsafe_allow_html=True,
            )
            st.caption(f"Thời gian xử lý: {payload.get('elapsed_ms', 0):.1f} ms")
            flags = payload.get("safeguards", [])
            if flags:
                st.info(
                    "Safeguard đã loại span chồng lên: "
                    + ", ".join(f"{flag['type']} ({flag['text']})" for flag in flags)
                )
            if not entities:
                st.warning("Không phát hiện thực thể tên riêng.")
            else:
                frame = pd.DataFrame(entities)
                st.markdown("**Phân bố nhãn**")
                st.bar_chart(frame["label"].value_counts())
                grouped = (
                    frame.groupby(["text", "label"], as_index=False)
                    .size()
                    .rename(columns={"size": "count"})
                    .sort_values("count", ascending=False)
                    .head(5)
                )
                st.markdown("**Top 5 thực thể**")
                st.dataframe(grouped, use_container_width=True, hide_index=True)


main()
