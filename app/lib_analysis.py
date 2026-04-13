from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from typing import Any, Iterable, Optional

import pandas as pd


def make_card_container(st):
    """Streamlit 버전에 따라 border=True가 없을 수 있어 안전하게 처리."""

    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def read_csv_safely(uploaded_file) -> pd.DataFrame:
    """인코딩 문제(utf-8/cp949)로 에러가 나지 않도록 안전하게 읽습니다."""

    try:
        return pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding="cp949")


def tokenize_korean_text(text: str) -> list[str]:
    text = re.sub(r"[^0-9A-Za-z가-힣\s]", " ", str(text))
    words = text.split()

    stopwords = {
        "그리고",
        "그러나",
        "하지만",
        "그래서",
        "저는",
        "제가",
        "정말",
        "너무",
        "the",
        "and",
        "to",
        "of",
        "is",
        "in",
        "a",
    }

    cleaned: list[str] = []
    for w in words:
        w = w.lower().strip()
        if len(w) < 2:
            continue
        if w in stopwords:
            continue
        cleaned.append(w)

    return cleaned


def standardize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """영문/한글 컬럼이 섞여도 분석 가능한 표준 컬럼(한글)을 만들어줍니다.

    표준 컬럼(한글): 작성자, 평점, 리뷰, 작성일, 앱버전

    지원 입력(예시)
    - 업로드 CSV: user, score, review, date
    - Play Store: userName, content, score, at, appVersion
    """

    df_work = df.copy()
    created: list[str] = []

    mappings = [
        ("평점", ["score", "rating"]),
        ("리뷰", ["review", "content", "text"]),
        ("작성일", ["date", "at", "createdAt", "time"]),
        ("작성자", ["user", "userName", "author", "username"]),
        ("앱버전", ["appVersion", "version", "app_version"]),
    ]

    for std_col, candidates in mappings:
        if std_col in df_work.columns:
            continue
        found = None
        for c in candidates:
            if c in df_work.columns:
                found = c
                break
        if found is not None:
            df_work[std_col] = df_work[found]
            created.append(f"{std_col}(←{found})")

    return df_work, created


def normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    if "작성일" in result.columns:
        result["작성일"] = pd.to_datetime(result["작성일"], errors="coerce")

    if "평점" in result.columns:
        result["평점"] = pd.to_numeric(result["평점"], errors="coerce")

    if "앱버전" in result.columns:
        result["앱버전"] = result["앱버전"].fillna("").astype(str)

    if "리뷰" in result.columns:
        result["리뷰"] = result["리뷰"].fillna("").astype(str)

    return result


def score_to_sentiment(x) -> str:
    if pd.isna(x):
        return "unknown"
    if x >= 4:
        return "positive"
    if x == 3:
        return "neutral"
    return "negative"


def stars_label_to_sentiment(label: str) -> str:
    m = re.search(r"([1-5])", str(label))
    if not m:
        return "unknown"
    stars = int(m.group(1))
    if stars >= 4:
        return "positive"
    if stars == 3:
        return "neutral"
    return "negative"


def scrub_text_for_llm(text: str, max_chars: int = 280) -> str:
    """토큰 절약 + 개인정보/URL 최소화를 위해 텍스트를 축약/정리합니다."""

    t = str(text)
    t = re.sub(r"https?://\S+", "[URL]", t)
    t = re.sub(r"\b[\w.\-]+@[\w\-]+\.[\w\-.]+\b", "[EMAIL]", t)
    t = re.sub(r"\b\d{2,4}[-.\s]?\d{3,4}[-.\s]?\d{4}\b", "[PHONE]", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars:
        t = t[: max_chars - 1] + "…"
    return t


def df_fingerprint(df: pd.DataFrame, cols: Optional[list[str]] = None) -> str:
    """캐시 키용으로 DataFrame 내용을 가볍게 지문(fingerprint)화합니다."""

    if df is None or df.empty:
        return "empty"

    use_cols = cols or [c for c in ["작성일", "평점", "리뷰", "앱버전"] if c in df.columns]
    if not use_cols:
        use_cols = list(df.columns)

    # 해시 계산 비용을 줄이기 위해 문자열 리뷰는 길이만 사용
    work = df[use_cols].copy()
    if "리뷰" in work.columns:
        work["리뷰"] = work["리뷰"].astype(str).str.len()

    hashed = pd.util.hash_pandas_object(work, index=True).values
    digest = hashlib.sha1(hashed.tobytes()).hexdigest()
    return digest


def bucket_timeseries(
    df: pd.DataFrame,
    freq: str,
    date_col: str = "작성일",
    score_col: str = "평점",
) -> tuple[pd.Series, pd.Series]:
    """freq에 따라 리뷰 수/평점 평균 시계열을 반환합니다."""

    if df.empty or date_col not in df.columns:
        return pd.Series(dtype=int), pd.Series(dtype=float)

    temp = df.copy()
    temp = temp[temp[date_col].notna()].copy()
    if temp.empty:
        return pd.Series(dtype=int), pd.Series(dtype=float)

    temp = temp.set_index(date_col).sort_index()

    review_counts = temp[score_col].resample(freq).size() if score_col in temp.columns else temp.resample(freq).size()

    if score_col in temp.columns:
        avg_scores = temp[score_col].resample(freq).mean()
    else:
        avg_scores = pd.Series(dtype=float)

    return review_counts, avg_scores


def build_version_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """리뷰의 앱버전(appVersion)으로 '버전별 최초 등장일' 타임라인(추정)을 만듭니다."""

    if df.empty or "앱버전" not in df.columns or "작성일" not in df.columns:
        return pd.DataFrame(columns=["앱버전", "최초등장일", "마지막등장일", "리뷰수", "평균평점"])

    temp = df.copy()
    temp = temp[temp["작성일"].notna()].copy()
    temp["앱버전"] = temp["앱버전"].fillna("").astype(str)
    temp = temp[temp["앱버전"].str.strip() != ""].copy()

    if temp.empty:
        return pd.DataFrame(columns=["앱버전", "최초등장일", "마지막등장일", "리뷰수", "평균평점"])

    grouped = temp.groupby("앱버전")
    out = grouped.agg(
        최초등장일=("작성일", "min"),
        마지막등장일=("작성일", "max"),
        리뷰수=("리뷰", "size"),
    )

    if "평점" in temp.columns:
        out["평균평점"] = grouped["평점"].mean()
    else:
        out["평균평점"] = float("nan")

    out = out.reset_index().sort_values(["최초등장일", "앱버전"], ascending=[True, True])
    return out


def keyword_topn(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    if df.empty or "리뷰" not in df.columns:
        return pd.DataFrame(columns=["단어", "빈도"])

    all_text = " ".join(df["리뷰"].dropna().astype(str).tolist())
    tokens = tokenize_korean_text(all_text)
    if not tokens:
        return pd.DataFrame(columns=["단어", "빈도"])

    topn = Counter(tokens).most_common(n)
    return pd.DataFrame(topn, columns=["단어", "빈도"])


def build_llm_payload(
    df: pd.DataFrame,
    review_counts: pd.Series,
    avg_scores: pd.Series,
    model_sentiment_counts: Optional[dict[str, int]] = None,
    app_meta: Optional[dict[str, Any]] = None,
    top_keywords: Optional[pd.DataFrame] = None,
    sample_recent_n: int = 20,
    sample_low_rating_n: int = 20,
) -> str:
    """OpenAI에 보낼 '요약+raw 발췌' 페이로드를 토큰 절약 형태로 생성합니다."""

    def _series_tail_to_json_dict(series: pd.Series, n: int = 5, round_digits: Optional[int] = None) -> dict[str, Any]:
        if series is None:
            return {}
        tail = series.tail(n)
        out: dict[str, Any] = {}
        for k, v in tail.items():
            key = str(k)
            if pd.isna(v):
                out[key] = None
            else:
                if round_digits is not None:
                    try:
                        out[key] = round(float(v), round_digits)
                    except Exception:
                        out[key] = str(v)
                else:
                    # count 등은 int로
                    try:
                        out[key] = int(v)
                    except Exception:
                        try:
                            out[key] = float(v)
                        except Exception:
                            out[key] = str(v)
        return out

    # 집계 요약(숫자 중심)
    summary: dict[str, Any] = {
        "rows": int(len(df)) if df is not None else 0,
        "date_min": None,
        "date_max": None,
        "avg_rating_overall": None,
        "review_counts": {
            "points": int(len(review_counts)) if review_counts is not None else 0,
            "last": _series_tail_to_json_dict(review_counts, n=5),
        },
        "avg_scores": {
            "points": int(len(avg_scores)) if avg_scores is not None else 0,
            "last": _series_tail_to_json_dict(avg_scores, n=5, round_digits=3),
        },
        "model_sentiment": model_sentiment_counts or {},
        "keywords_top": [],
        "app_meta": {},
    }

    if df is not None and not df.empty and "작성일" in df.columns:
        valid = df["작성일"].dropna()
        if len(valid) > 0:
            summary["date_min"] = str(valid.min().date())
            summary["date_max"] = str(valid.max().date())

    if df is not None and not df.empty and "평점" in df.columns:
        s = pd.to_numeric(df["평점"], errors="coerce")
        if s.notna().sum() > 0:
            summary["avg_rating_overall"] = round(float(s.mean()), 3)

    if top_keywords is not None and not top_keywords.empty:
        # 토큰 절약: 상위 10개만, 단어+빈도만
        for _, row in top_keywords.head(10).iterrows():
            summary["keywords_top"].append({"w": str(row["단어"]), "c": int(row["빈도"])})

    if isinstance(app_meta, dict) and app_meta:
        # 토큰 절약: 필요한 키만
        keep_keys = ["title", "developer", "updated", "version", "recentChanges", "score", "ratings", "installs"]
        meta_small = {k: app_meta.get(k) for k in keep_keys if k in app_meta}
        # recentChanges는 길 수 있으니 축약
        if "recentChanges" in meta_small and meta_small["recentChanges"]:
            meta_small["recentChanges"] = scrub_text_for_llm(str(meta_small["recentChanges"]), max_chars=600)
        summary["app_meta"] = meta_small

    # raw 발췌(리뷰 일부)
    samples: dict[str, list[dict[str, Any]]] = {"recent": [], "low_rating": []}
    if df is not None and not df.empty and "리뷰" in df.columns:
        temp = df.copy()
        if "작성일" in temp.columns:
            temp = temp.sort_values("작성일", ascending=False)
        recent = temp.head(sample_recent_n)

        for _, r in recent.iterrows():
            samples["recent"].append(
                {
                    "d": str(r.get("작성일").date()) if pd.notna(r.get("작성일")) else None,
                    "s": float(r.get("평점")) if pd.notna(r.get("평점")) else None,
                    "v": str(r.get("앱버전", ""))[:20],
                    "t": scrub_text_for_llm(r.get("리뷰", "")),
                }
            )

        if "평점" in temp.columns:
            low = temp.sort_values("평점", ascending=True).head(sample_low_rating_n)
            for _, r in low.iterrows():
                samples["low_rating"].append(
                    {
                        "d": str(r.get("작성일").date()) if pd.notna(r.get("작성일")) else None,
                        "s": float(r.get("평점")) if pd.notna(r.get("평점")) else None,
                        "v": str(r.get("앱버전", ""))[:20],
                        "t": scrub_text_for_llm(r.get("리뷰", "")),
                    }
                )

    payload = {"summary": summary, "samples": samples}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def get_local_sentiment_pipeline(local_dir: str, model_id: str, st=None):
    """감성 분석 파이프라인을 반환합니다.

    우선순위:
    1. ONNX INT8 양자화 모델 (app/model/nlptown-bert-onnx-int8) — 가장 빠르고 가벼움
    2. 로컬 safetensors 모델 (local_dir)
    3. HuggingFace Hub에서 다운로드 (최초 1회, local_dir에 저장)
    """
    from transformers import AutoTokenizer, pipeline

    # ── 1순위: ONNX INT8 양자화 모델 ──
    onnx_int8_dir = os.path.join(os.path.dirname(local_dir), "nlptown-bert-onnx-int8")
    onnx_int8_file = os.path.join(onnx_int8_dir, "model_int8.onnx")

    if os.path.exists(onnx_int8_file):
        try:
            from optimum.onnxruntime import ORTModelForSequenceClassification
            tokenizer = AutoTokenizer.from_pretrained(
                local_dir if os.path.exists(os.path.join(local_dir, "tokenizer.json")) else model_id
            )
            ort_model = ORTModelForSequenceClassification.from_pretrained(
                onnx_int8_dir, file_name="model_int8.onnx"
            )
            return pipeline(
                task="text-classification",
                model=ort_model,
                tokenizer=tokenizer,
                return_all_scores=False,
            )
        except Exception:
            pass  # ONNX 로드 실패 시 다음 옵션으로 fallback

    # ── 2순위: 로컬 safetensors / 3순위: HuggingFace Hub 다운로드 ──
    from transformers import AutoModelForSequenceClassification

    os.makedirs(local_dir, exist_ok=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(local_dir)
        model = AutoModelForSequenceClassification.from_pretrained(local_dir)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
        tokenizer.save_pretrained(local_dir)
        model.save_pretrained(local_dir)

    return pipeline(
        task="text-classification",
        model=model,
        tokenizer=tokenizer,
        return_all_scores=False,
    )



def run_model_sentiment_full(
    df: pd.DataFrame,
    clf,
    text_col: str = "리뷰",
    batch_size: int = 16,
    st=None,
) -> list[str]:
    """전체 리뷰 텍스트에 대해 로컬 모델 감성분석을 수행하고 pos/neu/neg 리스트를 반환합니다."""

    if df is None or df.empty or text_col not in df.columns:
        return []

    reviews = df[text_col].dropna().astype(str)
    reviews = reviews[reviews.str.strip() != ""]
    if len(reviews) == 0:
        return []

    texts = reviews.tolist()
    sentiments: list[str] = []

    progress = None
    if st is not None:
        progress = st.progress(0)

    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        batch = texts[start:end]
        outputs = clf(batch, truncation=True, max_length=256)
        for out in outputs:
            sentiments.append(stars_label_to_sentiment(out.get("label")))
        if progress is not None:
            progress.progress(int(end / len(texts) * 100))

    return sentiments
