import os
import re

import pandas as pd
import streamlit as st
from collections import Counter


st.set_page_config(page_title="분석 리포트 대시보드", layout="wide")


def make_card_container():
    """Streamlit 버전에 따라 'border=True'가 없을 수 있어 안전하게 처리합니다."""

    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def read_csv_safely(uploaded_file):
    """인코딩 문제(utf-8/cp949)로 에러가 나지 않도록 안전하게 읽습니다."""

    try:
        return pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding="cp949")


def tokenize_korean_text(text):
    """리뷰 텍스트를 단어 리스트로 변환(초보자용: 단순 정규식 + split)."""

    text = re.sub(r"[^0-9A-Za-z가-힣\s]", " ", str(text))
    words = text.split()

    # 너무 짧은 토큰 제거 + 흔한 불용어(최소한만)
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

    cleaned = []
    for w in words:
        w = w.lower().strip()
        if len(w) < 2:
            continue
        if w in stopwords:
            continue
        cleaned.append(w)

    return cleaned


def standardize_columns(df):
    """영문/한글 컬럼이 섞여 있어도 분석이 가능하도록 표준 컬럼(한글)을 만들어줍니다.

    기대 영문 컬럼: user, score, review, date, reply
    분석 표준 컬럼(한글): 평점, 리뷰, 작성일
    """

    df_work = df.copy()
    created = []

    # 점수(score) → 평점
    if "평점" not in df_work.columns and "score" in df_work.columns:
        df_work["평점"] = df_work["score"]
        created.append("평점(←score)")

    # 리뷰(review) → 리뷰
    if "리뷰" not in df_work.columns and "review" in df_work.columns:
        df_work["리뷰"] = df_work["review"]
        created.append("리뷰(←review)")

    # 날짜(date) → 작성일
    if "작성일" not in df_work.columns and "date" in df_work.columns:
        df_work["작성일"] = df_work["date"]
        created.append("작성일(←date)")

    return df_work, created


@st.cache_resource
def get_local_sentiment_pipeline(local_dir, model_id):
    """로컬 폴더에 모델이 있으면 로드하고, 없으면 다운로드 후 저장합니다."""

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    os.makedirs(local_dir, exist_ok=True)

    # 1) 로컬 우선 로드
    try:
        tokenizer = AutoTokenizer.from_pretrained(local_dir)
        model = AutoModelForSequenceClassification.from_pretrained(local_dir)
    except Exception:
        # 2) 로컬에 없으면 다운로드(1회 인터넷 필요)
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


def stars_label_to_sentiment(label):
    """nlptown 모델 출력(label: '1 star'~'5 stars')을 pos/neu/neg로 매핑합니다."""

    # 예: '5 stars' / '1 star'
    m = re.search(r"([1-5])", str(label))
    if not m:
        return "unknown"
    stars = int(m.group(1))
    if stars >= 4:
        return "positive"
    if stars == 3:
        return "neutral"
    return "negative"


def score_to_sentiment(x):
    """평점 기반 감성 라벨(보조 지표)."""

    if pd.isna(x):
        return "unknown"
    if x >= 4:
        return "positive"
    if x == 3:
        return "neutral"
    return "negative"


# =============================
# 1) 페이지 상단: 제목/설명
# =============================
st.title("리뷰 데이터 분석 리포트")
st.caption(
    "CSV 파일을 업로드한 뒤, 파일 정보를 확인하고 [분석 시작] 버튼을 누르면 기본 분석 리포트를 생성합니다."
)


# =============================
# 2) CSV 업로드
# =============================
uploaded_file = st.file_uploader("CSV 파일을 업로드하세요", type=["csv"])


if uploaded_file is not None:
    # =============================
    # 업로드
    # =============================
    df = read_csv_safely(uploaded_file)
    df_work, created_cols = standardize_columns(df)
    st.success("업로드 성공! 이제 파일 정보를 확인하고 분석을 시작해보세요.")

    # =============================
    # 파일 정보 (기본 정보 섹션)
    # =============================
    basic_card = make_card_container()
    with basic_card:
        st.header("1. 기본 정보")
        st.caption("업로드한 파일의 크기와 구조를 먼저 확인합니다. (기대 컬럼: user, score, review, date, reply)")

        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            st.metric("파일명", uploaded_file.name)
        with c2:
            st.metric("행 개수", f"{df.shape[0]:,}")
        with c3:
            st.metric("열 개수", f"{df.shape[1]:,}")

        st.write("컬럼 목록:")
        st.write(list(df.columns))

        if created_cols:
            st.info("분석을 위해 아래 표준 컬럼을 자동 생성했습니다: " + ", ".join(created_cols))
        else:
            st.caption("표준 컬럼(평점/리뷰/작성일)은 이미 존재하거나, 생성할 원본 컬럼이 없습니다.")

    # =============================
    # 데이터 미리보기
    # =============================
    preview_card = make_card_container()
    with preview_card:
        st.subheader("데이터 미리보기")
        st.caption("상위 5개 행을 확인해 데이터가 올바르게 읽혔는지 점검합니다.")
        st.dataframe(df.head(5), use_container_width=True)

    # =============================
    # 7) 분석 시작 버튼
    # =============================
    analyze_clicked = st.button("분석 시작", type="primary", use_container_width=True)

    if analyze_clicked:
        # -----------------------------
        # 개요 분석
        # -----------------------------
        overview_card = make_card_container()
        with overview_card:
            st.header("2. 개요 분석")
            st.caption("리뷰 수/평점/기간을 KPI로 요약하고, 기간별 리뷰 추이를 확인합니다.")

            k1, k2, k3 = st.columns(3)
            k1.metric("전체 리뷰 수", f"{len(df_work):,}")

            avg_rating = None
            if "평점" in df_work.columns:
                rating_series = pd.to_numeric(df_work["평점"], errors="coerce")
                if rating_series.notna().sum() > 0:
                    avg_rating = round(float(rating_series.mean()), 2)
                    k2.metric("평균 평점", avg_rating)
                else:
                    k2.metric("평균 평점", "-")
                    st.warning("'평점' 컬럼이 숫자로 변환되지 않아 평균 평점을 계산할 수 없습니다.")
            else:
                k2.metric("평균 평점", "-")
                st.info("'평점' 컬럼이 없어 평균 평점은 표시하지 않습니다.")

            period_text = "-"
            if "작성일" in df_work.columns:
                date_series = pd.to_datetime(df_work["작성일"], errors="coerce")
                valid_dates = date_series.dropna()
                if len(valid_dates) > 0:
                    start_date = valid_dates.min().date()
                    end_date = valid_dates.max().date()
                    period_text = f"{start_date} ~ {end_date}"
                else:
                    st.warning("'작성일' 컬럼을 날짜로 변환할 수 없어 기간을 계산할 수 없습니다.")
            else:
                st.info("'작성일' 컬럼이 없어 작성 기간/추이 차트는 표시하지 않습니다.")

            k3.metric("리뷰 작성 기간", period_text)

            if "작성일" in df_work.columns:
                date_series = pd.to_datetime(df_work["작성일"], errors="coerce")
                valid_mask = date_series.notna()
                if valid_mask.sum() > 0:
                    temp = df_work.loc[valid_mask].copy()
                    temp["작성일"] = date_series.loc[valid_mask]
                    by_day = temp.groupby(temp["작성일"].dt.date).size()
                    by_day = by_day.sort_index()

                    st.subheader("기간별 리뷰 수")
                    st.line_chart(by_day)
                else:
                    st.warning("유효한 날짜 데이터가 없어 기간별 리뷰 수 차트를 그릴 수 없습니다.")

        # -----------------------------
        # 키워드 분석
        # -----------------------------
        keyword_card = make_card_container()
        with keyword_card:
            st.header("3. 키워드 / 보이스 오브 커스터머")
            st.caption("리뷰 텍스트에서 자주 등장하는 단어 TOP 20을 추출합니다.")

            if "리뷰" in df_work.columns:
                all_text = " ".join(df_work["리뷰"].dropna().astype(str).tolist())
                tokens = tokenize_korean_text(all_text)

                if len(tokens) == 0:
                    st.warning("리뷰 텍스트에서 분석할 단어가 충분하지 않습니다.")
                else:
                    counter = Counter(tokens)
                    top20 = counter.most_common(20)

                    top_df = pd.DataFrame(top20, columns=["단어", "빈도"])

                    t1, t2 = st.columns([1, 1])
                    with t1:
                        st.subheader("TOP 20 단어")
                        st.dataframe(top_df, use_container_width=True, hide_index=True)
                    with t2:
                        st.subheader("빈도 시각화")
                        st.bar_chart(top_df.set_index("단어"))
            else:
                st.info("'리뷰' 컬럼이 없어 키워드 분석은 건너뜁니다.")

        # -----------------------------
        # 감성 분석
        # -----------------------------
        sentiment_card = make_card_container()
        with sentiment_card:
            st.header("4. 감성 분석")
            st.caption(
                "리뷰 텍스트 기반(모델) 감성을 기본으로 보여주고, 평점(score) 기반 감성은 보조 지표로 함께 제공합니다."
            )

            left, right = st.columns(2)

            # (A) 모델 기반 감성 분석: review 텍스트
            with left:
                st.subheader("모델 기반 감성(리뷰 텍스트)")

                if "리뷰" not in df_work.columns:
                    st.info("'review'/'리뷰' 컬럼이 없어 모델 기반 감성 분석은 건너뜁니다.")
                else:
                    reviews = df_work["리뷰"].dropna().astype(str)
                    reviews = reviews[reviews.str.strip() != ""]
                    if len(reviews) == 0:
                        st.warning("분석할 리뷰 텍스트가 없습니다.")
                    else:
                        model_id = "nlptown/bert-base-multilingual-uncased-sentiment"
                        local_dir = os.path.join("app", "model", "nlptown-bert-multilingual-sentiment")

                        already_downloaded = os.path.exists(os.path.join(local_dir, "config.json"))
                        st.caption(f"로컬 모델 경로: {local_dir}")
                        st.caption("모델 상태: " + ("다운로드됨" if already_downloaded else "미다운로드(최초 1회 다운로드 필요)"))

                        try:
                            with st.spinner("감정 분석 모델을 준비 중입니다(최초 1회 다운로드 가능)..."):
                                clf = get_local_sentiment_pipeline(local_dir=local_dir, model_id=model_id)

                            batch_size = 16
                            texts = reviews.tolist()
                            sentiments = []

                            progress = st.progress(0)
                            for start in range(0, len(texts), batch_size):
                                end = min(start + batch_size, len(texts))
                                batch = texts[start:end]
                                outputs = clf(batch, truncation=True, max_length=256)
                                for out in outputs:
                                    sentiments.append(stars_label_to_sentiment(out.get("label")))
                                progress.progress(int(end / len(texts) * 100))

                            model_counts = pd.Series(sentiments).value_counts()
                            st.bar_chart(model_counts)
                        except Exception as e:
                            st.error("모델 기반 감성 분석 중 오류가 발생했습니다.")
                            st.caption(str(e))
                            st.info(
                                "처음 실행에서는 인터넷이 필요할 수 있습니다. 모델이 다운로드되면 이후에는 로컬에서만 동작합니다."
                            )

            # (B) 점수 기반 감성 분석(보조): score
            with right:
                st.subheader("점수 기반 감성(보조 지표)")

                if "평점" not in df_work.columns:
                    st.info("'score'/'평점' 컬럼이 없어 점수 기반 감성 분석은 건너뜁니다.")
                else:
                    rating_series = pd.to_numeric(df_work["평점"], errors="coerce")
                    sentiment = rating_series.apply(score_to_sentiment)
                    counts = sentiment.value_counts()
                    st.bar_chart(counts)

        # -----------------------------
        # 인사이트
        # -----------------------------
        insight_card = make_card_container()
        with insight_card:
            st.header("5. 인사이트")
            st.caption("앞선 분석 결과를 바탕으로 바로 활용 가능한 요약 포인트를 제공합니다.")

            insights = []
            insights.append(f"전체 리뷰 수는 **{len(df_work):,}개** 입니다.")

            if "평점" in df_work.columns:
                rating_series = pd.to_numeric(df_work["평점"], errors="coerce")
                if rating_series.notna().sum() > 0:
                    insights.append(f"평균 평점은 **{round(float(rating_series.mean()), 2)}** 입니다.")

            if "작성일" in df_work.columns:
                date_series = pd.to_datetime(df_work["작성일"], errors="coerce")
                valid_dates = date_series.dropna()
                if len(valid_dates) > 0:
                    insights.append(
                        f"리뷰 작성 기간은 **{valid_dates.min().date()} ~ {valid_dates.max().date()}** 입니다."
                    )

            if "리뷰" in df_work.columns:
                all_text = " ".join(df_work["리뷰"].dropna().astype(str).tolist())
                tokens = tokenize_korean_text(all_text)
                if len(tokens) > 0:
                    top_word, top_count = Counter(tokens).most_common(1)[0]
                    insights.append(f"가장 많이 등장한 키워드는 **{top_word}({top_count}회)** 입니다.")

            if "평점" in df_work.columns:
                rating_series = pd.to_numeric(df_work["평점"], errors="coerce")
                sentiment = rating_series.apply(score_to_sentiment)
                counts = sentiment.value_counts()
                known_total = int(counts.drop(labels=["unknown"], errors="ignore").sum())
                if known_total > 0:
                    pos = int(counts.get("positive", 0))
                    neg = int(counts.get("negative", 0))
                    insights.append(
                        f"점수 기반 감성(보조)에서 positive 비중은 **{round(pos / known_total * 100, 1)}%**, negative 비중은 **{round(neg / known_total * 100, 1)}%** 입니다."
                    )

            # 모델 기반 감성 인사이트(가능한 경우)
            if "리뷰" in df_work.columns:
                reviews = df_work["리뷰"].dropna().astype(str)
                reviews = reviews[reviews.str.strip() != ""]
                if len(reviews) > 0:
                    # 모델이 준비되어 있다면(로컬/다운로드 포함) 분포를 계산해 인사이트에 추가
                    model_id = "nlptown/bert-base-multilingual-uncased-sentiment"
                    local_dir = os.path.join("app", "model", "nlptown-bert-multilingual-sentiment")
                    try:
                        clf = get_local_sentiment_pipeline(local_dir=local_dir, model_id=model_id)
                        sample_texts = reviews.head(200).tolist()
                        outputs = clf(sample_texts, truncation=True, max_length=256)
                        mapped = [stars_label_to_sentiment(o.get("label")) for o in outputs]
                        m_counts = pd.Series(mapped).value_counts()
                        m_total = int(m_counts.sum())
                        if m_total > 0:
                            pos = int(m_counts.get("positive", 0))
                            neg = int(m_counts.get("negative", 0))
                            insights.append(
                                "모델 기반 감성(리뷰 텍스트)에서 "
                                f"positive 비중은 **{round(pos / m_total * 100, 1)}%**, "
                                f"negative 비중은 **{round(neg / m_total * 100, 1)}%** 입니다. (상위 200개 리뷰 기준)"
                            )
                    except Exception:
                        pass

            insight_box = make_card_container()
            with insight_box:
                st.subheader("핵심 요약")
                for item in insights:
                    st.markdown(f"- {item}")

else:
    st.info("먼저 CSV 파일을 업로드해주세요. (컬럼: user / score / review / date / reply)")