"""
Google Play 리뷰 수집 & 분석 통합 웹앱
실행: streamlit run app.py
"""

import os
import sys
import textwrap
from io import StringIO
from typing import Optional

import pandas as pd
import streamlit as st
from openai import OpenAI

# app/ 폴더의 라이브러리를 임포트할 수 있도록 경로 추가
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))

from lib_playstore import (
    fetch_app_metadata,
    fetch_reviews,
    filter_reviews_by_period,
    search_apps,
)
from lib_analysis import (
    bucket_timeseries,
    build_llm_payload,
    build_version_timeline,
    df_fingerprint,
    get_local_sentiment_pipeline,
    keyword_topn,
    make_card_container,
    normalize_types,
    read_csv_safely,
    run_model_sentiment_full,
    score_to_sentiment,
    standardize_columns,
)

# ──────────────────────────────────────────────
# 페이지 설정 (최상단에서 1회만 호출)
# ──────────────────────────────────────────────
st.set_page_config(page_title="리뷰 수집 & 분석", layout="wide")

st.title("Google Play 리뷰 수집 & 분석")

tab1, tab2 = st.tabs(["📥 Tab 1: Review Crawler", "📊 Tab 2: Review Analysis"])


# ──────────────────────────────────────────────
# OpenAI 헬퍼
# ──────────────────────────────────────────────

def get_openai_client() -> Optional[OpenAI]:
    api_key = None
    try:
        api_key = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        api_key = None
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def get_selected_openai_model() -> str:
    choice = st.session_state.get("openai_model_choice", "gpt-4.1-nano")
    if choice == "직접 입력":
        return (st.session_state.get("openai_model_custom") or "gpt-4.1-nano").strip() or "gpt-4.1-nano"
    return choice


@st.cache_data(show_spinner=False)
def cached_auto_insight(payload_json: str, model: str, temperature: float) -> str:
    client = get_openai_client()
    if client is None:
        return ""
    prompt = textwrap.dedent("""
        당신은 앱 리뷰 데이터 분석가입니다.
        아래 JSON에는 (1) 집계 요약(summary)과 (2) 리뷰 raw 발췌(samples)가 들어있습니다.

        요구사항:
        - 반드시 제공된 JSON에 근거해 한국어로 답하세요.
        - 숫자/추세/분포 같은 근거를 함께 적으세요.
        - 데이터로 직접 확인 불가한 내용은 '추정'이라고 명시하세요.
        - 6~8개의 불릿으로 간결하게 작성하세요.

        출력 형식:
        - 불릿만 출력

        JSON:
    """).strip()
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": "근거 기반으로 간결하게 답하는 분석가."},
            {"role": "user", "content": prompt + "\n" + payload_json},
        ],
        temperature=temperature,
        max_output_tokens=500,
    )
    return (response.output_text or "").strip()


@st.cache_data(show_spinner=False)
def cached_chat_reply(
    model: str,
    temperature: float,
    context_json: str,
    messages: list,
) -> str:
    client = get_openai_client()
    if client is None:
        return ""
    system = textwrap.dedent("""
        당신은 앱 리뷰 데이터 분석 Q&A 어시스턴트입니다.
        규칙:
        - 반드시 CONTEXT_JSON에 근거해서 답하세요.
        - 확실하지 않으면 가능한 확인 질문을 먼저 하세요.
        - 숫자/추세는 가능한 범위에서 구체적으로 말하되, 제공된 데이터 범위를 넘어 추측하지 마세요.
        - 답변은 8~12문장 이내로 간결하게 작성하세요.
    """).strip()
    input_messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "CONTEXT_JSON:\n" + context_json},
    ]
    for m in messages[-10:]:
        input_messages.append({"role": m["role"], "content": m["content"]})
    response = client.responses.create(
        model=model,
        input=input_messages,
        temperature=temperature,
        max_output_tokens=500,
    )
    return (response.output_text or "").strip()


# ══════════════════════════════════════════════
# Tab 1: Review Crawler
# ══════════════════════════════════════════════

with tab1:
    st.header("Google Play 앱 리뷰 수집기")
    st.write("앱을 검색해 리뷰를 수집하고, 분석 탭으로 바로 보낼 수 있습니다.")
    st.markdown("---")

    # ── 세션 상태 초기화 ──
    if "search_results" not in st.session_state:
        st.session_state["search_results"] = []
    if "selected_app_id" not in st.session_state:
        st.session_state["selected_app_id"] = ""
    if "crawler_df" not in st.session_state:
        st.session_state["crawler_df"] = pd.DataFrame()

    # ── 앱 검색 ──
    st.subheader("1. 앱 선택")
    st.caption("앱 이름으로 검색하거나, 앱 ID를 직접 입력하세요.")

    search_query = st.text_input("앱 이름 검색", placeholder="예: 카카오톡", key="t1_search_query")

    if st.button("플레이스토어에서 검색", key="t1_search_btn"):
        if not search_query.strip():
            st.warning("검색어를 입력해 주세요.")
        else:
            with st.spinner("검색 중..."):
                try:
                    apps = search_apps(search_query.strip(), max_results=10)
                    st.session_state["search_results"] = apps
                    if not apps:
                        st.info("검색 결과가 없습니다. 다른 키워드로 시도해 보세요.")
                except Exception as e:
                    st.error("앱 검색 중 오류가 발생했습니다.")
                    st.caption(str(e))

    apps = st.session_state.get("search_results", [])
    if apps:
        labels = []
        label_to_app_id: dict = {}
        for app in apps:
            title = app.get("title", "이름 없음")
            developer = app.get("developer", "")
            score = app.get("score", 0)
            app_id = app.get("appId", "")
            label = f"{title}  ({developer})  ★ {score}"
            labels.append(label)
            label_to_app_id[label] = app_id

        # 앱ID 조회 테이블을 세션에 저장 — 버튼 클릭 시점 재사용
        st.session_state["t1_label_to_app_id"] = label_to_app_id

        selected_label = st.radio("검색 결과에서 앱을 선택하세요", labels, key="t1_app_radio")
        if selected_label:
            resolved_id = label_to_app_id.get(selected_label, "")
            st.caption(f"선택된 앱 ID: {resolved_id}")

    manual_app_id = st.text_input(
        "앱 ID 직접 입력 (검색을 이용하지 않는 경우)",
        placeholder="예: com.kakao.talk",
        key="t1_manual_app_id",
    )

    # ── 수집 옵션 ──
    st.subheader("2. 수집 옵션")
    review_count = st.number_input(
        "가져올 리뷰 개수",
        min_value=1, max_value=2000, value=100, step=50,
        key="t1_review_count",
    )

    period_option = st.selectbox(
        "리뷰 기간",
        ["최근 1개월", "최근 3개월", "직접 설정"],
        index=1,
        key="t1_period",
    )

    t1_start_date, t1_end_date = None, None
    if period_option == "직접 설정":
        c1, c2 = st.columns(2)
        with c1:
            t1_start_date = st.date_input("시작 날짜", key="t1_start")
        with c2:
            t1_end_date = st.date_input("종료 날짜", key="t1_end")
        if t1_start_date and t1_end_date and t1_start_date > t1_end_date:
            st.warning("시작 날짜가 종료 날짜보다 늦을 수 없어요.")

    # ── 리뷰 수집 버튼 ──
    st.markdown("")
    if st.button("리뷰 수집", type="primary", key="t1_fetch_btn"):
        # 라디오 위젯의 현재 선택 라벨로 직접 앱ID 조회
        _radio_label = st.session_state.get("t1_app_radio")
        _lmap = st.session_state.get("t1_label_to_app_id", {})
        _radio_app_id = _lmap.get(_radio_label, "") if _radio_label else ""
        effective_app_id = (_radio_app_id or manual_app_id or "").strip()
        if not effective_app_id:
            st.warning("앱을 검색해서 선택하거나 앱 ID를 직접 입력해 주세요.")
        elif period_option == "직접 설정" and (not t1_start_date or not t1_end_date or t1_start_date > t1_end_date):
            st.warning("기간을 올바르게 선택해 주세요.")
        else:
            with st.spinner("리뷰를 수집 중입니다..."):
                try:
                    raw = fetch_reviews(effective_app_id, int(review_count))
                    raw = filter_reviews_by_period(raw, period_option, t1_start_date, t1_end_date, date_col="at")
                    if raw.empty:
                        st.info("조건에 맞는 리뷰가 없습니다. 기간이나 리뷰 수를 바꿔보세요.")
                        st.session_state["crawler_df"] = pd.DataFrame()
                    else:
                        st.session_state["crawler_df"] = raw
                        st.success(f"리뷰 {len(raw):,}개 수집 완료!")
                except Exception as e:
                    st.error("리뷰 수집 중 오류가 발생했습니다.")
                    st.caption(str(e))

    # ── 결과 확인 ──
    st.markdown("---")
    st.subheader("3. 결과 확인 및 저장")

    current_df = st.session_state.get("crawler_df")
    has_data = isinstance(current_df, pd.DataFrame) and not current_df.empty

    if has_data:
        st.info(f"현재 {len(current_df):,}개의 리뷰가 준비되어 있습니다.")

        # 미리보기
        with st.expander("리뷰 미리보기", expanded=True):
            display_df = current_df.rename(columns={
                "userName": "작성자",
                "content": "리뷰 내용",
                "score": "평점",
                "at": "작성일",
                "appVersion": "앱 버전",
            })
            st.dataframe(display_df, use_container_width=True)

        # CSV 다운로드
        csv_buffer = StringIO()
        current_df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
        st.download_button(
            label="CSV 파일로 저장",
            data=csv_buffer.getvalue().encode("utf-8-sig"),
            file_name="google_play_reviews.csv",
            mime="text/csv",
            key="t1_csv_download",
        )

        st.markdown("")

        # ── 분석 서비스로 보내기 ──
        if st.button("📊 분석 서비스로 보내기", type="secondary", key="t1_send_to_analysis"):
            st.session_state["analysis_df_from_crawler"] = current_df.copy()
            st.success("분석 탭으로 데이터를 전달했습니다. 'Tab 2: Review Analysis' 탭을 클릭하세요!")

    else:
        st.write("아직 수집된 리뷰가 없습니다. 위에서 앱을 선택하고 '리뷰 수집' 버튼을 눌러 주세요.")


# ══════════════════════════════════════════════
# Tab 2: Review Analysis
# ══════════════════════════════════════════════

with tab2:
    st.header("리뷰 분석 리포트")
    st.write("수집된 리뷰를 분석해 시계열, 키워드, 감성 분석과 AI 인사이트를 확인합니다.")
    st.markdown("---")

    # ── 데이터 입력 ──
    st.subheader("1. 데이터 준비")

    # 탭1에서 전달된 데이터 확인
    crawler_df = st.session_state.get("analysis_df_from_crawler")
    has_crawler_data = isinstance(crawler_df, pd.DataFrame) and not crawler_df.empty

    if has_crawler_data:
        st.success(f"Tab 1에서 전달된 데이터가 있습니다: {len(crawler_df):,}개 리뷰")
        use_crawler = st.checkbox("Tab 1 데이터 사용하기", value=True, key="t2_use_crawler")
    else:
        use_crawler = False
        st.info("Tab 1에서 리뷰를 수집한 뒤 '분석 서비스로 보내기'를 누르거나, 아래에서 CSV를 업로드하세요.")

    # CSV 업로드 (탭1 데이터가 없거나 사용하지 않을 경우)
    if not (has_crawler_data and use_crawler):
        uploaded_file = st.file_uploader("CSV 파일 업로드", type=["csv"], key="t2_csv_upload")
        if uploaded_file is not None:
            try:
                df_raw = read_csv_safely(uploaded_file)
                st.session_state["t2_df_raw"] = df_raw
                st.success(f"CSV 업로드 완료: {len(df_raw):,}개 행")
            except Exception as e:
                st.error("CSV 읽기 중 오류가 발생했습니다.")
                st.caption(str(e))
        df_raw = st.session_state.get("t2_df_raw")
    else:
        df_raw = crawler_df

    # ── 분석 진행 ──
    if isinstance(df_raw, pd.DataFrame) and not df_raw.empty:

        df_work, created_cols = standardize_columns(df_raw)
        df_work = normalize_types(df_work)
        df_fp = df_fingerprint(df_work)

        # 데이터 바뀌면 분석 상태 리셋
        if st.session_state.get("t2_analysis_df_fp") != df_fp:
            st.session_state["t2_analysis_ready"] = False
            st.session_state["t2_auto_insight"] = ""
            st.session_state["t2_chat_context_json"] = ""

        # 데이터 정보
        with make_card_container(st):
            st.subheader("2. 데이터 정보")
            st.metric("행 개수", f"{len(df_work):,}")
            st.write("컬럼:", list(df_work.columns))
            if created_cols:
                st.info("표준 컬럼 자동 생성: " + ", ".join(created_cols))
            st.dataframe(df_work.head(10), use_container_width=True)

        # 분석 설정
        with make_card_container(st):
            st.subheader("3. 분석 설정")
            freq_label = st.selectbox("시계열 단위", ["일", "주", "월"], index=1, key="t2_freq_label")
            freq = {"일": "D", "주": "W", "월": "MS"}[freq_label]

            st.subheader("OpenAI 설정")
            st.selectbox("모델 선택", ["gpt-4.1-nano", "직접 입력"], index=0, key="openai_model_choice")
            if st.session_state.get("openai_model_choice") == "직접 입력":
                st.text_input("모델명 직접 입력", value="gpt-4.1-nano", key="openai_model_custom")
            st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1, key="openai_temperature")

            if st.button("분석 시작", type="primary", key="t2_analyze_btn"):
                st.session_state["t2_analysis_ready"] = True
                st.session_state["t2_analysis_df_fp"] = df_fp
                st.session_state["t2_auto_insight"] = ""
                st.session_state["t2_chat_context_json"] = ""

        if st.session_state.get("t2_analysis_ready"):

            review_counts, avg_scores = bucket_timeseries(df_work, freq=freq)

            # ── AI 인사이트 ──
            with make_card_container(st):
                st.subheader("4. AI 인사이트")
                client = get_openai_client()
                if client is None:
                    st.info("OpenAI 기능을 사용하려면 Streamlit secrets에 OPENAI_API_KEY를 설정해 주세요.")
                else:
                    top_df = keyword_topn(df_work, n=20)
                    payload_json = build_llm_payload(
                        df=df_work,
                        review_counts=review_counts,
                        avg_scores=avg_scores,
                        top_keywords=top_df,
                        sample_recent_n=20,
                        sample_low_rating_n=20,
                    )
                    st.session_state["t2_chat_context_json"] = payload_json

                    if not st.session_state.get("t2_auto_insight"):
                        with st.spinner("AI가 인사이트를 생성 중입니다..."):
                            try:
                                insight = cached_auto_insight(
                                    payload_json,
                                    model=get_selected_openai_model(),
                                    temperature=float(st.session_state.get("openai_temperature", 0.2)),
                                )
                                st.session_state["t2_auto_insight"] = insight
                            except Exception as e:
                                st.error("OpenAI 호출 중 오류가 발생했습니다.")
                                st.caption(str(e))

                    if st.session_state.get("t2_auto_insight"):
                        st.write(st.session_state["t2_auto_insight"])
                    else:
                        st.info("인사이트를 생성하지 못했습니다.")

            # ── 시계열 요약 ──
            with make_card_container(st):
                st.subheader("5. 시계열 요약")
                k1, k2, k3 = st.columns(3)
                k1.metric("전체 리뷰 수", f"{len(df_work):,}")
                if "평점" in df_work.columns and df_work["평점"].notna().sum() > 0:
                    k2.metric("평균 평점", round(float(df_work["평점"].mean()), 2))
                else:
                    k2.metric("평균 평점", "-")
                if "작성일" in df_work.columns and df_work["작성일"].notna().sum() > 0:
                    k3.metric("기간", f"{df_work['작성일'].min().date()} ~ {df_work['작성일'].max().date()}")
                else:
                    k3.metric("기간", "-")

                c1, c2 = st.columns(2)
                with c1:
                    st.caption("리뷰 수 추이")
                    if len(review_counts) > 0:
                        st.line_chart(review_counts)
                    else:
                        st.info("유효한 작성일이 없어 시계열을 만들 수 없습니다.")
                with c2:
                    st.caption("평균 평점 추이")
                    if len(avg_scores) > 0 and avg_scores.notna().sum() > 0:
                        st.line_chart(avg_scores)
                    else:
                        st.info("유효한 평점/작성일이 없습니다.")

            # ── 업데이트 이력 ──
            with make_card_container(st):
                st.subheader("6. 업데이트 이력 (버전 기반 추정)")
                version_tl = build_version_timeline(df_work)
                if version_tl.empty:
                    st.info("리뷰에 앱버전 정보가 충분하지 않습니다.")
                else:
                    st.dataframe(version_tl, use_container_width=True, hide_index=True)

            # ── 키워드 ──
            with make_card_container(st):
                st.subheader("7. 키워드 Top 20")
                top_df = keyword_topn(df_work, n=20)
                if top_df.empty:
                    st.info("리뷰 텍스트가 부족해 키워드를 추출할 수 없습니다.")
                else:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.dataframe(top_df, use_container_width=True, hide_index=True)
                    with c2:
                        st.bar_chart(top_df.set_index("단어"))

            # ── 감성 분석 ──
            with make_card_container(st):
                st.subheader("8. 감성 분석")
                left, right = st.columns(2)

                with right:
                    st.caption("평점 기반 감성")
                    if "평점" in df_work.columns:
                        labels = pd.to_numeric(df_work["평점"], errors="coerce").apply(score_to_sentiment)
                        st.bar_chart(labels.value_counts())
                    else:
                        st.info("'평점' 컬럼이 없습니다.")

                with left:
                    st.caption("로컬 모델 기반 감성")
                    if "리뷰" not in df_work.columns:
                        st.info("'리뷰' 컬럼이 없습니다.")
                    else:
                        model_id = "nlptown/bert-base-multilingual-uncased-sentiment"
                        local_dir = os.path.join("app", "model", "nlptown-bert-multilingual-sentiment")
                        st.caption(f"모델 경로: {local_dir}  |  상태: " +
                            ("다운로드됨" if os.path.exists(os.path.join(local_dir, "config.json")) else "미다운로드"))

                        s_cache_key = f"sentiments::{df_fp}"
                        if s_cache_key in st.session_state:
                            sentiments = st.session_state[s_cache_key]
                        else:
                            try:
                                with st.spinner("감성 분석 모델을 준비 중입니다..."):
                                    clf = get_local_sentiment_pipeline(local_dir=local_dir, model_id=model_id)
                                with st.spinner("감성 분석 수행 중..."):
                                    sentiments = run_model_sentiment_full(df_work, clf=clf, batch_size=16, st=st)
                                st.session_state[s_cache_key] = sentiments
                            except Exception as e:
                                sentiments = []
                                st.error("감성 분석 중 오류가 발생했습니다.")
                                st.caption(str(e))

                        if sentiments:
                            st.bar_chart(pd.Series(sentiments).value_counts())
                        else:
                            st.info("분석할 텍스트가 없거나 모델 준비에 실패했습니다.")

            # ── AI Q&A ──
            with make_card_container(st):
                st.subheader("9. AI Q&A")
                client = get_openai_client()
                if client is None:
                    st.info("OpenAI 기능을 사용하려면 Streamlit secrets에 OPENAI_API_KEY를 설정해 주세요.")
                else:
                    if "t2_chat_messages" not in st.session_state:
                        st.session_state["t2_chat_messages"] = []

                    st.caption(f"현재 모델: {get_selected_openai_model()}")
                    if st.button("대화 초기화", key="t2_chat_clear"):
                        st.session_state["t2_chat_messages"] = []

                    for m in st.session_state["t2_chat_messages"]:
                        with st.chat_message(m["role"]):
                            st.write(m["content"])

                    user_text = st.chat_input("데이터에 대해 질문해 보세요", key="t2_chat_input")
                    if user_text:
                        st.session_state["t2_chat_messages"].append({"role": "user", "content": user_text})
                        with st.chat_message("user"):
                            st.write(user_text)

                        context_json = st.session_state.get("t2_chat_context_json")
                        if not context_json:
                            assistant_text = "먼저 위에서 '분석 시작'을 눌러 주세요."
                        else:
                            try:
                                assistant_text = cached_chat_reply(
                                    model=get_selected_openai_model(),
                                    temperature=float(st.session_state.get("openai_temperature", 0.2)),
                                    context_json=context_json,
                                    messages=st.session_state["t2_chat_messages"],
                                )
                                if not assistant_text:
                                    assistatext = "응답을 생성하지 못했습니다. 질문을 더 구체적으로 해주세요."
                            except Exception as e:
                                assistant_text = f"OpenAI 호출 중 오류: {e}"

                        st.session_state["t2_chat_messages"].append({"role": "assistant", "content": assistant_text})
                        with st.chat_message("assistant"):
                            st.write(assistant_text)

    else:
        st.info("데이터가 없습니다. Tab 1에서 리뷰를 수집하거nt_나 CSV를 업로드해 주세요.")
