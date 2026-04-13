import os
import textwrap
from typing import Optional

import pandas as pd
import streamlit as st

from openai import OpenAI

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
from lib_playstore import (
    fetch_app_metadata,
    fetch_reviews,
    filter_reviews_by_period,
    search_apps,
)


st.set_page_config(page_title="통합 분석 리포트 + AI", layout="wide")


# =============================
# OpenAI helpers
# =============================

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
    """UI에서 선택된 OpenAI 모델명을 반환합니다."""

    choice = st.session_state.get("openai_model_choice", "gpt-5.4-nano")
    if choice == "직접 입력":
        return (st.session_state.get("openai_model_custom") or "gpt-5.4-nano").strip() or "gpt-5.4-nano"
    return choice


@st.cache_data(show_spinner=False)
def cached_auto_insight(
    payload_json: str,
    model: str,
    temperature: float,
) -> str:
    client = get_openai_client()
    if client is None:
        return ""

    prompt = textwrap.dedent(
        """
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
        """
    ).strip()

    # 토큰 절약: payload_json 자체가 compact json(separators)로 들어옴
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
    messages: list[dict[str, str]],
) -> str:
    client = get_openai_client()
    if client is None:
        return ""

    system = textwrap.dedent(
        """
        당신은 앱 리뷰 데이터 분석 Q&A 어시스턴트입니다.
        규칙:
        - 반드시 CONTEXT_JSON에 근거해서 답하세요.
        - 확실하지 않으면 가능한 확인 질문을 먼저 하세요.
        - 숫자/추세는 가능한 범위에서 구체적으로 말하되, 제공된 데이터 범위를 넘어 추측하지 마세요.
        - 답변은 8~12문장 이내로 간결하게 작성하세요.
        """
    ).strip()

    # 토큰 절약: context는 compact json 1회, 이후 메시지는 짧게 유지
    input_messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": "CONTEXT_JSON:\n" + context_json},
    ]

    # 최근 대화만 포함(토큰 절약)
    for m in messages[-10:]:
        input_messages.append({"role": m["role"], "content": m["content"]})

    response = client.responses.create(
        model=model,
        input=input_messages,
        temperature=temperature,
        max_output_tokens=500,
    )

    return (response.output_text or "").strip()


# =============================
# Sidebar controls
# =============================

st.title("통합 리뷰 분석 리포트")
st.caption("Google Play에서 앱을 선택해 리뷰를 수집하고, 시계열/업데이트/감성 분석과 AI Q&A를 확인합니다.")

left_col, right_col = st.columns([3, 1], gap="large")


# =============================
# Left: Data source + Report
# =============================

with left_col:
    data_card = make_card_container(st)
    with data_card:
        st.header("1. 데이터 준비")

        tabs = st.tabs(["Google Play에서 수집", "CSV 업로드(옵션)"])

        # ---------- Tab A: Play Store ----------
        with tabs[0]:
            st.subheader("앱 선택 및 리뷰 수집")

            if "search_results" not in st.session_state:
                st.session_state["search_results"] = []
            if "selected_app_id" not in st.session_state:
                st.session_state["selected_app_id"] = ""
            if "app_meta" not in st.session_state:
                st.session_state["app_meta"] = None

            q = st.text_input("앱 이름 검색", placeholder="예: 카카오톡")
            search_clicked = st.button("플레이스토어에서 검색", width="stretch")

            if search_clicked:
                try:
                    st.session_state["search_results"] = search_apps(q, max_results=10)
                    if not st.session_state["search_results"]:
                        st.info("검색 결과가 없습니다. 다른 키워드로 다시 시도해 보세요.")
                except Exception as e:
                    st.error("앱 검색 중 오류가 발생했습니다.")
                    st.caption(str(e))

            apps = st.session_state.get("search_results", [])
            label_to_app_id: dict[str, str] = {}
            if apps:
                labels = []
                for app in apps:
                    title = app.get("title", "이름 없음")
                    developer = app.get("developer", "")
                    score = app.get("score", 0)
                    app_id = app.get("appId", "")
                    label = f"{title} ({developer}) ★ {score}"
                    labels.append(label)
                    label_to_app_id[label] = app_id

                selected = st.radio("검색 결과", labels, key="app_select_label")
                selected_app_id = label_to_app_id.get(selected, "")
                st.session_state["selected_app_id"] = selected_app_id

                if selected_app_id:
                    st.caption(f"선택된 앱 ID: {selected_app_id}")

                    # UX: 선택된 앱 ID를 입력칸에도 채워넣어(가시성/재실행 안정성) 사용자가 따로 입력할 필요 없게 함
                    if not st.session_state.get("manual_app_id"):
                        st.session_state["manual_app_id"] = selected_app_id

            manual_app_id = st.text_input(
                "Google Play 앱 ID(직접 입력)",
                placeholder="예: com.kakao.talk",
                help="검색에서 앱을 선택하지 않았다면 직접 입력해 주세요.",
                key="manual_app_id",
            )

            effective_app_id_preview = (st.session_state.get("selected_app_id") or manual_app_id or "").strip()
            if effective_app_id_preview:
                st.caption(f"현재 사용할 앱 ID: {effective_app_id_preview}")

            review_count = st.number_input(
                "가져올 리뷰 개수",
                min_value=1,
                max_value=2000,
                value=200,
                step=50,
            )

            period_option = st.selectbox("리뷰 기간", ["최근 1개월", "최근 3개월", "직접 설정"], index=1)
            start_date = None
            end_date = None
            if period_option == "직접 설정":
                c1, c2 = st.columns(2)
                with c1:
                    start_date = st.date_input("시작 날짜")
                with c2:
                    end_date = st.date_input("종료 날짜")
                if start_date and end_date and start_date > end_date:
                    st.warning("시작 날짜가 종료 날짜보다 늦을 수 없어요.")

            load_clicked = st.button("리뷰 수집", type="primary", width="stretch")

            if load_clicked:
                effective_app_id = (st.session_state.get("selected_app_id") or manual_app_id or "").strip()
                if not effective_app_id:
                    st.warning("앱을 선택하거나 앱 ID를 입력해 주세요.")
                elif period_option == "직접 설정" and (not start_date or not end_date or start_date > end_date):
                    st.warning("직접 설정 기간을 올바르게 선택해 주세요.")
                else:
                    with st.spinner("리뷰를 수집 중입니다..."):
                        try:
                            raw = fetch_reviews(effective_app_id, int(review_count))
                            raw = filter_reviews_by_period(raw, period_option, start_date, end_date, date_col="at")
                            if raw.empty:
                                st.info("조건에 맞는 리뷰가 없습니다. 기간/리뷰 수를 바꿔보세요.")
                                st.session_state["df_raw"] = pd.DataFrame()
                                st.session_state["app_meta"] = None
                            else:
                                st.session_state["df_raw"] = raw
                                st.success(f"리뷰 {len(raw):,}개 수집 완료")

                                # 공식 메타데이터(업데이트/버전/릴리즈노트) 시도
                                st.session_state["app_meta"] = fetch_app_metadata(effective_app_id)
                        except Exception as e:
                            st.error("리뷰 수집 중 오류가 발생했습니다.")
                            st.caption(str(e))

        # ---------- Tab B: CSV upload ----------
        with tabs[1]:
            st.subheader("CSV 업로드")
            uploaded_file = st.file_uploader("CSV 파일을 업로드하세요", type=["csv"], key="csv_uploader")
            if uploaded_file is not None:
                try:
                    raw = read_csv_safely(uploaded_file)
                    st.session_state["df_raw"] = raw
                    st.session_state["app_meta"] = None
                    st.success("업로드 성공")
                except Exception as e:
                    st.error("CSV 읽기 중 오류가 발생했습니다.")
                    st.caption(str(e))

    # =============================
    # Standardize + preview
    # =============================
    df_raw = st.session_state.get("df_raw")

    if isinstance(df_raw, pd.DataFrame) and not df_raw.empty:
        df_work, created_cols = standardize_columns(df_raw)
        df_work = normalize_types(df_work)

        if "analysis_ready" not in st.session_state:
            st.session_state["analysis_ready"] = False

        # fingerprint는 데이터가 바뀔 때마다 갱신(세션 캐시 키)
        df_fp = df_fingerprint(df_work)
        st.session_state["df_fp"] = df_fp

        # 데이터가 바뀌었는데 이전 분석 상태가 남아있는 경우 자동 리셋
        prev_analyzed_fp = st.session_state.get("analysis_df_fp")
        if st.session_state.get("analysis_ready") and prev_analyzed_fp and prev_analyzed_fp != df_fp:
            st.session_state["analysis_ready"] = False
            st.session_state["chat_context_json"] = ""
            st.session_state["auto_insight"] = ""

        info_card = make_card_container(st)
        with info_card:
            st.header("2. 파일/데이터 정보")
            st.metric("행 개수", f"{len(df_work):,}")
            st.write("컬럼:")
            st.write(list(df_work.columns))
            if created_cols:
                st.info("표준 컬럼 자동 생성: " + ", ".join(created_cols))

        preview_card = make_card_container(st)
        with preview_card:
            st.subheader("데이터 미리보기")
            st.dataframe(df_work.head(10), width="stretch")

        controls_card = make_card_container(st)
        with controls_card:
            st.header("3. 분석 설정")

            freq_label = st.selectbox("시계열 단위", ["일", "주", "월"], index=1, key="freq_label")
            st.session_state["freq"] = {"일": "D", "주": "W", "월": "MS"}[freq_label]

            # OpenAI 모델 선택(챗/자동 인사이트 공용)
            st.subheader("OpenAI 설정")
            model_options = ["gpt-5.4-nano", "직접 입력"]
            st.selectbox("모델 선택", model_options, index=0, key="openai_model_choice")
            if st.session_state.get("openai_model_choice") == "직접 입력":
                st.text_input("모델명", value="gpt-5.4-nano", key="openai_model_custom")

            st.slider("temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1, key="openai_temperature")

            analyze_clicked = st.button("분석 시작", type="primary", width="stretch")
            if analyze_clicked:
                st.session_state["analysis_ready"] = True
                st.session_state["analysis_df_fp"] = df_fp
                st.session_state["chat_context_json"] = ""  # 새 분석 시작 시 재생성
                st.session_state["auto_insight"] = ""

        if st.session_state.get("analysis_ready"):
            freq = st.session_state.get("freq", "W")

            # --------- AI Insight (Top) ---------
            ai_card = make_card_container(st)
            with ai_card:
                st.header("4. AI 인사이트")
                client = get_openai_client()
                if client is None:
                    st.info("OpenAI 기능을 사용하려면 Streamlit secrets에 OPENAI_API_KEY를 설정해 주세요.")
                else:
                    review_counts, avg_scores = bucket_timeseries(df_work, freq=freq)
                    top_df = keyword_topn(df_work, n=20)
                    app_meta = st.session_state.get("app_meta")

                    # 모델 감성 결과가 이미 있으면 요약에 포함(없으면 빈 dict)
                    model_sent_counts = None
                    s_cache_key = f"sentiments::{df_fp}"
                    if s_cache_key in st.session_state and st.session_state[s_cache_key]:
                        model_sent_counts = dict(pd.Series(st.session_state[s_cache_key]).value_counts())

                    payload_json = build_llm_payload(
                        df=df_work,
                        review_counts=review_counts,
                        avg_scores=avg_scores,
                        model_sentiment_counts=model_sent_counts,
                        app_meta=app_meta,
                        top_keywords=top_df,
                        sample_recent_n=20,
                        sample_low_rating_n=20,
                    )
                    st.session_state["chat_context_json"] = payload_json

                    # 이미 생성된 인사이트가 있으면 재호출하지 않음
                    if not st.session_state.get("auto_insight"):
                        with st.spinner("AI가 인사이트를 생성 중입니다..."):
                            try:
                                model_name = get_selected_openai_model()
                                temperature = float(st.session_state.get("openai_temperature", 0.2))
                                insight = cached_auto_insight(payload_json, model=model_name, temperature=temperature)
                                st.session_state["auto_insight"] = insight
                            except Exception as e:
                                st.error("OpenAI 호출 중 오류가 발생했습니다.")
                                st.caption(str(e))

                    if st.session_state.get("auto_insight"):
                        st.write(st.session_state["auto_insight"])
                    else:
                        st.info("인사이트를 생성하지 못했습니다.")

            # --------- Overview + timeseries ---------
            overview_card = make_card_container(st)
            with overview_card:
                st.header("5. 시계열 요약")

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("전체 리뷰 수", f"{len(df_work):,}")

                if "평점" in df_work.columns and df_work["평점"].notna().sum() > 0:
                    k2.metric("평균 평점", round(float(df_work["평점"].mean()), 2))
                else:
                    k2.metric("평균 평점", "-")

                period = "-"
                if "작성일" in df_work.columns and df_work["작성일"].notna().sum() > 0:
                    period = f"{df_work['작성일'].min().date()} ~ {df_work['작성일'].max().date()}"
                k3.metric("기간", period)

                app_meta = st.session_state.get("app_meta")
                latest_updated = app_meta.get("updated") if isinstance(app_meta, dict) and app_meta else None
                latest_version = app_meta.get("version") if isinstance(app_meta, dict) and app_meta else None
                k4.metric("최신 버전/업데이트", f"{latest_version or '-'} / {latest_updated or '-'}")

                review_counts, avg_scores = bucket_timeseries(df_work, freq=freq)
                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("리뷰 수 추이")
                    if len(review_counts) > 0:
                        st.line_chart(review_counts)
                    else:
                        st.info("유효한 작성일이 없어 시계열을 만들 수 없습니다.")

                with c2:
                    st.subheader("평균 평점 추이")
                    if len(avg_scores) > 0 and avg_scores.notna().sum() > 0:
                        st.line_chart(avg_scores)
                    else:
                        st.info("유효한 평점/작성일이 없어 평점 추이를 만들 수 없습니다.")

            # --------- Update history ---------
            update_card = make_card_container(st)
            with update_card:
                st.header("6. 업데이트 이력")

                app_meta = st.session_state.get("app_meta")
                if isinstance(app_meta, dict) and app_meta:
                    st.subheader("공식(Play Store 메타데이터)")
                    st.write(
                        {
                            "title": app_meta.get("title"),
                            "developer": app_meta.get("developer"),
                            "updated": app_meta.get("updated"),
                            "version": app_meta.get("version"),
                            "installs": app_meta.get("installs"),
                            "score": app_meta.get("score"),
                            "ratings": app_meta.get("ratings"),
                        }
                    )
                    if app_meta.get("recentChanges"):
                        st.caption("recentChanges")
                        st.write(app_meta.get("recentChanges"))
                else:
                    st.info("현재 환경의 google_play_scraper에서 공식 업데이트 정보(app 메타데이터)를 가져오지 못했습니다.")

                st.subheader("추정(리뷰의 앱버전 기반)")
                version_tl = build_version_timeline(df_work)
                if version_tl.empty:
                    st.info("리뷰에 앱버전(appVersion) 정보가 충분하지 않아 추정 타임라인을 만들 수 없습니다.")
                else:
                    st.dataframe(version_tl, width="stretch", hide_index=True)
                    intro_counts = version_tl.groupby(version_tl["최초등장일"].dt.date).size().sort_index()
                    if len(intro_counts) > 1:
                        st.caption("버전 최초 등장(추정) 이벤트")
                        st.line_chart(intro_counts)

            # --------- Keywords ---------
            keyword_card = make_card_container(st)
            with keyword_card:
                st.header("7. 키워드")
                top_df = keyword_topn(df_work, n=20)
                if top_df.empty:
                    st.info("리뷰 텍스트가 부족해 키워드를 추출할 수 없습니다.")
                else:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.dataframe(top_df, width="stretch", hide_index=True)
                    with c2:
                        st.bar_chart(top_df.set_index("단어"))

            # --------- Sentiment ---------
            sentiment_card = make_card_container(st)
            with sentiment_card:
                st.header("8. 감성 분석")
                st.caption("로컬 모델 기반 감성은 전체 리뷰를 사용합니다.")

                left, right = st.columns(2)

                with right:
                    st.subheader("평점 기반 감성(보조)")
                    if "평점" not in df_work.columns:
                        st.info("'평점' 컬럼이 없어 점수 기반 감성은 건너뜁니다.")
                    else:
                        s = pd.to_numeric(df_work["평점"], errors="coerce")
                        labels = s.apply(score_to_sentiment)
                        st.bar_chart(labels.value_counts())

                with left:
                    st.subheader("로컬 모델 기반 감성(전체 리뷰)")
                    if "리뷰" not in df_work.columns:
                        st.info("'리뷰' 컬럼이 없어 모델 기반 감성은 건너뜁니다.")
                    else:
                        model_id = "nlptown/bert-base-multilingual-uncased-sentiment"
                        local_dir = os.path.join("app", "model", "nlptown-bert-multilingual-sentiment")

                        st.caption(f"로컬 모델 경로: {local_dir}")
                        st.caption(
                            "모델 상태: "
                            + ("다운로드됨" if os.path.exists(os.path.join(local_dir, "config.json")) else "미다운로드(최초 1회 다운로드 필요)")
                        )

                        s_cache_key = f"sentiments::{df_fp}"
                        if s_cache_key in st.session_state:
                            sentiments = st.session_state[s_cache_key]
                        else:
                            try:
                                with st.spinner("감정 분석 모델을 준비 중입니다..."):
                                    clf = get_local_sentiment_pipeline(local_dir=local_dir, model_id=model_id)

                                with st.spinner("전체 리뷰에 대해 감성 분석을 수행 중입니다..."):
                                    sentiments = run_model_sentiment_full(df_work, clf=clf, batch_size=16, st=st)
                                st.session_state[s_cache_key] = sentiments
                            except Exception as e:
                                sentiments = []
                                st.error("모델 기반 감성 분석 중 오류가 발생했습니다.")
                                st.caption(str(e))
                                st.info("최초 실행에서는 인터넷이 필요할 수 있습니다. 모델 다운로드 후에는 로컬에서 동작합니다.")

                        if sentiments:
                            counts = pd.Series(sentiments).value_counts()
                            st.bar_chart(counts)
                        else:
                            st.info("분석할 텍스트가 없거나, 모델 준비에 실패했습니다.")

    else:
        st.info("먼저 Google Play에서 리뷰를 수집하거나 CSV를 업로드해 주세요.")


# =============================
# Right: Chat
# =============================

with right_col:
    chat_card = make_card_container(st)
    with chat_card:
        st.header("AI Q&A")

        client = get_openai_client()
        if client is None:
            st.info("OpenAI 기능을 사용하려면 Streamlit secrets에 OPENAI_API_KEY를 설정해 주세요.")
        else:
            if "chat_messages" not in st.session_state:
                st.session_state["chat_messages"] = []

            st.caption(f"현재 모델: {get_selected_openai_model()}")

            if st.button("대화 초기화", width="stretch"):
                st.session_state["chat_messages"] = []

            # 화면에 메시지 렌더
            for m in st.session_state["chat_messages"]:
                with st.chat_message(m["role"]):
                    st.write(m["content"])

            # 사용자 입력
            user_text = st.chat_input("데이터에 대해 질문해 보세요")
            if user_text:
                st.session_state["chat_messages"].append({"role": "user", "content": user_text})
                with st.chat_message("user"):
                    st.write(user_text)

                context_json = st.session_state.get("chat_context_json")
                if not context_json:
                    assistant_text = "먼저 좌측에서 '분석 시작'을 눌러 AI 인사이트/컨텍스트를 생성해 주세요."
                else:
                    try:
                        model_name = get_selected_openai_model()
                        assistant_text = cached_chat_reply(
                            model=model_name,
                            temperature=float(st.session_state.get("openai_temperature", 0.2)),
                            context_json=context_json,
                            messages=st.session_state["chat_messages"],
                        )
                        if not assistant_text:
                            assistant_text = "응답을 생성하지 못했습니다. 질문을 더 구체적으로 해주세요."
                    except Exception as e:
                        assistant_text = f"OpenAI 호출 중 오류: {e}"

                st.session_state["chat_messages"].append({"role": "assistant", "content": assistant_text})
                with st.chat_message("assistant"):
                    st.write(assistant_text)
