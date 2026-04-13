"""
Google Play 앱 리뷰 수집 Streamlit 앱 (MVP)

실행 방법 (터미널에서 아래 명령어 실행):
	streamlit run app/review.py
"""

# 표준 라이브러리
from io import StringIO
from typing import Optional
import logging

# 외부 라이브러리
import pandas as pd
import streamlit as st
from google_play_scraper import reviews, search


# ============================
# 페이지 기본 설정
# ============================
st.set_page_config(
	page_title="Google Play 리뷰 수집기",
	layout="centered",
)

# 기본 로거 설정 (콘솔에 로그 출력)
logger = logging.getLogger(__name__)
if not logger.handlers:
	logging.basicConfig(level=logging.INFO)

# ============================
# 유틸 함수: 리뷰 수집
# ============================
def fetch_reviews(app_id: str, review_count: int) -> pd.DataFrame:
	"""Google Play에서 앱 리뷰를 수집해 DataFrame으로 반환하는 함수.

	app_id 예시: "com.kakao.talk"
	review_count: 가져올 리뷰 개수

	반환 컬럼(영문): userName, content, score, at, appVersion
	이 컬럼들은 이후 UI에서 한글 컬럼명으로 변환해 표시합니다.
	"""

	# google-play-scraper는 한 번에 최대 몇 개까지 가져올 수 있는지,
	# 네트워크 상황에 따라 실패할 수 있으므로 예외를 호출 측에서 처리합니다.
	result, _ = reviews(
		app_id,
		lang="ko",  # 한국어 리뷰
		country="kr",  # 한국 스토어
		count=review_count,
	)

	if not result:
		# 빈 결과인 경우엔 빈 DataFrame을 반환합니다.
		return pd.DataFrame(columns=["userName", "content", "score", "at", "appVersion"])

	# 결과를 DataFrame으로 정리
	data = []
	for r in result:
		data.append(
			{
				"userName": r.get("userName", ""),
				"content": r.get("content", ""),
				"score": r.get("score", None),
				"at": r.get("at", None),
				"appVersion": r.get("appVersion", ""),
			}
		)

	df = pd.DataFrame(data)
	return df


def filter_reviews_by_period(
	df: pd.DataFrame,
	period_option: str,
	start_date=None,
	end_date=None,
) -> pd.DataFrame:
	"""리뷰 DataFrame을 기간 옵션에 따라 필터링하는 함수."""

	if df.empty or "at" not in df.columns:
		return df

	result_df = df.copy()
	result_df["at"] = pd.to_datetime(result_df["at"])

	now = pd.Timestamp.now()

	if period_option == "최근 1개월":
		cutoff = now - pd.DateOffset(months=1)
		mask = result_df["at"] >= cutoff
	elif period_option == "최근 3개월":
		cutoff = now - pd.DateOffset(months=3)
		mask = result_df["at"] >= cutoff
	elif period_option == "직접 설정" and start_date and end_date:
		start_ts = pd.to_datetime(start_date)
		end_ts = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
		mask = (result_df["at"] >= start_ts) & (result_df["at"] <= end_ts)
	else:
		# 옵션이 인식되지 않으면 필터링하지 않습니다.
		return result_df

	return result_df[mask].reset_index(drop=True)


def search_apps(query: str, max_results: int = 10):
	"""앱 이름으로 Google Play를 검색하는 유틸 함수."""

	if not query.strip():
		return []

	# 설치된 google-play-scraper 버전에 따라 검색 함수의 인자가 다를 수 있어
	# 여기서는 기본 검색 결과를 모두 가져온 뒤, 상위 max_results개만 사용합니다.
	apps = search(
		query,
		lang="ko",
		country="kr",
	)
	return apps[:max_results]


def get_reviews_df_from_session() -> Optional[pd.DataFrame]:
	"""세션 상태에 저장된 리뷰 DataFrame을 안전하게 가져오는 함수."""

	df = st.session_state.get("reviews_df")
	if isinstance(df, pd.DataFrame) and not df.empty:
		return df
	return None


# ============================
# 메인 UI 레이아웃 구성
# ============================
def main() -> None:
	"""Streamlit 앱 메인 함수."""

	# ---- 세션 상태 기본값 설정 ----
	if "reviews_df" not in st.session_state:
		st.session_state["reviews_df"] = pd.DataFrame()
	if "search_results" not in st.session_state:
		st.session_state["search_results"] = []
	if "selected_app_id" not in st.session_state:
		st.session_state["selected_app_id"] = ""

	# ---- 상단 헤더 & 설명 ----
	st.title("Google Play 앱 리뷰 수집기")
	st.write(
		"원하는 Google Play 앱의 리뷰를 간단히 불러와 바로 보고, "
		"CSV 파일로 저장할 수 있는 작은 도구입니다."
	)

	st.markdown("---")

	# ---- 입력 영역 ----
	st.subheader("1. 앱 정보 입력")

	# ---- 앱 검색 영역 ----
	st.markdown("**앱 이름으로 검색해서 앱 ID를 선택할 수 있어요.**")

	search_query = st.text_input(
		"앱 이름 검색",
		value="",
		placeholder="예: 카카오톡",
		key="search_query",
	)

	search_clicked = st.button("플레이스토어에서 검색", key="search_button")

	if search_clicked:
		if not search_query.strip():
			st.warning("검색어를 입력해 주세요.")
		else:
			try:
				apps = search_apps(search_query.strip())
				st.session_state["search_results"] = apps
				if not apps:
					st.info("검색 결과가 없습니다. 다른 키워드로 다시 시도해 보세요.")
			except Exception as e:
				# 디버깅을 위해 콘솔에 상세 오류 로그를 남깁니다.
				logger.exception("앱 검색 중 예외 발생: %s", e)
				st.error("앱을 검색하는 중 문제가 발생했어요. 잠시 후 다시 시도해 주세요.")

	# 검색 결과 표시 및 앱 선택
	apps = st.session_state.get("search_results", [])
	if apps:
		option_labels = []
		label_to_app_id = {}
		for app in apps:
			title = app.get("title", "이름 없음")
			developer = app.get("developer", "")
			score = app.get("score", 0)
			app_id_value = app.get("appId", "")
			label = f"{title} ({developer}) ★ {score}"
			option_labels.append(label)
			label_to_app_id[label] = app_id_value

		selected_label = st.radio(
			"검색 결과에서 사용할 앱을 선택해 주세요.",
			option_labels,
			key="app_select",
		)

		if selected_label:
			selected_app_id = label_to_app_id.get(selected_label, "")
			if selected_app_id:
				st.session_state["selected_app_id"] = selected_app_id
				st.caption(f"선택된 앱 ID: {selected_app_id}")

	# 앱 ID 텍스트 입력 (placeholder 포함)
	app_id = st.text_input(
		"Google Play 앱 ID",
		value="",
		placeholder="예: com.kakao.talk",
		help="검색에서 앱을 선택하지 않은 경우, 직접 앱 ID를 입력해 주세요.",
	)

	# 리뷰 개수 숫자 입력 (기본값 50)
	review_count = st.number_input(
		"가져올 리뷰 개수",
		min_value=1,
		max_value=2000,
		value=50,
		step=10,
		help="너무 큰 숫자를 선택하면 불러오는 데 시간이 오래 걸릴 수 있어요.",
	)

	# 리뷰 기간 선택
	period_option = st.selectbox(
		"리뷰 기간",
		["최근 1개월", "최근 3개월", "직접 설정"],
		index=0,
		help="리뷰를 어느 기간 기준으로 볼지 선택해 주세요.",
	)

	start_date = None
	end_date = None
	if period_option == "직접 설정":
		col_start, col_end = st.columns(2)
		with col_start:
			start_date = st.date_input("시작 날짜")
		with col_end:
			end_date = st.date_input("종료 날짜")

		if start_date and end_date and start_date > end_date:
			st.warning("시작 날짜가 종료 날짜보다 늦을 수 없어요. 날짜를 다시 선택해 주세요.")

	st.markdown("\n")

	# ---- 리뷰 불러오기 버튼 ----
	load_button_clicked = st.button("리뷰 불러오기")

	# ---- 리뷰 불러오기 로직 ----
	if load_button_clicked:
		# 선택된 앱 ID(검색 결과)가 있다면 우선 사용하고, 없으면 수동 입력값 사용
		effective_app_id = st.session_state.get("selected_app_id") or app_id.strip()

		# 기간 유효성 검증 (커스텀 선택 시)
		if period_option == "직접 설정" and (
			not start_date or not end_date or start_date > end_date
		):
			st.warning("커스텀 기간을 올바르게 선택해 주세요.")
		# 앱 ID 검증
		elif not effective_app_id:
			st.warning("앱을 검색해서 선택하거나, 앱 ID를 직접 입력해 주세요. 예: com.kakao.talk")
		else:
			with st.spinner("리뷰를 가져오는 중이에요. 잠시만 기다려 주세요..."):
				try:
					df = fetch_reviews(effective_app_id, int(review_count))
					filtered_df = filter_reviews_by_period(df, period_option, start_date, end_date)

					if filtered_df.empty:
						st.info(
							"선택한 기간과 조건에서 볼 수 있는 리뷰가 없어요. "
							"기간이나 리뷰 개수를 바꿔 다시 시도해 주세요."
						)
						# 이전에 저장된 리뷰가 있다면 제거
						st.session_state["reviews_df"] = pd.DataFrame()
					else:
						# 세션에 저장
						st.session_state["reviews_df"] = filtered_df
						st.success(f"총 {len(filtered_df)}개의 리뷰를 불러왔어요.")
				except Exception as e:
					# 디버깅을 위해 콘솔에 상세 오류 로그를 남깁니다.
					logger.exception("리뷰 수집 중 예외 발생 (app_id=%s): %s", effective_app_id, e)
					st.error(
						"리뷰를 불러오는 동안 문제가 발생했어요. "
						"앱 ID를 다시 한번 확인해 보시고, 잠시 후 다시 시도해 주세요."
					)

	# 구분선
	st.markdown("---")

	# ============================
	# 결과 영역: 바로보기 & CSV 다운로드
	# (리뷰를 성공적으로 불러온 이후에만 노출)
	# ============================
	st.subheader("2. 결과 확인 및 저장")

	current_df = get_reviews_df_from_session()

	if current_df is not None:
		# 요약 문구
		st.info(f"현재 {len(current_df)}개의 리뷰가 준비되어 있어요.")

		# 버튼을 가로로 배치 (모바일에서도 무난하게 보이도록 심플한 레이아웃)
		col1, col2 = st.columns(2)

		with col1:
			show_table = st.button("바로보기")

		with col2:
			download_csv = st.button("CSV 다운로드")

		# ---- 바로보기: 테이블 형태로 리뷰 표시 ----
		if show_table:
			st.markdown("### 리뷰 테이블")

			# 컬럼명을 한글로 보기 좋게 변경한 복사본 생성
			display_df = current_df.copy()
			display_df = display_df.rename(
				columns={
					"userName": "작성자명",
					"content": "리뷰 내용",
					"score": "평점",
					"at": "작성일",
					"appVersion": "앱 버전",
				}
			)

			st.dataframe(display_df, use_container_width=True)

		# ---- CSV 다운로드 ----
		if download_csv:
			# DataFrame을 CSV로 직렬화 (UTF-8 with BOM)
			csv_buffer = StringIO()
			current_df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
			csv_data = csv_buffer.getvalue().encode("utf-8-sig")

			st.download_button(
				label="CSV 파일로 저장하기",
				data=csv_data,
				file_name="google_play_reviews.csv",
				mime="text/csv",
			)
	else:
		st.write("아직 불러온 리뷰가 없어요. 위에서 앱 ID와 리뷰 개수를 입력한 뒤, '리뷰 불러오기' 버튼을 눌러 주세요.")


if __name__ == "__main__":
	main()
