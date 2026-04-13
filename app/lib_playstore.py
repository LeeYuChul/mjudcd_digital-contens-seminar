from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional
from urllib.parse import quote, urlparse, parse_qs

import pandas as pd

logger = logging.getLogger(__name__)

# Play Store 앱 상세페이지 URL 패턴: details?id=com.xxx.yyy
_DETAILS_URL_RE = re.compile(r"details\?id=([\w.]+)")


def _extract_app_ids_from_raw(query: str, lang: str, country: str) -> dict[str, str]:
    """google_play_scraper 내부 raw 응답에서 패키지명(appId)을 직접 추출합니다.

    현재 버전의 google_play_scraper는 search() 결과의 appId 파싱 경로가
    Play Store HTML 구조 변경으로 인해 None을 반환합니다.
    이 함수는 raw JSON에서 'details?id=패키지명' 패턴을 스캔해 패키지명을 수집합니다.

    Returns: {패키지명: 패키지명} 형태의 dict (index 순서 보존용)
    """
    try:
        from google_play_scraper.utils.request import get
        from google_play_scraper.constants.request import Formats
        from google_play_scraper.constants.regex import Regex

        url = Formats.Searchresults.build(query=quote(query), lang=lang, country=country)
        dom = get(url)
        matches = Regex.SCRIPT.findall(dom)

        dataset: dict = {}
        for match in matches:
            key_match = Regex.KEY.findall(match)
            value_match = Regex.VALUE.findall(match)
            if key_match and value_match:
                dataset[key_match[0]] = json.loads(value_match[0])

        raw_json = json.dumps(dataset.get("ds:4", []))
        # 중복 제거하면서 등장 순서 유지
        found: dict[str, str] = {}
        for m in _DETAILS_URL_RE.finditer(raw_json):
            pkg = m.group(1)
            if pkg not in found:
                found[pkg] = pkg
        return found
    except Exception as e:
        logger.warning("raw appId 추출 실패: %s", e)
        return {}


def search_apps(query: str, max_results: int = 10, lang: str = "ko", country: str = "kr") -> list[dict[str, Any]]:
    """앱 이름으로 Google Play를 검색합니다.

    현재 버전의 google_play_scraper에서 appId가 None으로 반환되는 버그를
    raw 응답 파싱으로 보완합니다.

    Returns: google_play_scraper.search()의 결과(dict) 리스트. (appId 보정됨)
    """

    if not query or not query.strip():
        return []

    from google_play_scraper import search

    apps = search(query.strip(), lang=lang, country=country)
    apps = list(apps[:max_results])

    # appId가 None인 결과가 있으면 raw 응답에서 패키지명 보완
    if any(a.get("appId") is None for a in apps):
        pkg_ids = list(_extract_app_ids_from_raw(query.strip(), lang, country))
        for i, app in enumerate(apps):
            if app.get("appId") is None and i < len(pkg_ids):
                app["appId"] = pkg_ids[i]

    return apps


def fetch_reviews(app_id: str, review_count: int, lang: str = "ko", country: str = "kr") -> pd.DataFrame:
    """Google Play에서 앱 리뷰를 수집해 DataFrame으로 반환합니다.

    반환 컬럼(영문): userName, content, score, at, appVersion
    """

    from google_play_scraper import reviews

    result, _ = reviews(app_id, lang=lang, country=country, count=int(review_count))

    if not result:
        return pd.DataFrame(columns=["userName", "content", "score", "at", "appVersion"])

    data: list[dict[str, Any]] = []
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

    return pd.DataFrame(data)


def filter_reviews_by_period(
    df: pd.DataFrame,
    period_option: str,
    start_date=None,
    end_date=None,
    date_col: str = "at",
) -> pd.DataFrame:
    """리뷰 DataFrame을 기간 옵션에 따라 필터링합니다."""

    if df.empty or date_col not in df.columns:
        return df

    result_df = df.copy()
    result_df[date_col] = pd.to_datetime(result_df[date_col], errors="coerce")

    now = pd.Timestamp.now()

    if period_option == "최근 1개월":
        cutoff = now - pd.DateOffset(months=1)
        mask = result_df[date_col] >= cutoff
    elif period_option == "최근 3개월":
        cutoff = now - pd.DateOffset(months=3)
        mask = result_df[date_col] >= cutoff
    elif period_option == "직접 설정" and start_date and end_date:
        start_ts = pd.to_datetime(start_date)
        end_ts = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        mask = (result_df[date_col] >= start_ts) & (result_df[date_col] <= end_ts)
    else:
        return result_df

    return result_df.loc[mask].reset_index(drop=True)


def fetch_app_metadata(app_id: str, lang: str = "ko", country: str = "kr") -> Optional[dict[str, Any]]:
    """앱 메타데이터(업데이트일/버전/recentChanges 등)를 시도해서 가져옵니다.

    google_play_scraper 버전에 따라 app()이 없을 수 있으므로, 실패하면 None을 반환합니다.
    """

    try:
        from google_play_scraper import app as fetch_app
    except Exception:
        return None

    try:
        meta = fetch_app(app_id, lang=lang, country=country)
        if isinstance(meta, dict) and meta:
            return meta
        return None
    except Exception as e:
        logger.info("fetch_app_metadata failed: %s", e)
        return None
