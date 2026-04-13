"""
Playwright 디버깅 스크립트
앱 검색 → 라디오 선택 → 리뷰 수집 버튼 클릭 흐름을 자동으로 테스트합니다.
실행: python debug_playwright.py
"""

import time
from playwright.sync_api import sync_playwright, expect


APP_URL = "http://localhost:8502"
SEARCH_KEYWORD = "카카오톡"


def wait_streamlit_idle(page, timeout=10000):
    """Streamlit 앱이 로딩 중 스피너가 사라질 때까지 대기합니다."""
    try:
        page.wait_for_selector("[data-testid='stSpinner']", timeout=3000)
        page.wait_for_selector("[data-testid='stSpinner']", state="hidden", timeout=timeout)
    except Exception:
        pass  # 스피너가 없으면 그냥 통과
    time.sleep(1)


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 900})

        print("=" * 60)
        print("1. 앱 접속")
        page.goto(APP_URL, wait_until="networkidle")
        wait_streamlit_idle(page)
        page.screenshot(path="debug_01_init.png")
        print("   스크린샷 저장: debug_01_init.png")

        # ── Tab 1 클릭 ──
        print("\n2. Tab 1 클릭")
        tab_buttons = page.locator("button[role='tab']")
        tab_count = tab_buttons.count()
        print(f"   탭 수: {tab_count}")
        tab_buttons.nth(0).click()
        time.sleep(1)
        page.screenshot(path="debug_02_tab1.png")
        print("   스크린샷 저장: debug_02_tab1.png")

        # ── 검색어 입력 ──
        print(f"\n3. 검색어 입력: '{SEARCH_KEYWORD}'")
        search_input = page.locator("input[aria-label='앱 이름 검색']")
        search_input.fill(SEARCH_KEYWORD)
        page.screenshot(path="debug_03_search_typed.png")

        # ── 검색 버튼 클릭 ──
        print("\n4. '플레이스토어에서 검색' 버튼 클릭")
        search_btn = page.get_by_role("button", name="플레이스토어에서 검색")
        search_btn.click()
        print("   검색 결과 로딩 중...")
        wait_streamlit_idle(page, timeout=20000)
        time.sleep(2)
        page.screenshot(path="debug_04_search_done.png")
        print("   스크린샷 저장: debug_04_search_done.png")

        # ── 라디오 결과 확인 ──
        print("\n5. 라디오 버튼 확인")
        radio_group = page.locator("[data-testid='stRadio']")
        if radio_group.count() == 0:
            print("   !! 라디오 버튼이 없음 - 검색 결과가 없거나 오류 발생")
            page.screenshot(path="debug_05_no_radio.png")
            browser.close()
            return

        radio_options = radio_group.locator("label")
        option_count = radio_options.count()
        print(f"   라디오 옵션 수: {option_count}")
        for i in range(min(option_count, 5)):
            print(f"   [{i}] {radio_options.nth(i).inner_text()[:60]}")

        # 두 번째 옵션 선택 (있으면)
        target_idx = 1 if option_count >= 2 else 0
        print(f"\n6. 라디오 옵션 [{target_idx}] 선택")
        radio_options.nth(target_idx).click()
        time.sleep(1)
        page.screenshot(path="debug_06_radio_selected.png")
        print("   스크린샷 저장: debug_06_radio_selected.png")

        # 선택된 앱 ID 캡션 확인
        captions = page.locator("[data-testid='stCaptionContainer']")
        for i in range(captions.count()):
            txt = captions.nth(i).inner_text()
            if "선택된 앱 ID" in txt or "앱 ID" in txt:
                print(f"   캡션: {txt}")

        # ── 리뷰 수집 버튼 클릭 ──
        print("\n7. '리뷰 수집' 버튼 클릭")
        fetch_btn = page.get_by_role("button", name="리뷰 수집")
        fetch_btn.click()
        time.sleep(1)
        page.screenshot(path="debug_07_fetch_clicked.png")
        print("   스크린샷 저장: debug_07_fetch_clicked.png")

        # 경고/성공 메시지 확인
        time.sleep(2)
        page.screenshot(path="debug_08_after_fetch.png")
        print("   스크린샷 저장: debug_08_after_fetch.png")

        # 결과 판단
        print("\n" + "=" * 60)
        print("결과 확인")
        warnings = page.locator("[data-testid='stAlert']")
        alerts = page.locator("[data-testid='stNotification']")
        success_msgs = page.locator("[data-testid='stSuccess']")

        # 경고 메시지 출력
        for locator, label in [
            (page.locator(".stAlert"), "Alert"),
            (page.locator("[data-testid='stNotificationContentWarning']"), "Warning"),
            (page.locator("[data-testid='stNotificationContentSuccess']"), "Success"),
            (page.locator("[data-testid='stNotificationContentError']"), "Error"),
            (page.locator("[data-testid='stNotificationContentInfo']"), "Info"),
        ]:
            cnt = locator.count()
            if cnt:
                for i in range(cnt):
                    txt = locator.nth(i).inner_text()
                    print(f"   [{label}] {txt[:120]}")

        # 전체 텍스트에서 "수집 완료" 또는 경고 문구 확인
        body_text = page.locator("body").inner_text()
        if "리뷰" in body_text and "수집 완료" in body_text:
            print("\n✅ 테스트 통과: 리뷰 수집 성공 메시지 확인됨")
        elif "앱을 검색해서 선택" in body_text:
            print("\n❌ 테스트 실패: 여전히 '앱을 검색해서 선택' 경고가 표시됨")
        elif "오류" in body_text or "error" in body_text.lower():
            print("\n⚠️  오류 메시지 확인됨 (네트워크/API 오류 가능성)")
        else:
            print("\n⚠️  결과 불명확 - 스크린샷을 확인하세요")

        print("=" * 60)

        browser.close()
        print("\n완료. debug_*.png 파일을 확인하세요.")


if __name__ == "__main__":
    run()
