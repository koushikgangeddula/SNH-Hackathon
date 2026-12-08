"""python -m tests.browser http://127.0.0.1:8176 ; start Uvicorn first."""

import json, sys, os
from playwright.sync_api import sync_playwright
from app.audio import ROOT


def run(url):
    checks = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH"),
            headless=True,
            args=["--no-sandbox"],
        )
        ctx = browser.new_context(
            viewport={"width": 390, "height": 844}, service_workers="block"
        )
        page = ctx.new_page()
        page.goto(url)
        page.get_by_text("Continue", exact=True).click()
        checks.append("onboarding and mobile layout")
        assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
        page.fill("#draft", "Where is reception?")
        page.click("#confirm")
        page.get_by_role("button", name="Edit", exact=True).click()
        page.fill("#draft", "Where is the help desk?")
        page.click("#confirm")
        assert page.locator("#turns li span").all_text_contents() == [
            "Where is the help desk?"
        ]
        checks.append("typed confirmation and correction")
        page.select_option("#mode", "camera")
        page.click("#capture")
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('Camera unavailable')"
        )
        assert not page.locator("#draft").input_value()
        checks.append("camera unavailable and live API clarification")
        page.select_option("#mode", "audio")
        page.click("#capture")
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('Microphone unavailable')"
        )
        checks.append("microphone unavailable and typed fallback")
        page.route("**/api/turn", lambda route: route.abort("timedout"))
        page.click("#capture")
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('retry')"
        )
        checks.append("backend transport failure")
        ctx.set_offline(True)
        page.fill("#draft", "Offline message")
        page.click("#confirm")
        assert page.locator("#turns li").count() == 2
        checks.append("offline communication")
        ctx.set_offline(False)
        page.click("#preferences")
        page.check("#save")
        page.check("#large")
        page.get_by_text("Continue", exact=True).click()
        page.reload()
        page.locator("#turns li").nth(1).wait_for()
        assert page.locator("#turns li").count() == 2
        page.click("#clear")
        page.reload()
        assert page.locator("#turns li").count() == 0
        checks.append("opt-in persistence, large text and erasure")
        page.unroute("**/api/turn")
        page.select_option("#mode", "replay")
        page.click("#capture")
        page.wait_for_function("document.querySelector('#draft').value==='yes'")
        checks.append("browser to real keyword model and editable output")
        page.screenshot(path=str(ROOT / "results/mobile-screen.png"), full_page=True)
        page.unroute("**/api/turn")
        page.evaluate(
            """Object.defineProperty(navigator.mediaDevices,'getUserMedia',{configurable:true,value:async()=>{throw new DOMException('Permission denied by fixture','NotAllowedError')}})"""
        )
        page.select_option("#mode", "camera")
        page.click("#capture")
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('Permission denied by fixture')"
        )
        checks.append("explicit permission denial")
        ctx.close()
        fresh = browser.new_context(viewport={"width": 390, "height": 844})
        pg = fresh.new_page()
        pg.goto(url)
        pg.get_by_text("Continue", exact=True).click()
        pg.evaluate("navigator.serviceWorker.ready")
        pg.wait_for_function("!!navigator.serviceWorker.controller")
        fresh.set_offline(True)
        pg.reload()
        pg.fill("#draft", "Working offline")
        pg.click("#confirm")
        assert pg.locator("#turns li span").all_text_contents() == ["Working offline"]
        checks.append("offline reload from cached app shell")
        fresh.close()
        browser.close()
    (ROOT / "results/browser.json").write_text(json.dumps(checks, indent=2))
    print(checks)


if __name__ == "__main__":
    run(sys.argv[1])
