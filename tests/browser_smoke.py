"""Optional browser integration check. Run after installing Playwright Chromium."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8765"

def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ,"CORPUS_DIR":str(ROOT/"data/policies"),
               "CORPUS_DB":str(Path(tmp)/"corpus.sqlite3")}
        with subprocess.Popen([sys.executable,"-m","uvicorn","enterprise_rag.api:app",
                               "--host","127.0.0.1","--port","8765"],cwd=ROOT,env=env) as server:
            try:
                for _ in range(100):
                    try:
                        with urlopen(URL+"/health",timeout=1) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        if server.poll() is not None:
                            raise RuntimeError("Demo server exited")
                        time.sleep(.1)
                else:
                    raise RuntimeError("Demo server not healthy")
                with sync_playwright() as p:
                    browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM_EXECUTABLE"),args=["--no-sandbox"])
                    page = browser.new_page(viewport={"width":1280,"height":1024},device_scale_factor=1)
                    errors = []
                    page.on("pageerror",lambda exc:errors.append(str(exc)))
                    page.goto(URL)
                    expect(page.locator("#document-count")).to_have_text("6")
                    expect(page.locator("#chunk-count")).to_have_text("12")
                    page.get_by_role("button",name="Annual leave").click()
                    page.get_by_role("button",name="Find evidence").click()
                    expect(page.locator("#result-status")).to_have_text("Evidence found")
                    expect(page.locator("#answer")).to_contain_text("18 days")
                    expect(page.locator(".citation-head").first).to_contain_text("leave.md")
                    expect(page.locator(".hit").first).to_contain_text("leave.md")
                    if os.getenv("BROWSER_SCREENSHOT"):
                        page.screenshot(path=os.environ["BROWSER_SCREENSHOT"],full_page=True)
                    page.get_by_role("button",name="Out-of-scope example").click()
                    page.get_by_role("button",name="Find evidence").click()
                    expect(page.locator("#result-status")).to_have_text("Insufficient evidence")
                    page.get_by_role("button",name="Refresh",exact=True).click()
                    expect(page.locator("#refresh-detail")).to_contain_text("6 reused")
                    page.set_viewport_size({"width":390,"height":844})
                    page.get_by_role("button",name="Annual leave").click()
                    page.get_by_role("button",name="Find evidence").click()
                    expect(page.locator("#result-status")).to_have_text("Evidence found")
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "mobile overflow"
                    assert not errors, errors
                    browser.close()
                print("Browser checks passed: corpus, answer, citations, abstention, refresh, responsive width, and no uncaught page errors.")
            finally:
                server.terminate()

if __name__ == "__main__":
    main()
