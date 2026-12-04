from __future__ import annotations

from pathlib import Path

import pytest

from picpick.app.launcher import DesktopLauncher


class FakeService:
    def __init__(self) -> None:
        self.started_for: Path | None = None
        self.stopped = False

    def start(self, project_path: str | Path) -> str:
        self.started_for = Path(project_path)
        return "http://127.0.0.1:8123"

    def stop(self) -> None:
        self.stopped = True


class FakeBrowser:
    def __init__(self) -> None:
        self.url: str | None = None

    def open(self, url: str) -> None:
        self.url = url


def test_desktop_launcher_opens_project_browser_and_stops_service(tmp_path: Path) -> None:
    service = FakeService()
    browser = FakeBrowser()
    launcher = DesktopLauncher(service, browser)

    launcher.launch(tmp_path)

    assert service.started_for == tmp_path
    assert browser.url == "http://127.0.0.1:8123"
    assert service.stopped is True


def test_desktop_launcher_stops_service_when_browser_fails(tmp_path: Path) -> None:
    service = FakeService()

    class BrokenBrowser:
        def open(self, _url: str) -> None:
            raise RuntimeError("window failed")

    with pytest.raises(RuntimeError, match="window failed"):
        DesktopLauncher(service, BrokenBrowser()).launch(tmp_path)
    assert service.stopped is True