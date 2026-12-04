from __future__ import annotations

import socket
import threading
import webbrowser
from pathlib import Path
from typing import Protocol

import uvicorn

from picpick.api.app import create_app
from picpick.core.projects.lifecycle import ProjectLifecycleService


class LocalService(Protocol):
    def start(self, project_path: str | Path) -> str: ...

    def stop(self) -> None: ...


class BrowserWindow(Protocol):
    def open(self, url: str) -> None: ...


class UvicornLocalService:
    def __init__(self) -> None:
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self, project_path: str | Path) -> str:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("The local PicPick service is already running")
        manifest = ProjectLifecycleService().open_or_create(project_path)
        database_path = manifest.cache_path / "picpick.db"
        app = create_app(database_path, project_id=manifest.id, cache_path=manifest.cache_path)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = int(listener.getsockname()[1])
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="picpick-local-api", daemon=True)
        self._thread.start()
        for _ in range(200):
            if self._server.started:
                return f"http://127.0.0.1:{port}"
            if not self._thread.is_alive():
                raise RuntimeError("The local PicPick service stopped before becoming ready")
            threading.Event().wait(0.05)
        self.stop()
        raise TimeoutError("The local PicPick service did not become ready")

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            if self._thread.is_alive():
                raise TimeoutError("The local PicPick service did not stop cleanly")
        self._thread = None
        self._server = None


class SystemBrowser:
    def open(self, url: str) -> None:
        if not webbrowser.open(url):
            raise RuntimeError("Could not open the system browser")
        print("PicPick is running at", url, "Press Ctrl+C to stop the local service.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            return


class PyWebViewWindow:
    def open(self, url: str) -> None:
        try:
            import webview
        except ImportError as exc:
            raise RuntimeError("Install the optional desktop extra with: pip install picpick[desktop]") from exc
        webview.create_window("PicPick", url)
        webview.start()


class DesktopLauncher:
    def __init__(self, service: LocalService, browser: BrowserWindow) -> None:
        self.service = service
        self.browser = browser
        self.url: str | None = None

    def open_project(self, project_path: str | Path) -> str:
        self.url = self.service.start(project_path)
        return self.url

    def open_browser(self) -> None:
        if self.url is None:
            raise RuntimeError("Open a project before launching the browser")
        self.browser.open(self.url)

    def stop(self) -> None:
        self.service.stop()

    def launch(self, project_path: str | Path) -> None:
        self.open_project(project_path)
        try:
            self.open_browser()
        finally:
            self.stop()


__all__ = ["BrowserWindow", "DesktopLauncher", "LocalService", "PyWebViewWindow", "SystemBrowser", "UvicornLocalService"]