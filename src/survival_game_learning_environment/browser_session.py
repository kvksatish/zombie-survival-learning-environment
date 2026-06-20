"""Run the game in a real Chrome window and talk to the in-page bridge."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

BRIDGE_SOURCE_PATH = Path(__file__).with_name("page_bridge.js")
LOW_GRAPHICS_SETTINGS = {
    "quality": "low",
    "renderScale": 0.5,
    "grassDistance": 0,
    "treeDistance": 0.5,
    "aa": "off",
    "gfxShadows": False,
    "propShadows": "off",
    "gfxBloom": False,
    "gfxShafts": False,
    "hdWeapons": False,
    "filmGrain": 0,
    "gore": "low",
}


TUTORIAL_MENU_TEXTS: tuple[str, ...] = ("PLAY TUTORIAL",)


class GameSession(Protocol):
    """What the environment needs from a running game."""

    def start_episode(self) -> dict[str, Any]: ...

    def step(self, action: dict[str, Any], milliseconds: int) -> dict[str, Any]: ...

    def picture(self, height: int, width: int) -> np.ndarray: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class BrowserSettings:
    game_address: str = "https://survivethenightgame.com/"
    profile_folder: str = ".browser-profile"
    browser_channel: str = "chrome"
    window_width: int = 960
    window_height: int = 600
    # Menu texts to click, in order, to start one episode. Measured in the live menu.
    # SOLO gives a private game with no other player; it pauses when the menu is open.
    start_menu_texts: tuple[str, ...] = (
        "HOST GAME",
        "ESCAPE",
        "HARLAN VALLEY",
        "SOLO",
        "NIGHTFALL",
        "START SOLO",
    )
    load_timeout_seconds: float = 90.0
    entity_limit: int = 32
    obstacle_radius: float = 12.0
    low_graphics: bool = True


class BrowserGameSession:
    """One Chrome window, one game, one agent."""

    def __init__(self, settings: BrowserSettings | None = None) -> None:
        self.settings = settings or BrowserSettings()
        self._playwright = None
        self._context = None
        self._page = None

    def _open_browser(self) -> None:
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        self._context = self._playwright.chromium.launch_persistent_context(
            self.settings.profile_folder,
            channel=self.settings.browser_channel,
            headless=False,
            viewport={"width": self.settings.window_width, "height": self.settings.window_height},
            args=["--autoplay-policy=no-user-gesture-required", "--mute-audio"],
        )
        self._page = self._context.pages[0] if self._context.pages else self._context.new_page()

    def _options(self) -> dict[str, Any]:
        return {"entityLimit": self.settings.entity_limit, "obstacleRadius": self.settings.obstacle_radius}

    def _wait_for(self, expression: str, what: str) -> None:
        deadline = time.monotonic() + self.settings.load_timeout_seconds
        while time.monotonic() < deadline:
            if self._page.evaluate(expression):
                return
            time.sleep(0.5)
        raise TimeoutError(f"The game did not reach this state in time: {what}")

    def start_episode(self) -> dict[str, Any]:
        if self._page is None:
            self._open_browser()
        page = self._page
        page.goto(self.settings.game_address, wait_until="domcontentloaded")
        for text in self.settings.start_menu_texts:
            page.get_by_text(text, exact=True).first.click(timeout=self.settings.load_timeout_seconds * 1000)
            time.sleep(0.6)
        self._wait_for(
            "() => Boolean(window.__game && window.__game.state === 'playing' && !window.__game.loading"
            " && window.__game.self && window.__game.global)",
            "playing",
        )
        page.evaluate(BRIDGE_SOURCE_PATH.read_text(encoding="utf-8"))
        if self.settings.low_graphics:
            page.evaluate(
                "(wanted) => { for (const key in wanted) window.__game.ui.setSetting(key, wanted[key]); }",
                LOW_GRAPHICS_SETTINGS,
            )
            self._wait_for("() => !window.__game.loading", "graphics reloaded")
        self._skip_opening_scene()
        return self.observe()

    def _skip_opening_scene(self) -> None:
        """An opening scene can play first. Space skips it. Then input must be on."""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            state = self.observe()
            if state.get("ready") and state.get("inputEnabled"):
                return
            self._page.evaluate("() => window.survivalGameBridge.tapKey('Space')")
            self._page.mouse.click(self.settings.window_width / 2, self.settings.window_height / 2)
            time.sleep(1.0)
        raise TimeoutError("The game did not give control to the player.")

    def read_recipe_table(self) -> dict[str, Any]:
        """Open the game menu and read the recipe table. No game is started."""
        if self._page is None:
            self._open_browser()
        self._page.goto(self.settings.game_address, wait_until="domcontentloaded")
        self._wait_for("() => Boolean(window.__game && window.__game.ui && window.__game.ui.inventory)", "menu")
        self._page.evaluate(BRIDGE_SOURCE_PATH.read_text(encoding="utf-8"))
        return self._page.evaluate("() => window.survivalGameBridge.recipeTable()")

    def observe(self) -> dict[str, Any]:
        return self._page.evaluate("(options) => window.survivalGameBridge.observe(options)", self._options())

    def step(self, action: dict[str, Any], milliseconds: int) -> dict[str, Any]:
        return self._page.evaluate(
            "([action, milliseconds, options]) => window.survivalGameBridge.step(action, milliseconds, options)",
            [action, milliseconds, self._options()],
        )

    def picture(self, height: int, width: int) -> np.ndarray:
        from PIL import Image

        data = self._page.screenshot(type="jpeg", quality=70)
        image = Image.open(io.BytesIO(data)).convert("RGB").resize((width, height))
        return np.asarray(image, dtype=np.uint8)

    def close(self) -> None:
        if self._page is not None:
            try:
                self._page.evaluate("() => window.survivalGameBridge && window.survivalGameBridge.releaseAll()")
            except Exception:
                pass
        if self._context is not None:
            self._context.close()
        if self._playwright is not None:
            self._playwright.stop()
        self._playwright = self._context = self._page = None
