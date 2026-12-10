"""Chrome Dino environment. Only canvas pixels enter the observation."""

import base64
import json
import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
from playwright.sync_api import Error, sync_playwright

ROOT = Path(__file__).resolve().parent
FRAME_SHAPE = (64, 256)
ACTIONS = (None, "ArrowUp", "ArrowDown")


def decode_frame(encoded):
    return np.frombuffer(base64.b64decode(encoded), dtype=np.uint8).reshape(FRAME_SHAPE)


class ChromeSession:
    def __init__(self, executable=None, visible=False):
        path = executable or shutil.which("google-chrome") or shutil.which("chromium")
        if not path:
            raise RuntimeError(
                "Install Chrome/Chromium or pass --chrome /path/to/chrome."
            )
        self.driver = sync_playwright().start()
        try:
            self.browser = self.driver.chromium.launch(
                executable_path=path,
                headless=not visible,
                args=[
                    "--disable-gpu",
                    "--mute-audio",
                    "--disable-background-timer-throttling",
                    "--disable-renderer-backgrounding",
                    "--disable-backgrounding-occluded-windows",
                ],
            )
        except BaseException:
            self.driver.stop()
            raise
        self.bridge = (ROOT / "bridge.js").read_text()

    def new_game(self, seed, fixed_clock=True):
        page = self.browser.new_page(
            viewport={"width": 960, "height": 540}, device_scale_factor=1
        )
        options = json.dumps({"seed": int(seed), "fixedClock": fixed_clock})
        try:
            page.add_init_script(script=f"{self.bridge}\ninstallDinoBridge({options});")
            try:
                page.goto("chrome://dino/")
            except Error as exc:
                if "ERR_INTERNET_DISCONNECTED" not in str(exc):
                    raise
            page.wait_for_function(
                """() => typeof Runner !== 'undefined' &&
                document.querySelector('canvas.runner-canvas') && Runner.getInstance().tRex""",
                timeout=10000,
            )
            return page
        except BaseException:
            page.close()
            raise

    def close(self):
        try:
            self.browser.close()
        finally:
            self.driver.stop()


class DinoEnv(gym.Env):
    def __init__(self, session, seed=0, skip_runway=True):
        self.session = session
        self.initial_seed = seed
        self.skip_runway = skip_runway
        self.page = None
        self.active = False
        self.observation_space = gym.spaces.Box(
            0, 255, (4, *FRAME_SHAPE), dtype=np.uint8
        )
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.frames = np.empty(self.observation_space.shape, dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # An explicit seed starts with a fresh browser game, including scenery,
        # high score and obstacle history. This also supports resets mid-round.
        if self.page is None or seed is not None or self.active:
            self.close()
            self.page = self.session.new_game(
                self.initial_seed if seed is None else seed
            )
        frame = self.page.evaluate(
            "args => dinoAgent.reset(...args)", [seed, self.skip_runway]
        )
        self.frames[:] = decode_frame(frame)
        self.active = True
        return self.frames.copy(), {}

    def step(self, action):
        if not self.active:
            raise RuntimeError("Call reset() before step().")
        frame, reward, done, score = self.page.evaluate(
            "a => dinoAgent.step(a)", int(action)
        )
        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = decode_frame(frame)
        self.active = not done
        return self.frames.copy(), reward, done, False, {"score": score}

    def close(self):
        if self.page is not None:
            self.page.close()
            self.page = None
        self.active = False
