"""Publish a sampled training slot or real-time evaluation with atomic snapshots."""

import base64
import io
import json
import time
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps

KEY_NAMES = ("松开两键", "按住跳跃", "按住下蹲")


def write_atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


class Preview:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.step = 0
        self.episode = 1
        self.recent = deque(maxlen=225)  # up to 30 seconds at 7.5 fps

    def update(self, frame, action, score, done, training_step):
        self.step += 1
        if self.step % 4 and not done:
            return
        im = ImageOps.invert(Image.fromarray(frame))
        self.recent.append(im)
        stream = io.BytesIO()
        im.save(stream, "PNG")
        record = {
            "image": base64.b64encode(stream.getvalue()).decode(),
            "updated": time.time(),
            "step": training_step,
            "episode": self.episode,
            "score": score,
            "action": KEY_NAMES[action],
            "done": bool(done),
        }
        write_atomic(self.directory / "live.json", json.dumps(record).encode())
        if done:
            self.finish_round(score)

    def finish_round(self, score):
        if self.recent:
            stream = io.BytesIO()
            self.recent[0].save(
                stream,
                "GIF",
                save_all=True,
                append_images=list(self.recent)[1:],
                duration=133,
                loop=0,
            )
            write_atomic(self.directory / "replay.gif", stream.getvalue())
            write_atomic(
                self.directory / "replay.json",
                json.dumps(
                    {"episode": self.episode, "score": score, "updated": time.time()}
                ).encode(),
            )
        self.recent.clear()
        self.episode += 1
