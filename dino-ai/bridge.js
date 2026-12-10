// Installed before navigation in an isolated Chrome profile. Control the clock,
// not the game physics: each tick runs Chrome's own animation callbacks.
function installDinoBridge(options) {
  let randomState = options.seed >>> 0;
  const seed = (value) => {
    randomState = value >>> 0;
  };
  Math.random = () => {
    randomState = (randomState + 0x6d2b79f5) >>> 0;
    let n = Math.imul(randomState ^ (randomState >>> 15), randomState | 1);
    n ^= n + Math.imul(n ^ (n >>> 7), n | 61);
    return ((n ^ (n >>> 14)) >>> 0) / 4294967296;
  };

  let now = 1000;
  let id = 0;
  const callbacks = new Map();
  if (options.fixedClock) {
    performance.now = () => now;
    window.requestAnimationFrame = (callback) => {
      callbacks.set(++id, callback);
      return id;
    };
    window.cancelAnimationFrame = (key) => callbacks.delete(key);
  }
  function tick() {
    now += 1000 / 60;
    const scheduled = [...callbacks.keys()];
    for (const key of scheduled) {
      const callback = callbacks.get(key);
      if (callback) {
        callbacks.delete(key);
        callback(now);
      }
    }
  }

  const surface = document.createElement("canvas");
  surface.width = 256;
  surface.height = 64;
  const ctx = surface.getContext("2d", { willReadFrequently: true });
  // Ink intensity on a transparent game canvas. The same transform also
  // handles opaque white backgrounds. Sample in game coordinates at all zooms.
  function observe() {
    ctx.clearRect(0, 0, 256, 64);
    ctx.drawImage(
      document.querySelector("canvas.runner-canvas"),
      0,
      0,
      256,
      64,
    );
    const rgba = ctx.getImageData(0, 0, 256, 64).data;
    const bytes = new Uint8Array(256 * 64);
    for (let p = 0; p < bytes.length; ++p) {
      const i = p * 4;
      bytes[p] = Math.round((rgba[i + 3] * (255 - rgba[i])) / 255);
    }
    return btoa(String.fromCharCode(...bytes));
  }

  const keys = ["", "ArrowUp", "ArrowDown"];
  const codes = [0, 38, 40];
  let held = 0;
  function key(type, code, keyCode) {
    document.dispatchEvent(
      new KeyboardEvent(type, {
        key: code,
        code,
        keyCode,
        bubbles: true,
        cancelable: true,
      }),
    );
  }
  function action(next) {
    if (next === held) return;
    if (held) key("keyup", keys[held], codes[held]);
    if (next) key("keydown", keys[next], codes[next]);
    held = next;
  }
  const game = () => Runner.getInstance();
  const score = () =>
    game().distanceMeter.getActualDistance(game().distanceRan);

  function start() {
    const runner = game();
    action(1);
    for (let i = 0; i < 120 && !runner.playingIntro; i++) tick();
    if (!runner.playingIntro) throw Error("Chrome Dino intro did not start");
    // CSS animation uses the compositor clock, independent of requestAnimationFrame.
    // Let the dinosaur move horizontally for the native 400 ms intro.
    for (let i = 0; i < 24; i++) tick();
    runner.containerEl.dispatchEvent(new Event("webkitAnimationEnd"));
    action(0);
  }
  function reset(episodeSeed, skipIntroRunway) {
    const runner = game();
    if (episodeSeed !== null) seed(episodeSeed);
    if (!runner.activated) start();
    else if (runner.crashed) {
      action(0);
      key("keyup", "Enter", 13);
    } else {
      throw Error("Reset requested during an active round");
    }
    if (skipIntroRunway) {
      // Chrome normally gives the player an empty runway at the start.
      for (
        let i = 0;
        i < 240 && runner.runningTime < runner.config.clearTime;
        i++
      )
        tick();
      if (runner.runningTime < runner.config.clearTime)
        throw Error("Chrome Dino clock did not advance");
    }
    if (runner.crashed || !runner.playing)
      throw Error("Chrome Dino reset failed");
    return observe();
  }
  function step(next) {
    const runner = game();
    const before = runner.distanceRan;
    action(next);
    for (let i = 0; i < 2 && !runner.crashed; i++) tick();
    return [
      observe(),
      (runner.distanceRan - before) / 100,
      runner.crashed,
      score(),
    ];
  }
  const status = () => ({ score: score(), crashed: game().crashed });
  let nextSample = null;
  function nextObservation() {
    // Capture just after a native repaint. This leaves the rest of the frame
    // for inference and key delivery before the following physics update.
    return new Promise((resolve, reject) => {
      let request;
      const timeout = setTimeout(() => {
        cancelAnimationFrame(request);
        reject(
          Error("No animation frame received; keep the game window visible"),
        );
      }, 3000);
      const capture = (timestamp) => {
        if (nextSample === null) nextSample = timestamp;
        if (timestamp + 1 < nextSample) {
          request = requestAnimationFrame(capture);
          return;
        }
        clearTimeout(timeout);
        const period = 1000 / 30;
        const periods =
          1 + Math.floor(Math.max(0, timestamp + 1 - nextSample) / period);
        nextSample += periods * period;
        resolve([observe(), status(), timestamp]);
      };
      request = requestAnimationFrame(capture);
    });
  }
  window.dinoAgent = { reset, step, observe, status, nextObservation };
}
