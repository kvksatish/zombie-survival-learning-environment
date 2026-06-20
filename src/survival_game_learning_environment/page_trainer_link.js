// Runs in the game page after page_bridge.js.
// Each step: send the observation to the local trainer, get the action, apply it, wait.
// Start:  window.survivalGameTrainerLink.start({ agent: "agent-1" })
// Stop:   window.survivalGameTrainerLink.stop()
(() => {
  const state = {
    running: false, generation: 0, exchanges: 0, failures: 0, waiting: 0,
    lastError: "", address: "http://127.0.0.1:8791/exchange", agent: "agent-1",
  };
  const sleep = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));
  const options = { entityLimit: 32, obstacleRadius: 12 };

  async function loop(generation) {
    const bridge = window.survivalGameBridge;
    while (state.running && state.generation === generation) {
      let reply;
      const message = { agent: state.agent, observation: bridge.observe(options) };
      const seed = window.__game && window.__game.seed;
      if (message.observation.ready && seed !== state.mapSeed) message.map = bridge.mapData();
      try {
        const response = await fetch(state.address, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(message),
        });
        reply = await response.json();
        state.exchanges++;
        if (message.map) state.mapSeed = seed;
        if (reply.needMap && !message.map) state.mapSeed = null; // the trainer has no map: send it next time
      } catch (error) {
        state.failures++;
        state.lastError = String(error).slice(0, 120);
        bridge.releaseAll();
        await sleep(1000);
        continue;
      }
      if (reply.waiting) {
        // The trainer gave no action in time. Hold still; do not keep old keys down.
        state.waiting++;
        bridge.releaseAll();
        continue;
      }
      const action = reply.action || {};
      const game = window.__game;
      if (game && game.input && game.input.enabled && game.state === "playing") bridge.applyAction(action);
      else {
        bridge.releaseAll();
        // After a death the next run waits on a "click to play" screen. Measured live:
        // resumeFromPause() gives control back. Try it one time each second.
        const now = Date.now();
        if (game && game.state === "playing" && game.resumeFromPause && now - (state.lastResume || 0) > 1000) {
          state.lastResume = now;
          state.resumes = (state.resumes || 0) + 1;
          try { game.resumeFromPause(); } catch (error) { state.lastError = String(error).slice(0, 120); }
        }
      }
      await sleep(action.milliseconds || 100);
    }
    bridge.releaseAll();
  }

  window.survivalGameTrainerLink = {
    state,
    start(settings = {}) {
      Object.assign(state, settings, { running: true, mapSeed: null });
      state.generation++;
      loop(state.generation);
      return state.generation;
    },
    stop() {
      state.running = false;
      state.generation++;
      if (window.survivalGameBridge) window.survivalGameBridge.releaseAll();
    },
  };
})();
