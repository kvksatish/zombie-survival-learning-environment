// In-page bridge for the browser survival game.
// It reads the game state from window.__game and applies one action per step.
// Every fact below was measured in the live game:
//   - input.buttons bits: forward 1, back 2, left 4, right 8, jump 16, sprint 32,
//     crouch 64, fire 128, aim 256, reload 512
//   - look direction: input.yaw and input.pitch (radians). Forward is (-sin yaw, -cos yaw).
//   - entity kinds: 2 zombie, 3 loose item, 8 container
//   - zombie numbers: q[4] state (7 = dead), q[5] health 0..255
//   - one game has one map (one seed). A new run in the same room gets a new seed.
//   - a head shot can kill with 1 pistol bullet; a body shot needs 2 or more.
//   - a car supply is a loose item at world.partSpots[global.spots[i]]. Pick it up,
//     then hold interact at the car to deliver it. global.supplies shows the 5 slots.
(() => {
  const PITCH_LIMIT = 1.5;
  const KEY_CODES = {
    KeyW: 87, KeyS: 83, KeyA: 65, KeyD: 68, Space: 32, ShiftLeft: 16, ControlLeft: 17,
    KeyR: 82, KeyE: 69, KeyH: 72, KeyI: 73, Escape: 27,
    Digit1: 49, Digit2: 50, Digit3: 51, Digit4: 52, Digit5: 53, Digit6: 54,
  };
  const HELD_KEYS = {
    forward: "KeyW", back: "KeyS", left: "KeyA", right: "KeyD", jump: "Space",
    sprint: "ShiftLeft", crouch: "ControlLeft", reload: "KeyR", interact: "KeyE",
  };
  const HELD_ACTIONS = { fire: "fire", aim: "aim" };

  const held = new Set();
  let lastWeaponSlot = 0;
  let healWasDown = false;
  let lastCraft = 0;
  let colliderIndex = null;
  let colliderIndexVersion = -1;

  const game = () => window.__game;
  const sleep = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

  function sendKey(type, code) {
    window.dispatchEvent(new KeyboardEvent(type, {
      code, key: code, keyCode: KEY_CODES[code], which: KEY_CODES[code], bubbles: true, cancelable: true,
    }));
  }

  async function tapKey(code, milliseconds = 120) {
    sendKey("keydown", code);
    await sleep(milliseconds);
    sendKey("keyup", code);
  }

  function setHeld(name, wanted) {
    const isHeld = held.has(name);
    if (wanted === isHeld) return;
    if (HELD_KEYS[name]) sendKey(wanted ? "keydown" : "keyup", HELD_KEYS[name]);
    else if (wanted) game().input.pressAction(HELD_ACTIONS[name]);
    else game().input.releaseAction(HELD_ACTIONS[name]);
    if (wanted) held.add(name); else held.delete(name);
  }

  function releaseAll() {
    for (const name of [...held]) setHeld(name, false);
  }

  // Measured live: ui.inventory.craft.craft(recipeRow, 1) makes the item with
  // no menu open (1 bandage from 2 cloth). The game refuses a recipe that is not possible.
  function craftRecipe(identifier) {
    try {
      const panel = game().ui.inventory.craft;
      const rows = Array.isArray(panel.recs) ? panel.recs : [...panel.recs.values()];
      const row = rows.find((entry) => entry.r && entry.r.id === identifier);
      if (row) panel.craft(row, 1);
      return Boolean(row);
    } catch (error) {
      return false;
    }
  }

  // The recipe table of the game: what each recipe makes, its cost and its station, and the
  // item names. It is present when the menu shows, before a game starts.
  function recipeTable() {
    const ui = game().ui;
    const panel = ui.inventory.craft;
    const rows = Array.isArray(panel.recs) ? panel.recs : [...panel.recs.values()];
    const recipes = rows.map((row) => ({
      id: row.r.id, makes: row.r.out, count: row.r.n, cost: Object.assign({}, row.r.cost),
      station: row.r.station || null, tab: (row.tab && row.tab.id) || "",
    }));
    const items = {};
    for (const entry of (ui.spawn && ui.spawn.catalog) || []) {
      if (entry.kind === "item" && /^i\d+$/.test(entry.key)) items[entry.key.slice(1)] = { name: entry.name };
    }
    return { items, recipes };
  }

  // action: { forward, back, left, right, jump, sprint, crouch, fire, aim, reload,
  //           interact, heal (0 or 1), weaponSlot (0 = keep, 1..6), turn, tilt (radians) }
  function applyAction(action) {
    const input = game().input;
    input.yaw += action.turn || 0;
    input.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, input.pitch + (action.tilt || 0)));
    for (const name of [...Object.keys(HELD_KEYS), ...Object.keys(HELD_ACTIONS)]) {
      setHeld(name, Boolean(action[name]));
    }
    if (action.heal && !healWasDown) tapKey("KeyH");
    healWasDown = Boolean(action.heal);
    // craft: 0 = nothing, or the recipe number from the game table. One craft per new value.
    const recipe = action.craft || 0;
    if (recipe && recipe !== lastCraft) craftRecipe(recipe);
    lastCraft = recipe;
    const slot = action.weaponSlot || 0;
    if (slot >= 1 && slot <= 6 && slot !== lastWeaponSlot) tapKey("Digit" + slot);
    lastWeaponSlot = slot;
  }

  function buildColliderIndex(world) {
    const cellSize = 8;
    const index = new Map();
    const put = (box) => {
      const key = Math.floor(box.x / cellSize) + "," + Math.floor(box.z / cellSize);
      if (!index.has(key)) index.set(key, []);
      index.get(key).push(box);
    };
    for (const cell of world.staticGrid.cells) {
      if (!cell) continue;
      for (const item of cell) {
        if (!item || typeof item.x !== "number") continue;
        put({
          x: item.x, z: item.z, bottom: item.y0, top: item.y1,
          halfX: item.hx ?? item.r ?? 0.5, halfZ: item.hz ?? item.r ?? 0.5,
          cosine: item.c ?? 1, sine: item.s ?? 0,
        });
      }
    }
    const trees = world.trees; // 6 numbers per tree: x, y, z, then shape numbers
    for (let i = 0; i + 5 < trees.length; i += 6) {
      put({
        x: trees[i], z: trees[i + 2], bottom: trees[i + 1], top: trees[i + 1] + 6,
        halfX: 0.4, halfZ: 0.4, cosine: 1, sine: 0,
      });
    }
    return { cellSize, index };
  }

  function nearbyObstacles(x, z, radius) {
    const world = game().world;
    const version = world.staticGrid.ver;
    if (!colliderIndex || version !== colliderIndexVersion) {
      colliderIndex = buildColliderIndex(world);
      colliderIndexVersion = version;
    }
    const { cellSize, index } = colliderIndex;
    const reach = radius + 6;
    const found = [];
    for (let cx = Math.floor((x - reach) / cellSize); cx <= Math.floor((x + reach) / cellSize); cx++) {
      for (let cz = Math.floor((z - reach) / cellSize); cz <= Math.floor((z + reach) / cellSize); cz++) {
        for (const box of index.get(cx + "," + cz) || []) {
          const size = Math.max(box.halfX, box.halfZ);
          if (Math.hypot(box.x - x, box.z - z) <= radius + size) found.push(box);
        }
      }
    }
    return found;
  }

  function readEntities(x, z, limit) {
    const list = [];
    for (const entity of game().entities.ents.values()) {
      const numbers = entity.q || [];
      list.push({
        id: entity.id, kind: entity.kind, x: entity.rx, y: entity.ry, z: entity.rz,
        // entity.dead is set before the server removes a body. Report it as state 7,
        // or an agent shoots bodies (seen in live play).
        state: entity.dead ? 7 : (numbers[4] || 0), health: entity.dead ? 0 : (numbers[5] || 0),
        item: entity.item || 0, container: entity.ctype || 0,
        distance: Math.hypot(entity.rx - x, entity.rz - z),
      });
    }
    list.sort((a, b) => a.distance - b.distance);
    return list.slice(0, limit);
  }

  function observe(options = {}) {
    const g = game();
    if (!g || !g.self || !g.global) return { ready: false };
    // Two copies of the player exist. g.prediction.state is the copy the game shows on
    // screen (position, weapon, ammunition). g.self comes from the server and is the only
    // one with health and alive. Measured live: g.self can hold old ammunition counts,
    // and g.prediction.state has no health field. Read the shown copy first.
    const shown = (g.prediction && g.prediction.state) || {};
    const self = new Proxy({}, { get: (_, key) => (shown[key] !== undefined ? shown[key] : g.self[key]) });
    const match = g.global;
    const me = g.players.get(g.myId) || {};
    const tutorial = match.prequel || null;
    const x = g.renderPos.x;
    const z = g.renderPos.z;
    return {
      ready: g.state === "playing" && !g.loading,
      gameState: g.state,
      inputEnabled: g.input.enabled,
      paused: Boolean(match.paused),
      tick: g.latestTick,
      seed: g.seed,
      prompt: g.prompt ? String(g.prompt).slice(0, 200) : "", // the help line that the game shows
      self: {
        x, y: self.y, z, eyeHeight: g.camera.position.y,
        yaw: g.input.yaw, pitch: g.input.pitch,
        alive: self.alive, downed: self.downed, health: self.hp, healthLimit: self.maxHp,
        stamina: self.stamina, armor: self.armor, bleed: self.bleed, onGround: self.onGround,
        weaponSlot: self.slot, weapons: Array.from(self.weapons), magazines: Array.from(self.mags),
        reserveAmmunition: Array.from(self.ammo).slice(0, 4), reloadTime: self.reloadT,
        shotsFired: self.fireCount, holdProgress: self.holdProgress, kills: me.kills || 0,
        lookTarget: g.lookTarget ? g.lookTarget.id : 0,
      },
      match: {
        phase: match.phase, day: match.day, timeLeft: match.timeLeft, wave: match.wave,
        waves: match.waves, suppliesFound: (match.supplies || []).reduce((a, b) => a + (b ? 1 : 0), 0),
        humansAlive: match.humansAlive, escapeReady: Boolean(match.escapeReady),
      },
      tutorial: tutorial && {
        step: tutorial.beat, goals: tutorial.goals, count: tutorial.count, need: tutorial.need,
        markX: tutorial.mark ? tutorial.mark.x : 0, markZ: tutorial.mark ? tutorial.mark.z : 0,
        markKind: tutorial.mark ? tutorial.mark.kind : 0,
      },
      car: g.world.car ? { x: g.world.car.x, y: g.world.car.y, z: g.world.car.z } : null,
      // Places where a car supply can be. Some hold nothing.
      supplySpots: Array.from(match.spots || []).map((index) => {
        const spot = g.world.partSpots[index] || {};
        return { index, x: spot.x, y: spot.y, z: spot.z };
      }),
      // Total of each item (item number -> count), and the craft stations near the player.
      itemCounts: Object.assign({}, g.ui.inventory.counts),
      stations: { bench: Boolean(g.ui.inventory.near && g.ui.inventory.near.bench),
                  fire: Boolean(g.ui.inventory.near && g.ui.inventory.near.fire) },
      inventory: g.inventory.slots.filter(Boolean).map((slot) => ({ item: slot.item, count: slot.count })),
      entities: readEntities(x, z, options.entityLimit || 32),
      obstacles: nearbyObstacles(x, z, options.obstacleRadius || 12),
    };
  }

  // The whole map of this run, for the path planner. Send it one time per run.
  function mapData() {
    const world = game().world;
    const round = (value) => Math.round(value * 100) / 100;
    const boxes = [];
    const seen = new Set();
    for (const cell of world.staticGrid.cells) {
      if (!cell) continue;
      for (const item of cell) {
        if (!item || typeof item.x !== "number" || seen.has(item)) continue;
        seen.add(item);
        boxes.push([round(item.x), round(item.z), round(item.hx ?? item.r ?? 0.5), round(item.hz ?? item.r ?? 0.5),
          round(item.c ?? 1), round(item.s ?? 0), round(item.y0 ?? 0), round(item.y1 ?? 3)]);
      }
    }
    const trees = [];
    for (let i = 0; i + 5 < world.trees.length; i += 6) trees.push([round(world.trees[i]), round(world.trees[i + 2])]);
    const openings = (world.openings || []).map((o) => [round(o.x), round(o.z), o.w || 1.2]);
    return { seed: game().seed, size: world.size, boxes, trees, openings };
  }

  async function step(action, milliseconds, options) {
    applyAction(action);
    await sleep(milliseconds);
    return observe(options);
  }

  window.survivalGameBridge = { observe, step, applyAction, releaseAll, tapKey, mapData, craftRecipe, recipeTable, version: 4 };
})();
