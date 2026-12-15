const readline = require('node:readline');
const X = require('./rules');
const { search, policyCounts } = require('./search');
const B = require('./branch');
const { captureTargets } = require('./capture');
const [games, budget, seedArg, branchEvery, recordsOnly, branchBudget] = process.argv
  .slice(2)
  .map(Number);
let seed = seedArg >>> 0;
const rand = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
function noise(edges) {
  const w = edges.map(() => Math.pow(-Math.log(1 - rand()), 3)),
    sum = w.reduce((a, b) => a + b, 0);
  edges.forEach((e, i) => {
    e.child.prior = 0.75 * e.child.prior + (0.25 * w[i]) / sum;
  });
}
function weighted(counts) {
  let x = rand() * counts.reduce((a, b) => a + b, 0);
  for (let i = 0; i < counts.length; i++) if ((x -= counts[i]) < 0) return i;
  return B.best(counts);
}
function* teacher(s, path, sim, explore = false, inspectAll = false) {
  const gen = search(s, sim, explore ? noise : null, inspectAll);
  let q = gen.next();
  while (!q.done) {
    const { state, moves } = q.value;
    const extra = [];
    for (let at = state; at !== s && extra.length < B.WINDOW; at = at.previous)
      extra.push(at.lastMove);
    const line = { state, path: path.concat(extra.reverse()) };
    // Search and deployment use exactly the same ten-move anchor and history.
    const window = B.windowFor(line, moves);
    const pred = yield window.input;
    q = gen.next({ logits: pred.logits, value: pred.value * window.side * state.turn });
  }
  const node = q.value;
  return {
    visits: node.n,
    moves: node.edges.map((e) => e.move),
    counts: policyCounts(node),
    tactics: node.edges.map((e) => e.tactic),
    solved: node.solved,
    estimate: node.solved ?? (node.n ? node.sum / node.n : 0),
  };
}

function datum(anchor, s, path, target, z, ending = null, played = false) {
  const policy = target;
  const input = B.input(anchor, s, path, policy?.moves ?? []);
  const terminal = ending ? 2 - ending.winner * anchor.turn : 0;
  return [
    ...input,
    policy?.counts ?? [],
    z,
    terminal,
    policy?.tactics ?? [],
    played || ending !== null || target?.solved != null,
    policy ? captureTargets(s, policy.moves, anchor.turn) : null,
  ];
}

// Run the offline move selector during some self-play games with its own current weights.
function* deployed(s, depth, replies) {
  const gen = B.choose(s, 4, depth, replies);
  let q = gen.next();
  while (!q.done) {
    q = gen.next(yield { batch: q.value });
  }
  return q.value;
}
// One candidate is a group of complete replies. The first opponent turn fans
// out, and one later opponent turn can fan out again. Bound complete lines,
// never replacing the remaining moves with a guessed score.
function* counterfactual(anchor, first, depth, replies, focus, predicted, sim = branchBudget) {
  const positions = [],
    leaves = [];
  let visits = 0;
  const extraFork = depth >= 4 ? 3 + 2 * Math.floor(rand() * Math.floor((depth - 2) / 2)) : -1;
  function* walk(s, path, principal) {
    const ending = X.result(s, X.legal(s));
    if (ending) {
      const leaf = datum(anchor, s, path, null, ending.winner * anchor.turn, ending);
      focus.push(leaf);
      leaves.push(leaf);
      return;
    }
    const t = yield* teacher(s, path, sim);
    visits += t.visits;
    const row = datum(anchor, s, path, t, t.estimate * anchor.turn * s.turn);
    positions.push(row);
    if (t.solved !== null || t.tactics.includes(-1)) focus.push(row);
    if (path.length === depth) {
      leaves.push(row);
      return;
    }
    const choices = t.moves
      .map((m, i) => ({ m, n: t.counts[i], tactic: t.tactics[i] }))
      .sort((a, b) => b.n - a.n);
    // Include the model's own actual reply as well as the best searched refutation.
    const own = s.turn === anchor.turn;
    const expected =
      predicted?.lines
        ?.filter((l) => path.every((m, i) => l.path[i] === m))
        .map((l) => l.path[path.length])
        .filter((m) => t.moves.includes(m)) || [];
    const fan = own
      ? 1
      : path.length === 1
        ? replies
        : path.length === extraFork && principal && replies > 1
          ? 2
          : 1;
    const searched = choices.filter((c) => c.n > 0).map((c) => c.m);
    const firstChoice = own && expected.length && t.solved === null ? expected[0] : choices[0].m;
    const next = [
      ...new Set([firstChoice, ...expected, ...searched, ...choices.map((c) => c.m)]),
    ].slice(0, fan);
    for (const [i, m] of next.entries())
      yield* walk(X.play(s, m), [...path, m], principal && i === 0);
  }
  yield* walk(X.play(anchor, first), [first], true);
  return { positions, leaves, visits };
}

function challenger(target, first, actual) {
  const selected = actual ? target.moves.indexOf(actual.move) : -1;
  if (selected >= 0 && selected !== first) return selected;
  const unsafe = target.tactics.map((v, i) => Number(v === -1 && i !== first));
  if (unsafe.includes(1)) return weighted(unsafe);
  const other = target.counts.map((n, i) => (i === first ? 0 : n));
  if (other.some((n) => n > 0)) return weighted(other);
  const index = Math.floor(rand() * (target.moves.length - 1));
  return index < first ? index : index + 1;
}

function* game(index) {
  const rows = [],
    pairs = [],
    focus = [],
    history = [];
  const directSide = !recordsOnly && index % 4 === 0 ? (index % 8 === 0 ? 1 : -1) : 0;
  const depthCounts = Array(B.WINDOW).fill(0);
  let mistakes = 0,
    multiGroups = 0,
    visits = 0,
    branchVisits = 0,
    s = X.initial();
  for (;;) {
    const ending = X.result(s, X.legal(s));
    if (ending) {
      const played = history.map((h) => X.iccs(h.move));
      if (recordsOnly) return { played, ending, plies: s.ply };
      for (const [i, node] of history.entries()) {
        const winner =
          node.target.solved !== null ? node.target.solved * node.s.turn : ending.winner;
        const row = datum(
          node.anchor,
          node.s,
          node.path,
          node.target,
          winner * node.anchor.turn,
          null,
          true,
        );
        rows.push(row);
        if (
          node.target.solved !== null ||
          node.mistake ||
          (ending.winner && i >= history.length - 2)
        )
          focus.push(row);
        // A longer prefix gets trajectory supervision from the same played game.
        const n = Math.min(i, B.WINDOW);
        if (n && node.path.length !== n) {
          const origin = history[i - n].s;
          rows.push(
            datum(
              origin,
              node.s,
              history.slice(i - n, i).map((h) => h.move),
              null,
              winner * origin.turn,
              null,
              true,
            ),
          );
        }
      }
      for (let n = 0; n <= Math.min(history.length, B.WINDOW); n++) {
        const origin = n ? history.at(-n).s : s;
        const line = n ? history.slice(-n).map((h) => h.move) : [];
        const row = datum(origin, s, line, null, ending.winner * origin.turn, ending, true);
        rows.push(row);
        focus.push(row);
      }
      return {
        rows,
        pairs,
        focus,
        played,
        directSide,
        ending,
        plies: s.ply,
        mistakes,
        multiGroups,
        depthCounts,
        visits,
        branchVisits,
      };
    }
    const sampled = s.ply % branchEvery === (index + Math.floor(s.ply / branchEvery)) % branchEvery;
    const useBoard = s.turn === directSide && s.ply >= 8;
    // The target and its stored training row share the exact anchor, prefix, history and legal list.
    const n =
      sampled || useBoard || !s.ply || rand() < 0.5
        ? 0
        : 1 + Math.floor(rand() * Math.min(B.WINDOW, s.ply));
    const path = n ? history.slice(-n).map((h) => h.move) : [];
    const anchor = n ? history.at(-n).s : s;
    const wanted = 1 + ((index + pairs.length + seedArg) % B.WINDOW);
    const depth = useBoard ? 1 + Math.floor(rand() * B.WINDOW) : wanted;
    const replies = depth === 1 ? 1 : depth <= 6 && rand() < 0.35 ? 3 : 2;
    const actual = useBoard ? yield* deployed(s, depth, replies) : null;
    const target = yield* teacher(s, path, budget, true, sampled || useBoard);
    visits += target.visits;
    const selected = actual ? target.moves.indexOf(actual.move) : weighted(target.counts);
    const move = target.moves[selected],
      first = B.best(target.counts);
    const mistake = Boolean(
      actual &&
        (target.tactics[selected] === -1 ||
          (target.solved === 1 && !target.counts[selected]) ||
          (selected !== first && target.counts[first] >= Math.max(4, 4 * target.counts[selected]))),
    );
    if (mistake) mistakes++;
    if (!recordsOnly && (sampled || mistake || target.solved === 1) && target.moves.length > 1) {
      const second = challenger(target, first, actual);
      const horizon = target.tactics[second] === -1 ? Math.max(2, depth) : depth;
      const compare = (m) =>
        counterfactual(
          s,
          m,
          horizon,
          Math.max(replies, 2),
          focus,
          actual?.branches.find((b) => b.move === m),
        );
      const a = yield* compare(target.moves[first]),
        b = yield* compare(target.moves[second]);
      branchVisits += a.visits + b.visits;
      rows.push(...a.positions, ...b.positions);
      const ta = target.tactics[first],
        tb = target.tactics[second];
      const priority = (ta === 1 && tb !== 1) || (ta === 0 && tb === -1);
      pairs.push([a.leaves, b.leaves, priority, mistake]);
      depthCounts[horizon - 1]++;
      multiGroups += Number(a.leaves.length > 1) + Number(b.leaves.length > 1);
      if (mistake) focus.push(...b.leaves);
    }
    history.push({ s, move, target, anchor, path, mistake });
    s = X.play(s, move);
  }
}
async function main() {
  const input = readline
    .createInterface({ input: process.stdin, terminal: false })
    [Symbol.asyncIterator]();
  let active = Array.from({ length: games }, (_, i) => ({ g: game(i) })),
    batches = 0;
  while (active.length) {
    const waiting = [],
      leaves = [];
    for (const slot of active) {
      const step = slot.g.next(slot.reply);
      if (step.done) console.log(JSON.stringify({ game: step.value }));
      else {
        waiting.push(slot);
        slot.at = leaves.length;
        slot.count = step.value.batch?.length ?? 0;
        if (slot.count) leaves.push(...step.value.batch);
        else leaves.push(step.value);
      }
    }
    if (!waiting.length) break;
    console.log(JSON.stringify({ leaves, batches: ++batches }));
    const line = await input.next();
    if (line.done) throw Error('训练进程断开');
    const preds = JSON.parse(line.value);
    waiting.forEach((slot) => {
      slot.reply = slot.count ? preds.slice(slot.at, slot.at + slot.count) : preds[slot.at];
    });
    active = waiting;
  }
  process.stdin.destroy();
}
if (require.main === module) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
module.exports = { teacher, datum, counterfactual };
