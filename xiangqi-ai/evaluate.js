// Drive the exact browser policy in batch for replayable examples and color-swapped games.
const X = require('./rules'),
  B = require('./branch'),
  readline = require('node:readline');
const [mode, widthText, otherWidthText, pairsText, seedText, depthText, repliesText, ...opening] =
  process.argv.slice(2);
const depth = Number(depthText),
  replies = Number(repliesText),
  width = Number(widthText),
  otherWidth = Number(otherWidthText),
  pairs = Number(pairsText);
let seed = Number(seedText) >>> 0;
const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
function advance(s, text) {
  const legal = X.legal(s),
    m = legal.find((a) => X.iccs(a) === text);
  if (m === undefined || X.result(s, legal)) throw Error('不能走 ' + text);
  return X.play(s, m);
}
function describe(s, analysis) {
  return {
    side: s.turn,
    selected: analysis.selected,
    move: X.iccs(analysis.move),
    branches: analysis.branches.map((b, i) => {
      let cursor = s;
      const names = [];
      for (const move of b.path) {
        if (!X.legal(cursor).includes(move)) throw Error('分支含非法着法');
        names.push(X.notation(cursor, move));
        cursor = X.play(cursor, move);
      }
      return {
        path: b.path.map(X.iccs),
        names,
        score: b.score,
        selected: i === analysis.selected,
        ...(replies > 1
          ? { lines: b.lines.map((l) => ({ path: l.path.map(X.iccs), score: l.score })) }
          : {}),
      };
    }),
  };
}
function* one(s, actor) {
  const gen = B.choose(s, actor === 0 ? width : otherWidth, depth, replies);
  let step = gen.next();
  while (!step.done) {
    const reply = yield { actor, inputs: step.value };
    step = gen.next(reply);
  }
  return step.value;
}
function* sample(s, history) {
  const a = yield* one(s, 0);
  return { type: 'example', opening: history, ...describe(s, a) };
}
function* immediateWins(games) {
  const seen = new Set();
  for (const [gameIndex, game] of games.entries()) {
    let s = X.initial();
    for (const [ply, played] of game.played.entries()) {
      if (ply >= 8 && !seen.has(s.key)) {
        const wins = X.legal(s).filter((move) => {
          const next = X.play(s, move);
          const end = X.result(next, X.legal(next));
          return end?.winner === s.turn && (end.reason === '将死' || end.reason === '困毙');
        });
        if (wins.length) {
          seen.add(s.key);
          yield { s, game: gameIndex + 1, opening: game.played.slice(0, ply), wins };
          break;
        }
      }
      s = advance(s, played);
    }
  }
}
function* testWin(position) {
  const { s, game, opening, wins } = position;
  const analysis = yield* one(s, 0);
  return {
    game,
    opening,
    winningMoves: wins.map(X.iccs),
    shortlisted: analysis.branches.some((b) => wins.includes(b.path[0])),
    converted: wins.includes(analysis.move),
    ...describe(s, analysis),
  };
}
function* testForced({ game, opening, answers }) {
  const root = opening.reduce(advance, X.initial());
  const analysis = yield* one(root, 0);
  const answer = describe(root, analysis);
  const winningMoves = Object.keys(answers);
  const correct = winningMoves.includes(answer.move);
  const checks = [];
  if (correct) {
    const other = X.play(root, analysis.move);
    for (const reply of X.legal(other)) {
      const at = X.play(other, reply);
      const choice = yield* one(at, 0);
      const line = answers[answer.move][X.iccs(reply)];
      checks.push({
        reply: X.iccs(reply),
        chosen: X.iccs(choice.move),
        mate: line.includes(X.iccs(choice.move)),
      });
    }
  }
  return {
    game,
    opening,
    winningMoves,
    shortlisted: answer.branches.some((b) => winningMoves.includes(b.path[0])),
    correct,
    converted: checks.length > 0 && checks.every((c) => c.mate),
    checks,
    ...answer,
  };
}
function* testDefense({ game, opening, unsafe, played }) {
  const s = opening.reduce(advance, X.initial());
  const analysis = yield* one(s, 0);
  const description = describe(s, analysis);
  const { move, branches, selected } = description;
  const replies = unsafe[move] || [];
  // Only after choose() has committed the move, probe identical hypothetical bad moves
  // for both models. Never feed the annotations or the follow-up scores back into play.
  const probes = [];
  for (const action of X.legal(s)) {
    const name = X.iccs(action),
      wins = unsafe[name];
    if (!wins || wins.includes('terminal')) continue;
    const next = X.play(s, action),
      legal = X.legal(next);
    probes.push({
      name,
      wins,
      legal,
      input: B.windowFor({ state: next, path: [action] }, legal).input,
    });
  }
  const predictions = probes.length ? yield { actor: 0, inputs: probes.map((p) => p.input) } : [];
  const counterReplies = probes.map(({ name, wins, legal }, i) => {
    const ranked = legal
      .map((m, j) => ({ m: X.iccs(m), score: predictions[i].logits[j] }))
      .sort((a, b) => b.score - a.score);
    const rank = ranked.findIndex((item) => wins.includes(item.m)) + 1;
    if (!rank) throw Error('未找到已验证的合法制胜应手');
    return { move: name, rank, top: ranked.slice(0, 3).map((r) => r.m) };
  });
  return {
    counterReplies,
    game,
    ply: opening.length,
    played,
    ...description,
    safeCandidate: branches.some((b) => !unsafe[b.path[0]]),
    badPolicy: !!unsafe[branches[0].path[0]],
    badMove: !!replies.length,
    winningReplies: replies,
    sawReply: replies.includes(branches[selected].path[1]),
  };
}
function* duel(s, initial, pair, side) {
  const moves = [...initial];
  while (true) {
    const legal = X.legal(s),
      ending = X.result(s, legal);
    if (ending)
      return {
        type: 'game',
        pair,
        side,
        opening: initial,
        played: moves,
        ending,
        outcome: ending.winner * side,
      };
    const answer = yield* one(s, s.turn === side ? 0 : 1);
    moves.push(X.iccs(answer.move));
    s = X.play(s, answer.move);
  }
}
function seededOpening(n) {
  let s = X.initial();
  const played = [];
  for (let i = 0; i < n; i++) {
    const moves = X.legal(s);
    if (X.result(s, moves)) break;
    const m = moves[Math.floor(random() * moves.length)];
    played.push(X.iccs(m));
    s = X.play(s, m);
  }
  return { s, played };
}
async function main() {
  const input = readline
    .createInterface({ input: process.stdin, terminal: false })
    [Symbol.asyncIterator]();
  let jobs = [];
  if (mode === 'one') jobs = [sample(opening.reduce(advance, X.initial()), opening)];
  else if (mode === 'defense' || mode === 'forced') {
    const corpus = JSON.parse(require('node:fs').readFileSync(opening[0], 'utf8'));
    jobs = corpus.cases.map(mode === 'defense' ? testDefense : testForced);
  } else if (mode === 'tactics') {
    const corpus = JSON.parse(require('node:fs').readFileSync(opening[0], 'utf8'));
    jobs = Array.from(immediateWins(corpus.games), testWin);
  } else {
    const seen = new Set();
    for (let i = 0; i < pairs; i++) {
      let start;
      do {
        start = seededOpening(i === 0 ? 0 : mode === 'examples' ? 4 + (i % 12) : 4);
      } while (seen.has(start.played.join(' ')));
      seen.add(start.played.join(' '));
      if (mode === 'examples') jobs.push(sample(start.s, start.played));
      else for (const side of [1, -1]) jobs.push(duel(start.s, start.played, i + 1, side));
    }
  }
  // Bound peak batch size even with 3 replies on all five opponent turns.
  const linesPerRoot = Math.max(width, otherWidth) * replies ** Math.floor(depth / 2);
  const groupSize = Math.max(1, Math.floor(4096 / linesPerRoot));
  for (let start = 0; start < jobs.length; start += groupSize) {
    let slots = jobs.slice(start, start + groupSize).map((g) => ({ g }));
    while (slots.length) {
      const batch = [[], []],
        waiting = [];
      for (const slot of slots) {
        const q = slot.g.next(slot.reply);
        if (q.done) {
          console.log(JSON.stringify({ result: q.value }));
          continue;
        }
        const { actor, inputs } = q.value;
        slot.actor = actor;
        slot.start = batch[actor].length;
        slot.count = inputs.length;
        batch[actor].push(...inputs);
        waiting.push(slot);
      }
      if (!waiting.length) break;
      console.log(JSON.stringify({ batch }));
      const line = await input.next();
      if (line.done) throw Error('评测进程断开');
      const answers = JSON.parse(line.value);
      for (const slot of waiting)
        slot.reply = answers[slot.actor].slice(slot.start, slot.start + slot.count);
      slots = waiting;
    }
  }
  process.stdin.destroy();
}
main().catch((err) => {
  console.error(err);
  process.exit(1);
});
