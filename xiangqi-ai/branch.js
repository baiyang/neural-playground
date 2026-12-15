// The identical model-only decision procedure runs in the offline board and in paired evaluation.
const BranchPlay = (() => {
  const X = typeof module !== 'undefined' && module.exports ? require('./rules') : Xiangqi;
  const WINDOW = 10;
  const best = (xs) => xs.indexOf(Math.max(...xs));
  function board(s, side) {
    return X.tokens(s.turn === side ? s : { ...s, turn: side });
  }
  function input(anchor, s, path, moves = []) {
    if (path.length > WINDOW) throw Error('输入超过 10 着');
    const side = anchor.turn,
      prefix = path.map((m) => X.canonicalMove(m, side));
    while (prefix.length < WINDOW) prefix.push(8100);
    const history = Array((WINDOW + 1) * 4).fill(0);
    for (let i = path.length, p = s; i >= 0; i--, p = p.previous) {
      const features = X.historyContext(p);
      for (let j = 0; j < features.length; j++) history[4 * i + j] = features[j];
    }
    const mobility = moves.length || X.legal(s).length;
    const [, repetitions, quiet, ply] = X.historyContext(s);
    const state = [
      s.turn * side,
      Number(s.checked),
      mobility / 48,
      1 / (1 + mobility),
      repetitions,
      quiet,
      ply,
    ];
    return [
      board(anchor, side),
      board(s, side),
      prefix,
      moves.map((m) => X.canonicalMove(m, side)),
      history,
      state,
    ];
  }
  // The board and the graph parity test must use the same ONNX input shapes.
  async function infer(ort, session, [root, board, prefix, moves, history, state]) {
    const ints = (x) => new ort.Tensor('int32', Int32Array.from(x), [1, x.length]);
    const floats = (x) => new ort.Tensor('float32', Float32Array.from(x), [1, x.length]);
    const out = await session.run({
      root: ints(root),
      board: ints(board),
      prefix: ints(prefix),
      history: floats(history),
      state: floats(state),
      legal: ints(moves.length ? moves : [0]),
    });
    return {
      logits: Array.from(out.policy.data.slice(0, moves.length)),
      value: out.score.data[0],
    };
  }
  // Only deeper training searches shift the anchor. Keep a full ten-ply line in deployment.
  function windowFor(line, moves = []) {
    const path = line.path.slice(-WINDOW);
    let localAnchor = line.state;
    for (const _ of path) localAnchor = localAnchor.previous;
    return { input: input(localAnchor, line.state, path, moves), side: localAnchor.turn };
  }
  function topMoves(moves, logits, count) {
    if (count === 1) return [moves[best(logits)]];
    return moves
      .map((move, i) => ({ move, logit: logits[i] }))
      .sort((a, b) => b.logit - a.logit)
      .slice(0, count)
      .map(({ move }) => move);
  }
  const limits = { width: 10, depth: 10, replies: 3 };
  function* choose(anchor, width = 4, depth = 3, replies = 1) {
    if (!Number.isInteger(width) || width < 1 || width > 10) throw Error('候选数须在 1～10 之间');
    if (!Number.isInteger(depth) || depth < 1 || depth > limits.depth)
      throw Error('每个候选须推演 1～10 着');
    if (!Number.isInteger(replies) || replies < 1 || replies > limits.replies)
      throw Error('每次须考虑 1～3 种对手应手');
    const legal = X.legal(anchor);
    if (X.result(anchor, legal)) throw Error('局面已终结');
    const [root] = yield [input(anchor, anchor, [], legal)];
    const groups = topMoves(legal, root.logits, width).map((move) => ({ move, leaves: [] }));
    let frontier = groups.map((group) => ({
      group,
      path: [group.move],
      state: X.play(anchor, group.move),
    }));
    while (frontier.length) {
      const active = [];
      for (const line of frontier) {
        const moves = X.legal(line.state),
          ending = X.result(line.state, moves);
        if (ending || line.path.length === depth) line.group.leaves.push({ ...line, ending });
        else active.push({ line, moves });
      }
      if (!active.length) break;
      const predictions = yield active.map(({ line, moves }) => windowFor(line, moves).input);
      frontier = active.flatMap(({ line, moves }, i) => {
        const count = line.state.turn === anchor.turn ? 1 : replies;
        return topMoves(moves, predictions[i].logits, count).map((move) => ({
          group: line.group,
          path: [...line.path, move],
          state: X.play(line.state, move),
        }));
      });
    }
    const windows = groups.flatMap(({ leaves }) => leaves.map((leaf) => windowFor(leaf)));
    const values = yield windows.map((window) => window.input);
    let index = 0;
    const branches = groups.map(({ move, leaves }) => {
      const lines = leaves.map(({ path, ending }) => {
        const score = values[index].value * windows[index].side * anchor.turn;
        index++;
        return { path, score, ending };
      });
      // The AI follows one continuation per position. Taking the minimum over complete lines
      // applies the worst considered response at every opponent turn.
      const score = Math.min(...lines.map((line) => line.score));
      const critical = lines.findIndex((line) => line.score === score);
      return { move, ...lines[critical], lines, critical };
    });
    const selected = best(branches.map((line) => line.score));
    return { move: branches[selected].move, selected, branches, depth, replies };
  }
  return { WINDOW, input, infer, windowFor, choose, best, limits };
})();
if (typeof module !== 'undefined') module.exports = BranchPlay;
