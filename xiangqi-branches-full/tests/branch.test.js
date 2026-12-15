const test = require('node:test'),
  assert = require('node:assert/strict');
const X = require('../rules'),
  B = require('../branch');
test('legal move counts from the starting position', () => {
  function perft(s, d) {
    const moves = X.legal(s);
    return d === 1 ? moves.length : moves.reduce((a, m) => a + perft(X.play(s, m), d - 1), 0);
  }
  assert.deepEqual(
    [1, 2, 3, 4].map((d) => perft(X.initial(), d)),
    [44, 1920, 79666, 3290240],
  );
});
for (const side of [1, -1])
  test('every prefix is legal and all branch scores use the root side ' + side, () => {
    let root = X.initial();
    if (side === -1) root = X.play(root, X.legal(root)[2]);
    const g = B.choose(root, 4);
    let q = g.next();
    const calls = [];
    while (!q.done) {
      const values = q.value.map(([anchored, current, prefix, ids, history], i) => {
        assert.deepEqual(anchored, X.tokens(root));
        let s = root;
        const context = [...X.historyContext(s)];
        const moves = prefix.filter((m) => m !== 8100).map((m) => X.canonicalMove(m, side));
        for (const m of moves) {
          assert.ok(X.legal(s).includes(m));
          s = X.play(s, m);
          context.push(...X.historyContext(s));
        }
        while (context.length < 44) context.push(0);
        assert.deepEqual(history, context);
        assert.deepEqual(current, X.tokens({ ...s, turn: side }));
        if (ids.length)
          assert.deepEqual(
            ids,
            X.legal(s).map((m) => X.canonicalMove(m, side)),
          );
        calls.push({ moves, ids });
        return { logits: ids.map((_, j) => -Math.abs(j - i)), value: [-0.2, 0.1, -0.4, 0.7][i] };
      });
      q = g.next(values);
    }
    const answer = q.value;
    assert.equal(answer.selected, 3);
    assert.equal(answer.move, answer.branches[3].path[0]);
    assert.equal(new Set(answer.branches.map((b) => b.path[0])).size, 4);
    for (const b of answer.branches) {
      assert.equal(b.path.length, 3);
      for (let count = 1; count <= 3; count++)
        assert.ok(
          calls.some((c) => JSON.stringify(c.moves) === JSON.stringify(b.path.slice(0, count))),
        );
    }
  });
test('a candidate that ends the game has no invented reply or continuation', () => {
  const s = X.position([
    '....k....',
    'R........',
    '........R',
    '.........',
    '....P....',
    '.........',
    '.........',
    '.........',
    '.........',
    '....K....',
  ]);
  const legal = X.legal(s),
    mate = legal.find((m) => {
      const child = X.play(s, m);
      return X.result(child, X.legal(child))?.winner === 1;
    });
  assert.notEqual(mate, undefined);
  const gen = B.choose(s, 2);
  let q = gen.next();
  while (!q.done)
    q = gen.next(
      q.value.map(([, board, path, ids]) => ({
        logits: ids.map((m) => (path[0] === 8100 && m === mate ? 99 : 0)),
        value: path[0] === mate ? 0.7 : 0.1,
      })),
    );
  assert.deepEqual(q.value.branches[q.value.selected].path, [mate]);
});
test('the same board distinguishes its first, second and third occurrence', () => {
  let s = X.initial();
  const start = s.key;
  for (let i = 0; i < 3; i++) {
    assert.equal(s.key, start);
    assert.deepEqual(X.historyContext(s), [1, i / 2, (4 * i) / 120, (4 * i) / 320]);
    if (i === 2) break;
    for (const text of ['b0a2', 'b9a7', 'a2b0', 'a7b9']) {
      const move = X.legal(s).find((m) => X.iccs(m) === text);
      assert.notEqual(move, undefined);
      s = X.play(s, move);
    }
  }
  assert.equal(X.result(s, X.legal(s)).winner, 0);
});

test('a sixth ply branches again and all leaf values are mapped back to the first mover', () => {
  const s = X.play(
    X.initial(),
    X.legal(X.initial()).find((m) => X.iccs(m) === 'b2e2'),
  );
  const gen = B.choose(s, 2, 6, 2);
  let q = gen.next();
  let leafInputs;
  while (!q.done) {
    const valuePass = q.value.every((input) => input[3].length === 0);
    if (valuePass) leafInputs = q.value;
    q = gen.next(
      q.value.map(([, , , ids], i) => ({
        logits: ids.map((_, j) => -j),
        value: (i + 1) / 20,
      })),
    );
  }
  const { branches, move } = q.value;
  assert.equal(branches.length, 2);
  let index = 0;
  for (const branch of branches) {
    assert.equal(branch.lines.length, 8);
    assert.equal(new Set(branch.lines.map((line) => line.path.join(','))).size, 8);
    for (const { path, score } of branch.lines) {
      assert.equal(path.length, 6);
      let state = s;
      for (const move of path) state = X.play(state, move);
      assert.deepEqual(leafInputs[index], B.input(s, state, path));
      assert.equal(score, ++index / 20);
    }
    assert.equal(branch.score, Math.min(...branch.lines.map((line) => line.score)));
    assert.equal(branch.lines[branch.critical].score, branch.score);
  }
  assert.equal(move, branches[1].move);
});
