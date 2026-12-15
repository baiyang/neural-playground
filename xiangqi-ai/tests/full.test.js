const test = require('node:test');
const assert = require('node:assert/strict');
const X = require('../rules');
const B = require('../branch');
const { teacher, counterfactual, datum } = require('../training');

function drive(g, fn) {
  let step = g.next();
  while (!step.done) step = g.next(fn(step.value));
  return step.value;
}
const even = ([, , , legal]) => ({ logits: legal.map(() => 0), value: 0 });

test('the entire ten-ply prefix reaches both the teacher and the offline score', () => {
  const root = X.initial();
  const inputs = [];
  const result = drive(B.choose(root, 2, 10, 1), (batch) =>
    batch.map((row) => {
      if (!row[3].length) inputs.push(row);
      return even(row);
    }),
  );
  assert.equal(inputs.length, 2);
  for (const [i, line] of result.branches.entries()) {
    assert.equal(line.path.length, 10);
    assert.deepEqual(inputs[i][0], X.tokens(root));
    assert.deepEqual(inputs[i][2], line.path);
    assert.equal(inputs[i][4].length, 44);
    const at = line.path.reduce((s, m) => X.play(s, m), root);
    const searchInputs = [];
    const t = drive(teacher(at, line.path, 1), (row) => {
      searchInputs.push(row);
      return even(row);
    });
    assert.deepEqual(searchInputs[0], B.input(root, at, line.path, X.legal(at)));
    const stored = datum(root, at, line.path, t, 0);
    assert.deepEqual(stored.slice(0, 6), searchInputs[0]);
    assert.equal(stored[6].length, X.legal(at).length);
    assert.ok(stored[6].some((n) => n > 0));
    assert.deepEqual(searchInputs[1][0], X.tokens(X.play(root, line.path[0])));
    assert.equal(searchInputs[1][2].length, 10);
  }
});

test('at normal budget a low-prior opening move is also explored', () => {
  const s = X.initial(),
    res = drive(teacher(s, [], 160), (row) => {
      const out = even(row);
      out.logits[0] = 30;
      out.logits[out.logits.length - 1] = -50;
      return out;
    });
  assert.equal(res.visits, 160);
  assert.equal(res.counts.filter((x) => x > 0).length, 44);
  assert.equal(res.tactics.filter((x) => x === null).length, 0);
});

test('counterfactual targets cover every depth, with separate replies and later forks', () => {
  const root = X.initial(),
    first = X.legal(root).find((m) => X.iccs(m) === 'b2e2');
  for (let depth = 1; depth <= 10; depth++) {
    const { leaves, positions, visits } = drive(
      counterfactual(root, first, depth, 3, [], null, 2),
      even,
    );
    assert.equal(leaves.length, depth === 1 ? 1 : depth < 4 ? 3 : 4);
    assert.equal(new Set(leaves.map((x) => x[2][1])).size, depth === 1 ? 1 : 3);
    assert.equal(new Set(leaves.map((x) => x[2].join(','))).size, leaves.length);
    assert.equal(visits, positions.length * 2);
    for (const row of leaves) {
      const moves = row[2].filter((x) => x !== 8100);
      assert.equal(moves.length, depth);
      let at = root;
      for (const m of moves) {
        assert.ok(X.legal(at).includes(m));
        at = X.play(at, m);
      }
      assert.deepEqual(row.slice(0, 6), B.input(root, at, moves, X.legal(at)));
      assert.equal(
        row[6].reduce((s, v) => s + v, 0),
        2,
      );
    }
  }
});
