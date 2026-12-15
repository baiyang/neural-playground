const test = require('node:test');
const assert = require('node:assert/strict');
const X = require('../rules');
const B = require('../branch');
const { teacher, datum } = require('../training');

// These small positions test label semantics only. No test file is read in self-play.
const position = (defend = false) =>
  X.position(
    [
      defend ? 'r...k....' : '....k....',
      'R........',
      '........R',
      '.........',
      '....P....',
      '.........',
      '.........',
      '.........',
      '.........',
      '....K....',
    ],
    defend ? -1 : 1,
  );
const move = (s, name) => X.legal(s).find((m) => X.iccs(m) === name);
function run(g, prediction) {
  let q = g.next();
  while (!q.done) q = g.next(prediction(q.value));
  return q.value;
}

test('training recognizes a mate even when the network puts it last', () => {
  const s = position(),
    mate = move(s, 'i7i9');
  const outcome = run(teacher(s, [], 1), ([, , , moves]) => ({
    logits: moves.map((m) => (m === mate ? -100 : 0)),
    value: -0.8,
  }));
  assert.equal(outcome.solved, 1);
  assert.equal(outcome.moves[B.best(outcome.counts)], mate);
  assert.equal(outcome.tactics[outcome.moves.indexOf(mate)], 1);
  const end = X.play(s, mate),
    result = X.result(end, X.legal(end));
  const fromWinner = datum(s, end, [mate], null, 1, result);
  const fromLoser = datum(end, end, [], null, -1, result);
  assert.equal(fromWinner[8], 1);
  assert.equal(fromLoser[8], 3);
  assert.equal(fromWinner[5][0], -1);
  assert.equal(fromLoser[5][0], 1);
  assert.equal(fromWinner[5][2], 0);
});

test('training excludes every verified immediate loss when an escape exists', () => {
  const s = position(true),
    safe = move(s, 'a9a8');
  const answer = run(teacher(s, [], 4, false, true), ([, , , moves]) => ({
    logits: moves.map((m) => (m === X.canonicalMove(safe, -1) ? -100 : 0)),
    value: 0,
  }));
  assert.equal(answer.moves[B.best(answer.counts)], safe);
  for (const [i, m] of answer.moves.entries()) {
    assert.equal(answer.tactics[i], m === safe ? 0 : -1);
    assert.equal(answer.counts[i] > 0, m === safe);
  }
});

test('the training policy window rolls like offline inference and untested replies stay unknown', () => {
  const s = X.initial();
  const path = [];
  let end = s;
  for (const name of ['b2e2', 'b9c7', 'b0c2']) {
    path.push(move(end, name));
    end = X.play(end, path.at(-1));
  }
  let calls = 0;
  const target = run(teacher(end, path, 1), (input) => {
    if (!calls) assert.deepEqual(input, B.windowFor({ state: end, path }, X.legal(end)).input);
    assert.equal(input[2].length, 10);
    assert.equal(input[2][4], 8100);
    calls++;
    return { logits: input[3].map(() => 0), value: 0.4 };
  });
  assert.equal(calls, 2);
  assert.ok(target.tactics.includes(null));
  // The prefix starts with Red, while this search root belongs to Black.
  assert.equal(target.estimate, -0.4);
});

test('a finished branch still receives the actual model value with no forced override', () => {
  const s = position(),
    mate = move(s, 'i7i9'),
    other = move(s, 'a8a7');
  const result = run(B.choose(s, 2, 1), (batch) =>
    batch.map(([, , prefix, ids]) => ({
      logits: ids.map((m) => (m === mate ? 10 : m === other ? 5 : 0)),
      value: prefix[0] === mate ? -0.4 : 0.15,
    })),
  );
  assert.equal(result.branches[0].ending.winner, 1);
  assert.equal(result.branches[0].score, -0.4);
  assert.equal(result.move, other);
  assert.equal(result.branches[1].score, 0.15);
});

test('the opening cannon-for-horse exchange permits recapture but no immediate win', () => {
  const initial = X.initial(),
    root = X.play(initial, move(initial, 'b2e2'));
  const cannon = move(root, 'h7h0'),
    after = X.play(root, cannon);
  const take = move(after, 'i0h0');
  assert.equal(X.name(after.board[X.dst(take)]), '炮');
  assert.equal(X.legal(after).length, 33);
  assert.equal(
    X.legal(after).some((r) => {
      const at = X.play(after, r);
      return X.result(at, X.legal(at))?.winner === after.turn;
    }),
    false,
  );
  const target = run(teacher(root, [], 1, false, true), (input) => ({
    logits: input[3].map(() => 0),
    value: 0,
  }));
  assert.equal(target.tactics[target.moves.indexOf(cannon)], 0);
});
