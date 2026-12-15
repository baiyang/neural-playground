const test = require('node:test');
const assert = require('node:assert/strict');
const X = require('../rules');
const { captureTargets } = require('../capture');

const index = (name) => (9 - Number(name[1])) * 9 + 'abcdefghi'.indexOf(name[0]);
function position(pieces) {
  const board = Array(90).fill('.');
  for (const [name, piece] of Object.entries(pieces)) board[index(name)] = piece;
  return X.position(board.join('').match(/.{9}/g));
}
function move(s, text) {
  const m = X.legal(s).find((m) => X.iccs(m) === text);
  assert.notEqual(m, undefined, text);
  return m;
}
const play = (s, text) => X.play(s, move(s, text));
const code = (name, flags) => index(name) * 4 + flags;

test('opening cannon exchange labels both exposed pieces in the anchor perspective', () => {
  const s = play(X.initial(), 'b2e2'),
    cannon = move(s, 'h7h0'),
    after = X.play(s, cannon);
  assert.equal(X.name(after.board[index('h0')]), '炮');
  assert.ok(X.legal(play(after, 'i0h0')).every((m) => X.dst(m) !== index('h0')));
  const [red] = captureTargets(s, [cannon], 1),
    [black] = captureTargets(s, [cannon], -1);
  assert.deepEqual(new Set(red), new Set([code('e6', 2), code('h0', 2)]));
  assert.deepEqual(new Set(black), new Set([code('e3', 2), code('b9', 2)]));
  assert.equal(s.turn, -1);
});

const rooks = () => position({ e0: 'K', d9: 'k', a9: 'r', a3: 'R', a0: 'R' });

test('separate labels for an uncovered rook, a protected moved rook and no capture', () => {
  const s = rooks();
  const moves = ['a3b3', 'a3a4', 'a3a9'].map((name) => move(s, name));
  assert.deepEqual(captureTargets(s, moves, 1), [[code('a0', 2)], [code('a4', 1)], []]);
  assert.deepEqual(captureTargets(s, [], 1), []);
});

test('a pinned rook cannot legally recapture even with a clear path', () => {
  const s = position({ e0: 'K', d9: 'k', e8: 'r', e1: 'R', a1: 'N', a8: 'r', i3: 'P' });
  const taken = play(play(s, 'i3i4'), 'a8a1');
  assert.ok(!X.legal(taken).map(X.iccs).includes('e1a1'));
  const [risks] = captureTargets(s, [move(s, 'i3i4')], 1);
  assert.deepEqual(new Set(risks), new Set([code('a1', 2), code('e1', 1)]));
});

test('a pinned opposing rook poses no capture threat until the candidate removes the pin', () => {
  const s = position({ e9: 'k', d0: 'K', e8: 'r', e1: 'R', a8: 'N', i3: 'P' });
  const risks = captureTargets(s, [move(s, 'i3i4'), move(s, 'e1f1')], 1);
  assert.deepEqual(risks, [[code('e1', 2)], [code('a8', 2)]]);
});

test('two attackers can leave different recaptures for the same horse', () => {
  const s = position({ e0: 'K', d9: 'k', e2: 'r', e1: 'A', f2: 'N', i2: 'r', g3: 'P' });
  const after = play(s, 'g3g4');
  assert.ok(X.legal(play(after, 'e2f2')).map(X.iccs).includes('e1f2'));
  assert.ok(!X.legal(play(after, 'i2f2')).map(X.iccs).includes('e1f2'));
  const [risks] = captureTargets(s, [move(s, 'g3g4')], 1);
  assert.deepEqual(new Set(risks), new Set([code('e1', 1), code('f2', 3)]));
  assert.equal(risks.length, 2);
});

test('the move limit ends play even when pieces could still move geometrically', () => {
  const s = rooks(),
    m = move(s, 'a3a4');
  assert.deepEqual(captureTargets({ ...s, ply: 319 }, [m], 1), [[]]);
  assert.deepEqual(captureTargets({ ...s, ply: 318 }, [m], 1), [[code('a4', 2)]]);
});
