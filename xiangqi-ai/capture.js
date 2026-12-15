// Training labels only. Candidate and reply moves use the actual board orientation.
const X = require('./rules');

function captureTargets(s, moves, anchorSide) {
  if (anchorSide !== 1 && anchorSide !== -1) throw Error('无效的起点行棋方');
  return moves.map((move) => {
    const after = X.play(s, move),
      replies = X.legal(after);
    if (X.result(after, replies)) return [];
    const flags = new Map();
    for (const reply of replies) {
      const square = X.dst(reply);
      if (X.owner(after.board[square]) !== s.turn) continue;
      const taken = X.play(after, reply),
        answers = X.legal(taken);
      const canRecapture = !X.result(taken, answers) && answers.some((m) => X.dst(m) === square);
      // Different attackers can leave different legal recaptures on the same square.
      flags.set(square, (flags.get(square) || 0) | (canRecapture ? 1 : 2));
    }
    // Sparse post-move squares, rotated just like the network's input.
    return Array.from(flags, ([square, bits]) =>
      (anchorSide === 1 ? square : 89 - square) * 4 + bits,
    );
  });
}

module.exports = { captureTargets };
