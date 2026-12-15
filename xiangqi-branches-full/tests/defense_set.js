// Evaluation only. Label every distinct reference-side board before seeing any test predictions.
const fs = require('node:fs'),
  crypto = require('node:crypto'),
  X = require('../rules');
function reply(s, m) {
  const child = X.play(s, m);
  const legal = X.legal(child);
  const end = X.result(child, legal);
  if (end) return end.winner === -s.turn ? ['terminal'] : [];
  return legal.filter((r) => !X.legal(X.play(child, r)).length).map(X.iccs);
}
function prepare(source) {
  const corpus = JSON.parse(source);
  const seen = new Set();
  const cases = [];
  let actualErrors = 0;
  for (const [index, game] of corpus.games.entries()) {
    let s = X.initial();
    for (const [ply, action] of game.played.entries()) {
      const legal = X.legal(s);
      const played = legal.find((m) => X.iccs(m) === action);
      if (played === undefined || X.result(s, legal)) throw Error('非法棋谱');
      if (
        ply >= (game.opening?.length ?? 8) &&
        (!game.side || s.turn === game.side) &&
        !seen.has(s.key)
      ) {
        seen.add(s.key);
        const unsafe = {};
        for (const m of legal) {
          const refutations = reply(s, m);
          if (refutations.length) unsafe[X.iccs(m)] = refutations;
        }
        const count = Object.keys(unsafe).length;
        if (count && count < legal.length) {
          if (unsafe[action]) actualErrors++;
          cases.push({
            game: index + 1,
            opening: game.played.slice(0, ply),
            unsafe,
            played: action,
          });
        }
      }
      s = X.play(s, played);
    }
    if (X.result(s, X.legal(s))?.winner !== game.ending.winner) throw Error('结果不符');
  }
  if (!cases.length) throw Error('缺少可用防守题');
  return {
    sha256: crypto.createHash('sha256').update(source).digest('hex'),
    model: corpus.model,
    opponent: corpus.opponent,
    sourceGames: corpus.games.length,
    boards: seen.size,
    actualErrors,
    cases,
  };
}
const [input, output] = process.argv.slice(2);
const { cases, ...summary } = prepare(fs.readFileSync(input));
fs.writeFileSync(output, JSON.stringify({ ...summary, cases }));
console.log({ ...summary, positions: cases.length });
