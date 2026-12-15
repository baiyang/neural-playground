const fs = require('node:fs'),
  z = require('node:zlib'),
  crypto = require('node:crypto'),
  assert = require('node:assert/strict'),
  ort = require('onnxruntime-web');
const B = require('../branch'),
  X = require('../rules');
const sha = (x) => crypto.createHash('sha256').update(x).digest('hex');
const f = process.argv[2] || 'selfplay/evaluation/';
const cases = JSON.parse(fs.readFileSync(f + 'onnx-examples.json'));
const meta = JSON.parse(
  fs
    .readFileSync(process.argv[3] || 'latest/weights.js', 'utf8')
    .split('branchXiangqiWeights=')[1]
    .trim()
    .replace(/;$/, ''),
);
const model = z.gunzipSync(Buffer.from(meta.graph, 'base64'));
assert.equal(cases.model.sha256, meta.sha256);
assert.equal(meta.sha256, sha(fs.readFileSync(process.argv[4] || 'latest/weights.pt')));
assert.equal(sha(model), meta.graphSha256);
ort.env.wasm.numThreads = 1;
(async () => {
  const sess = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
  const run = (input) => B.infer(ort, sess, input);
  const totalPaths = cases.examples.reduce((n, ex) => n + ex.branches.length, 0);
  let maxScoreError = 0,
    paths = 0,
    checkedLines = 0,
    moves = 0,
    differences = [];
  for (const ex of cases.examples) {
    let s = X.initial();
    for (const text of ex.opening) {
      const n = X.legal(s).find((m) => X.iccs(m) === text);
      assert.notEqual(n, undefined);
      s = X.play(s, n);
    }
    const g = B.choose(s, cases.width, cases.depth, cases.replies);
    let q = g.next();
    while (!q.done) {
      const ans = [];
      for (const req of q.value) ans.push(await run(req));
      q = g.next(ans);
    }
    moves += Number(X.iccs(q.value.move) === ex.move);
    for (const [i, line] of q.value.branches.entries()) {
      if (line.path.map(X.iccs).join() !== ex.branches[i].path.join()) {
        const o = line.path.map(X.iccs),
          p = ex.branches[i].path;
        let k = 0,
          st = s;
        while (o[k] === p[k] && k < o.length) {
          st = X.play(st, line.path[k]);
          k++;
        }
        const legal = X.legal(st);
        const input = B.windowFor({ state: st, path: line.path.slice(0, k) }, legal).input;
        const scores = (await run(input)).logits;
        const diff = {
          open: ex.opening,
          leaf: i,
          selected: i === ex.selected,
          onnx: o,
          pytorch: p,
          delta: Math.abs(
            scores[legal.findIndex((m) => X.iccs(m) === o[k])] -
              scores[legal.findIndex((m) => X.iccs(m) === p[k])],
          ),
        };
        differences.push(diff);
        console.log(diff);
        continue;
      }
      paths++;
      const expectedLines = ex.branches[i].lines || [ex.branches[i]];
      assert.equal(line.lines.length, expectedLines.length);
      for (const [index, leaf] of line.lines.entries()) {
        assert.deepEqual(leaf.path.map(X.iccs), expectedLines[index].path);
        maxScoreError = Math.max(maxScoreError, Math.abs(leaf.score - expectedLines[index].score));
        checkedLines++;
      }
      maxScoreError = Math.max(maxScoreError, Math.abs(line.score - ex.branches[i].score));
    }
  }
  await sess.release();
  const report = {
    round: meta.round,
    sha256: meta.sha256,
    graphSha256: meta.graphSha256,
    positions: cases.examples.length,
    matchedMoves: moves,
    totalPaths,
    checkedLines,
    matchedPaths: paths,
    maxScoreError,
    differences,
  };
  console.log(report);
  fs.writeFileSync(f + 'onnx-verified-' + meta.round + '.json', JSON.stringify(report));
  assert.equal(moves, cases.examples.length);
  assert.equal(paths, totalPaths);
  assert.ok(maxScoreError < 2e-5);
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
