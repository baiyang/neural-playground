"""Verify genuine conditional branches, browser/PyTorch parity, and mid-game weight updates."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlencode

import torch
from playwright.sync_api import sync_playwright

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from evaluate import evaluate
from export import publish


def diverse(example):
    lines = [b["path"] for b in example["branches"]]
    return (
        all(len(b) == 3 for b in lines)
        and len({b[1] for b in lines}) >= 2
        and len({b[2] for b in lines}) >= 2
    )


def verify_controls(page, board):
    results = []
    for depth, replies in [(3, 1), (3, 2), (6, 2), (6, 1), (10, 1), (3, 3)]:
        page.goto(board.as_uri())
        page.wait_for_function("!!session || !!error")
        assert not page.evaluate("error")
        assert [page.locator(f"#{key}").input_value() for key in ("width", "depth", "replies")] == [
            "4",
            "3",
            "1",
        ]
        page.select_option("#depth", str(depth))
        page.select_option("#replies", str(replies))
        page.locator("[data-square=b2]").click()
        page.locator("[data-square=e2]").click()
        page.wait_for_function("records.length === 2 || !!error")
        assert not page.evaluate("error")
        report = page.evaluate("""async () => {
          const r = records.at(-1), a = r.analysis, root = states[1];
          const results = [];
          for (const [i, group] of a.branches.entries()) {
            const element = document.querySelectorAll('#lines details')[i];
            element.open = true;
            await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
            const lines = [];
            for (const line of group.lines) {
              let at = root;
              for (const move of line.path) {
                const legal = X.legal(at);
                if (X.result(at, legal) || !legal.includes(move)) throw Error('unexpected move');
                at = X.play(at, move);
              }
              if (!line.ending && line.path.length !== a.depth) throw Error('unexpected length');
              let side = at;
              for (let j = 0; j < Math.min(10, line.path.length); j++) side = side.previous;
              const [{value}] = await evaluate([B.input(side, at, line.path.slice(-10))]);
              if (Math.abs(side.turn * root.turn * value - line.score) > 1e-6)
                throw Error('leaf score uses the wrong perspective');
              lines.push({ moves: line.path.map(X.iccs), length: line.path.length, score: line.score });
            }
            const min = Math.min(...lines.map(l => l.score));
            if (min !== group.score || lines[group.critical].score !== min)
              throw Error('candidate score is not the minimum');
            if (element.querySelectorAll('.branch-line').length !== lines.length ||
                Number(element.querySelector('.critical .score').title) !== min ||
                Number(element.querySelector('summary .score').title) !== min ||
                element.classList.contains('picked') !== (i === a.selected))
              throw Error('rendered branches differ from the move decision');
            results.push({ move: X.iccs(group.move), score: group.score, lines });
          }
          if (a.branches[a.selected].score !== Math.max(...a.branches.map(g => g.score))
              || r.move !== a.branches[a.selected].move) throw Error('unexpected played move');
          return { depth: a.depth, replies: a.replies, round: r.model.round,
                   move: X.iccs(r.move), groups: results };
        }""")
        assert (report["depth"], report["replies"], len(report["groups"])) == (depth, replies, 4)
        results.append(report)
    assert sum(len(g["lines"]) for g in results[1]["groups"]) > 4
    assert max(l["length"] for g in results[2]["groups"] for l in g["lines"]) == 6
    assert sum(len(g["lines"]) for g in results[2]["groups"]) > sum(
        len(g["lines"]) for g in results[3]["groups"]
    )
    assert max(l["length"] for g in results[4]["groups"] for l in g["lines"]) == 10
    assert sum(len(g["lines"]) for g in results[5]["groups"]) > 4
    # A link restoring the reported game must trigger the same reply as clicking the cannon.
    page.goto(board.as_uri() + "?moves=b2e2")
    page.wait_for_function("records.length === 2 || !!error")
    assert not page.evaluate("error")
    assert page.evaluate("records.map(r=>X.iccs(r.move))") == ["b2e2", results[0]["move"]]
    assert page.locator("#retry").is_hidden()
    assert "轮到你" in page.locator("#status").inner_text()
    return results


def verify(args):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp)
        weights = d / "chosen.pt"
        weights.write_bytes(args.weights.read_bytes())
        study = evaluate(weights, None, "examples", 4, 48, 710731, [], "cpu")
        group = [item for item in study["examples"] if diverse(item)]
        # Prefer a compact example in which the value head overrules the root's top policy candidate.
        best = min(
            group or study["examples"], key=lambda e: (e["selected"] == 0, len(e["opening"]))
        )
        examples = [best]
        other = next((e for e in study["examples"] if e["side"] == -best["side"]), None)
        if other:
            examples.append(other)
        page_file = d / "board.html"
        publish(weights, page_file)
        if args.published:
            for path in (page_file, d / "weights.js", d / "weights.pt"):
                assert (args.published / path.name).read_bytes() == path.read_bytes(), (
                    f"发布文件和当前源码、权重不一致：{path.name}"
                )
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=args.chrome)
            ctx = browser.new_context(offline=True, viewport={"width": 1140, "height": 880})
            page = ctx.new_page()
            faults = []
            remote = []
            page.on("pageerror", lambda err: faults.append(str(err)))
            page.on(
                "request",
                lambda r: remote.append(r.url) if r.url.startswith(("https:", "http:")) else None,
            )
            for e in examples:
                page.goto(page_file.as_uri() + "?" + urlencode({"moves": " ".join(e["opening"])}))
                page.wait_for_function("!!records.at(-1)?.analysis || !!error")
                assert not page.evaluate("error")
                data = page.evaluate("""() => {
                  const record=records.at(-1);
                  return {move:X.iccs(record.move), selected:record.analysis.selected, model:record.model.sha256,
                          lines:record.analysis.branches.map(b=>[b.path.map(X.iccs),b.score])};
                }""")
                assert data["model"] == study["model"]["sha256"]
                assert data["move"] == e["move"] and data["selected"] == e["selected"]
                assert e["selected"] == max(
                    range(len(e["branches"])), key=lambda i: e["branches"][i]["score"]
                )
                for (path, score), target in zip(data["lines"], e["branches"], strict=True):
                    assert path == target["path"] and abs(score - target["score"]) < 2e-5
                assert (
                    page.locator("#lines details").count() == len(e["branches"])
                    and page.locator("#lines details.picked").count() == 1
                )
            # Exercise the same browser model on all held-out openings, including both colors.
            all_lines = page.evaluate(
                """async openings => {
              const rows = [];
              for (const opening of openings) {
                let s=X.initial();
                for (const text of opening) {
                  const m=X.legal(s).find(move=>X.iccs(move)===text);
                  s=X.play(s,m);
                }
                const a=await decide(s,4);
                rows.push({move:X.iccs(a.move),
                  lines:a.branches.map(b=>[b.path.map(X.iccs),b.score])});
              }
              return rows;
            }""",
                [e["opening"] for e in study["examples"]],
            )
            max_error = 0.0
            for result, expected in zip(all_lines, study["examples"], strict=True):
                assert result["move"] == expected["move"], expected["opening"]
                for (path, score), b in zip(result["lines"], expected["branches"], strict=True):
                    assert path == b["path"], expected["opening"]
                    max_error = max(max_error, abs(score - b["score"]))
            assert max_error < 2e-5, max_error
            # Ten candidates must use the same real decision pipeline and preserve the current game.
            checked = page.evaluate("""async () => {
              const s=X.initial(), a=await decide(s,10);
              return {size:a.branches.length,best:a.move===a.branches[a.selected].path[0],
                      max:a.branches[a.selected].score===Math.max(...a.branches.map(b=>b.score))};
            }""")
            assert checked == {"size": 10, "best": True, "max": True}
            with page.expect_download() as result:
                page.locator("#save").click()
            downloaded = json.loads(Path(result.value.path()).read_text())
            last = downloaded["plies"][-1]
            assert last["move"] == last["branches"][last["selected"]]["path"][0]
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
            controls = verify_controls(page, page_file)
            assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
            if args.earlier:
                page.close()
                publish(args.earlier, page_file)
                page = ctx.new_page()
                page.on("pageerror", lambda err: faults.append(str(err)))
                page.on(
                    "request",
                    lambda r: (
                        remote.append(r.url) if r.url.startswith(("https:", "http:")) else None
                    ),
                )
                page.goto(page_file.as_uri())
                page.wait_for_function("!!session || !!error")
                page.locator("[data-square=b2]").click()
                page.locator("[data-square=e2]").click()
                page.wait_for_function("records.length===2 || !!error")
                previous = page.evaluate("records.map(r=>r.move)")
                old_id = page.evaluate("records[1].model.sha256")
                assert old_id != study["model"]["sha256"]
                publish(weights, page_file)
                page.evaluate(
                    "() => {const m=X.legal(current())[0];pick(X.src(m));pick(X.dst(m));}"
                )
                page.wait_for_function("records.length===4 || !!error")
                assert page.evaluate("records.slice(0,2).map(r=>r.move)") == previous
                assert page.evaluate("records[3].model.sha256") == study["model"]["sha256"]
                page.locator("#undo").click()
                assert page.evaluate("records.length===2 && current().turn===human")
            assert not faults and not remote, (faults, remote)
            browser.close()
        result = {
            **study["model"],
            "candidateCount": 4,
            "testedPositions": len(study["examples"]),
            "positionsWithDifferentRepliesAndContinuations": len(group),
            "positionsWithDifferentReplies": sum(
                len({b["path"][1] for b in e["branches"] if len(b["path"]) > 1}) >= 2
                for e in study["examples"]
            ),
            "positionsWhereValueChangedTopCandidate": sum(
                e["selected"] != 0 for e in study["examples"]
            ),
            "example": best,
            "browserMatchesPyTorch": True,
            "maxScoreError": max_error,
            "openingControlChecks": [
                {
                    "depth": r["depth"],
                    "opponentReplies": r["replies"],
                    "lines": sum(len(g["lines"]) for g in r["groups"]),
                    "maxLength": max(l["length"] for g in r["groups"] for l in g["lines"]),
                    "played": r["move"],
                }
                for r in controls
            ],
        }
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=PROJECT / "latest/weights.pt")
    p.add_argument("--published", type=Path, help="校验实际发布目录中的棋盘和权重")
    p.add_argument("--earlier", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--chrome")
    verify(p.parse_args())
