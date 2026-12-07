const dom = id => document.getElementById(id);
const pieceNames = ["", "帥", "仕", "相", "傌", "俥", "炮", "兵", "", "將", "士", "象", "馬", "車", "砲", "卒"];
const moveNames = ["", "帅", "仕", "相", "马", "车", "炮", "兵", "", "将", "士", "象", "马", "车", "炮", "卒"];
const numerals = "〇一二三四五六七八九";
const files = "ABCDEFGHI";
const stateHistory = [];
const cells = [];
let engine, worker, computerReady = false, game, legal, result;
let human = 1, selected = -1, focus = 85, token = 0, pending = false, error = null;
let analysis = null;

function squareName(square) {
    return files[square % 9] + (Math.floor(square / 9) + 1);
}

function sideName(side) { return side === 1 ? "红方" : "黑方"; }

function moveName(before, move) {
    const from = Math.floor(move / 90), to = move % 90;
    const piece = before.board[from];
    const sameFile = before.board.filter((value, index) => value === piece && index % 9 === from % 9);
    if (sameFile.length > 1) return moveNames[piece] + " " + squareName(from) + " → " + squareName(to);
    const number = n => before.side === 1 ? numerals[n] : String(n);
    const file = n => number(before.side === 1 ? 9 - n % 9 : n % 9 + 1);
    const delta = Math.floor(to / 9) - Math.floor(from / 9);
    if (!delta) return moveNames[piece] + file(from) + "平" + file(to);
    return moveNames[piece] + file(from) + (delta * before.side < 0 ? "进" : "退") +
        (from % 9 === to % 9 ? number(Math.abs(delta)) : file(to));
}

function presentPoint(index) { return human === 1 ? index : 89 - index; }

function paintLines() {
    const canvas = dom("board-lines");
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const x = c => (c + .5) * width / 9, y = r => (r + .5) * height / 10;
    const line = (c, r, cc, rr) => {
        ctx.moveTo(x(c), y(r));
        ctx.lineTo(x(cc), y(rr));
    };
    ctx.strokeStyle = "#815936";
    ctx.lineWidth = 1.15;
    ctx.beginPath();
    for (let r = 0; r < 10; r++) line(0,r,8,r);
    for (let c = 0; c < 9; c++) {
        if (c === 0 || c === 8) line(c,0,c,9);
        else {
            line(c,0,c,4);
            line(c,5,c,9);
        }
    }
    line(3,0,5,2); line(5,0,3,2); line(3,7,5,9); line(5,7,3,9);
    ctx.stroke();
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";
    ctx.fillStyle = "#785439";
    ctx.font = "600 " + Math.max(13, Math.min(24,width/22)) + 'px "Songti SC","Noto Serif CJK SC",serif';
    ctx.fillText("楚 河", x(2), y(4.5));
    ctx.fillText("漢 界", x(6), y(4.5));
    ctx.font = "10px system-ui";
    for (let c = 0; c < 9; c++) ctx.fillText(files[human === 1 ? c : 8-c], x(c), height - 6);

    const bar = Math.max(3, width / 110), gap = Math.max(3,width / 140);
    ctx.beginPath();
    for (const [r,c] of [[2,1],[2,7],[3,0],[3,2],[3,4],[3,6],[3,8],[6,0],[6,2],[6,4],[6,6],[6,8],[7,1],[7,7]]) {
        for (const dx of [-1,1]) for (const dy of [-1,1]) {
            if ((c === 0 && dx < 0) || (c === 8 && dx > 0)) continue;
            ctx.moveTo(x(c)+dx*(gap+bar), y(r)+dy*gap);
            ctx.lineTo(x(c)+dx*gap, y(r)+dy*gap);
            ctx.lineTo(x(c)+dx*gap, y(r)+dy*(gap+bar));
        }
    }
    ctx.stroke();
}

function paintBoard() {
    const available = new Set(Array.from(legal).filter(move => Math.floor(move/90) === selected)
        .map(move => move % 90));
    const last = game.move;
    cells.forEach((cell, screen) => {
        const square = presentPoint(screen);
        const piece = game.board[square];
        cell.classList.toggle("selected", square === selected);
        cell.classList.toggle("available", available.has(square));
        cell.classList.toggle("from", last !== null && Math.floor(last/90) === square);
        cell.classList.toggle("to", last !== null && last % 90 === square);
        cell.tabIndex = screen === focus ? 0 : -1;
        cell.setAttribute("aria-pressed", String(square === selected));
        const label = piece ? sideName(piece < 8 ? 1 : -1) + moveNames[piece] : "空位";
        cell.setAttribute("aria-label", squareName(square) + " " + label + (available.has(square) ? "，可移动到此" : ""));
        const stone = cell.firstElementChild;
        stone.hidden = !piece;
        stone.classList.toggle("red", piece > 0 && piece < 8);
        stone.textContent = pieceNames[piece];
    });
}

function renderHistory() {
    const history = dom("history");
    history.replaceChildren();
    for (let i = 1; i < stateHistory.length; i += 2) {
        const row = document.createElement("li");
        const pair = [String((i + 1)/2), moveName(stateHistory[i-1],stateHistory[i].move),
            stateHistory[i+1] ? moveName(stateHistory[i],stateHistory[i+1].move) : "—"];
        for (const name of pair) {
            const span = document.createElement("span");
            span.textContent = name;
            row.append(span);
        }
        history.append(row);
    }
    dom("empty").hidden = stateHistory.length > 1;
    history.scrollTop = history.scrollHeight;
}

function renderAnalysis() {
    const choices = dom("choices");
    choices.replaceChildren();
    if (!analysis) {
        dom("estimate").textContent = "等待 AI 首次行棋";
        return;
    }
    const {before, response} = analysis;
    dom("estimate").textContent = "走前估值 " + response.value.toFixed(2) +
        (response.simulations ? " · " + response.simulations + " 次搜索" : " · 仅策略");
    for (const item of response.top) {
        const li = document.createElement("li");
        const move = document.createElement("span");
        const stats = document.createElement("span");
        move.textContent = moveName(before,item.move);
        stats.textContent = response.simulations ? item.visits + " 次访问" :
            (100 * item.prior).toFixed(1) + "%";
        li.append(move, stats);
        choices.append(li);
    }
}

function refresh() {
    legal = engine.legal(game);
    result = game.result(legal);
    let status;
    if (error) status = error;
    else if (result === 0) status = "和棋 · 局面重复";
    else if (result !== UNFINISHED) {
        status = sideName(result * game.side) + "胜 · " +
            (legal.length ? "长将" : game.checked ? "将死" : "困毙");
    } else if (pending) status = "AI 思考中 · " + sideName(game.side);
    else if (!computerReady) status = "正在加载 AI 权重";
    else status = (game.side === human ? "轮到你 · " : "轮到 AI · ") + sideName(game.side) +
        (game.checked ? "被将军" : "");
    dom("status").textContent = status;
    dom("ply").textContent = "第 " + (stateHistory.length-1) + " 手";
    dom("undo").disabled = stateHistory.length < 2 || (human === -1 && stateHistory.length === 2);
    paintBoard();
    renderHistory();
    renderAnalysis();
}

function commit(move) {
    game = game.child(move);
    stateHistory.push(game);
    selected = -1;
    refresh();
    requestAI();
}

function requestAI() {
    if (!computerReady || pending || error || result !== UNFINISHED || game.side === human) return;
    pending = true;
    const id = ++token;
    refresh();
    worker.postMessage({
        type: "search", token: id, simulations: Number(dom("search").value),
        history: stateHistory.slice(1).map(state => state.move),
    });
}

function clickPoint(screen) {
    focus = screen;
    if (!computerReady || error || pending || result !== UNFINISHED || game.side !== human) return;
    const square = presentPoint(screen);
    if (selected >= 0 && legal.includes(selected*90+square)) {
        commit(selected*90+square);
        return;
    }
    const piece = game.board[square];
    selected = piece && (piece < 8 ? 1 : -1) === human && selected !== square ? square : -1;
    paintBoard();
}

function restart() {
    token++;
    pending = false;
    analysis = null;
    selected = -1;
    focus = 85;
    human = Number(dom("side").value);
    game = new State(engine);
    stateHistory.splice(0,stateHistory.length,game);
    paintLines();
    refresh();
    requestAI();
}

function undo() {
    if (dom("undo").disabled) return;
    token++;
    pending = false;
    selected = -1;
    analysis = null;
    stateHistory.pop();
    while (stateHistory.length > 1 && stateHistory.at(-1).side !== human) stateHistory.pop();
    game = stateHistory.at(-1);
    refresh();
    requestAI();
}

function setupCells() {
    const container = dom("cells");
    for (let i=0;i<SIZE;i++) {
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = "cell";
        const stone = document.createElement("span");
        stone.className = "stone";
        stone.setAttribute("aria-hidden","true");
        cell.append(stone);
        cell.addEventListener("click",() => clickPoint(i));
        cell.addEventListener("keydown",event => {
            const keys = {ArrowUp:-9, ArrowDown:9, ArrowLeft:-1, ArrowRight:1};
            if (!Object.hasOwn(keys,event.key)) return;
            event.preventDefault();
            const delta = keys[event.key];
            if ((i%9 === 0 && delta === -1) || (i%9 === 8 && delta === 1)) return;
            const target = i + delta;
            if (target >= 0 && target < SIZE) {
                focus = target;
                paintBoard();
                cells[target].focus();
            }
        });
        cells.push(cell);
        container.append(cell);
    }
    new ResizeObserver(paintLines).observe(dom("board"));
}

async function start() {
    try {
        const meta = JSON.parse(dom("model-data").textContent);
        dom("model-info").textContent = "第 " + meta.round + " 轮权重 · " + meta.games.toLocaleString("zh-CN") + " 盘";
        const wasm = decodeBase64(dom("wasm-data").textContent);
        engine = await Engine.load(wasm);
        setupCells();
        restart();
        dom("reset").addEventListener("click",restart);
        dom("undo").addEventListener("click",undo);
        dom("side").addEventListener("change",restart);
        const source = dom("engine-source").textContent + "\nworkerMain();";
        const workerUrl = URL.createObjectURL(new Blob([source],{type:"text/javascript"}));
        worker = new Worker(workerUrl);
        worker.onerror = () => {
            error = "AI 加载失败，请用支持 WebAssembly 的浏览器打开";
            refresh();
        };
        worker.onmessage = ({data}) => {
            if (data.type === "ready") {
                URL.revokeObjectURL(workerUrl);
                computerReady = true;
                for (const control of ["reset","side","search"]) dom(control).disabled = false;
                refresh();
                requestAI();
            } else if (data.type === "error" && (data.token === undefined || data.token === token)) {
                pending = false;
                error = "AI 运行失败 · " + data.message;
                refresh();
            } else if (data.type === "result" && data.token === token) {
                pending = false;
                if (data.move === null || !legal.includes(data.move)) {
                    error = "AI 未能生成合法走法";
                    refresh();
                    return;
                }
                analysis = {before:game,response:data};
                commit(data.move);
            }
        };
        const weights = decodeBase64(dom("weight-data").textContent);
        worker.postMessage({type:"init",wasm,weights},[weights.buffer]);
    } catch (failure) {
        dom("status").textContent = "棋盘加载失败 · " + String(failure);
    }
}

start();
