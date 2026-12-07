// The same code runs in the page for move legality and in the worker for search.
const SIZE = 90;
const UNFINISHED = 2;
const START = Uint8Array.from([
    13,12,11,10,9,10,11,12,13,
    0,0,0,0,0,0,0,0,0,
    0,14,0,0,0,0,0,14,0,
    15,0,15,0,15,0,15,0,15,
    0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,
    7,0,7,0,7,0,7,0,7,
    0,6,0,0,0,0,0,6,0,
    0,0,0,0,0,0,0,0,0,
    5,4,3,2,1,2,3,4,5,
]);

function decodeBase64(text) {
    const raw = atob(text.trim());
    return Uint8Array.from(raw, char => char.charCodeAt(0));
}

class Engine {
    static async load(wasm, weights) {
        const {instance} = await WebAssembly.instantiate(wasm);
        const engine = new Engine(instance.exports);
        if (weights) {
            const offset = engine.exports.weight_buffer();
            new Uint8Array(engine.exports.memory.buffer, offset, weights.length).set(weights);
        }
        return engine;
    }

    constructor(exports) {
        this.exports = exports;
        const {memory} = exports;
        this.squares = new Uint8Array(memory.buffer, exports.board_buffer(), SIZE);
        this.frames = new Uint8Array(memory.buffer, exports.frame_buffer(), 3 * SIZE);
        this.moves = new Int32Array(memory.buffer, exports.move_buffer(), 4500);
        this.policy = new Float32Array(memory.buffer, exports.policy_buffer(), 4500);
        const offset = exports.offset_buffer();
        exports.action_offsets(offset);
        const offsets = new Int32Array(memory.buffer, offset, 100);
        this.channel = new Map();
        for (let i = 0; i < 50; i++) this.channel.set(offsets[i*2]*19 + offsets[i*2+1], i);
    }

    checked(board, side) {
        this.squares.set(board);
        return this.exports.in_check(this.exports.board_buffer(), side) !== 0;
    }

    legal(state) {
        this.squares.set(state.board);
        const count = this.exports.legal_moves(this.exports.board_buffer(), state.side,
                                               this.exports.move_buffer());
        return this.moves.slice(0, count);
    }

    action(move, side) {
        const origin = Math.floor(move / SIZE);
        const target = move % SIZE;
        const from = side === 1 ? origin : 89 - origin;
        const to = side === 1 ? target : 89 - target;
        const delta = (Math.floor(to/9) - Math.floor(from/9))*19 + (to%9 - from%9);
        return this.channel.get(delta) * SIZE + from;
    }

    predict(state, moves) {
        state.features(this.frames);
        const value = Math.tanh(this.exports.predict());
        const scores = Float32Array.from(moves, move => {
            const action = this.action(move, state.side);
            return this.policy[(action % SIZE) * 50 + Math.floor(action / SIZE)];
        });
        const peak = Math.max(...scores);
        const prior = Float32Array.from(scores, score => Math.exp(score - peak));
        const sum = prior.reduce((a,b) => a+b, 0);
        for (let i = 0; i < prior.length; i++) prior[i] /= sum;
        return {prior, scores, value};
    }
}

class State {
    constructor(engine, board = START, side = 1, parent = null, reversible = false, move = null) {
        this.engine = engine;
        this.board = board;
        this.side = side;
        this.parent = parent;
        this.reversible = reversible;
        this.move = move;
        this.checked = engine.checked(board, side);
    }

    child(move) {
        const origin = Math.floor(move / SIZE), target = move % SIZE;
        const board = this.board.slice();
        const piece = board[origin];
        const reversible = board[target] === 0 &&
            ((piece & 7) !== 7 || Math.floor(origin/9) === Math.floor(target/9));
        board[origin] = 0;
        board[target] = piece;
        return new State(this.engine, board, -this.side, this, reversible, move);
    }

    result(legal) {
        if (!legal.length) return -1;
        const checking = {1: true, [-1]: true};
        let same = 1;
        let node = this;
        while (node.reversible && node.parent) {
            checking[-node.side] &&= node.checked;
            node = node.parent;
            if (node.side === this.side && node.board.every((piece, i) => piece === this.board[i])) {
                if (++same === 3) {
                    if (checking[1] !== checking[-1]) return checking[this.side] ? -1 : 1;
                    return 0;
                }
            }
        }
        return UNFINISHED;
    }

    features(output) {
        let node = this;
        output.fill(0);
        for (let frame = 0; frame < 3 && node; frame++, node = node.parent) {
            if (this.side === 1) {
                output.set(node.board, frame * SIZE);
            } else {
                for (let i = 0; i < SIZE; i++) {
                    const piece = node.board[89 - i];
                    output[frame * SIZE + i] = piece ? piece ^ 8 : 0;
                }
            }
        }
    }
}

class SearchNode {
    constructor(state) {
        this.state = state;
        this.moves = state.engine.legal(state);
        this.result = state.result(this.moves);
        this.weights = null;
        this.counts = new Int32Array(this.moves.length);
        this.totals = new Float32Array(this.moves.length);
        this.children = new Array(this.moves.length);
        this.visits = 0;
    }

    expand() {
        if (this.result !== UNFINISHED) return this.result;
        this.weights = this.state.engine.predict(this.state, this.moves);
        return this.weights.value;
    }

    select() {
        let edge = 0, best = -Infinity;
        const scale = 1.6 * Math.sqrt(Math.max(this.visits, 1));
        for (let i=0; i<this.moves.length; i++) {
            const count = this.counts[i];
            const score = this.totals[i] / Math.max(count, 1) + scale * this.weights.prior[i] / (1 + count);
            if (score > best) {
                edge = i;
                best = score;
            }
        }
        return edge;
    }

    visit() {
        let node = this;
        const path = [];
        while (node.weights) {
            const i = node.select();
            path.push([node, i]);
            node.children[i] ??= new SearchNode(node.state.child(node.moves[i]));
            node = node.children[i];
        }
        let value = node.expand();
        for (let n = path.length - 1; n >= 0; n--) {
            const [parent, edge] = path[n];
            value = -value;
            parent.visits++;
            parent.counts[edge]++;
            parent.totals[edge] += value;
        }
    }
}

function chooseMove(state, simulations) {
    const root = new SearchNode(state);
    if (root.result !== UNFINISHED) return {move: null};
    const value = root.expand();
    for (let i=0; i<simulations; i++) root.visit();
    const sorted = Array.from(root.moves, (move, i) => ({
        move, prior: root.weights.prior[i], visits: root.counts[i],
    })).sort((a,b) => b.visits - a.visits || b.prior - a.prior);
    return {move: sorted[0].move, top: sorted.slice(0, 3), value, simulations};
}

function workerMain() {
    let engine;
    self.onmessage = async ({data}) => {
        try {
            if (data.type === "init") {
                engine = await Engine.load(data.wasm, data.weights);
                self.postMessage({type: "ready"});
                return;
            }
            let state = new State(engine);
            for (const move of data.history) state = state.child(move);
            self.postMessage({type: "result", token: data.token, ...chooseMove(state, data.simulations)});
        } catch (error) {
            self.postMessage({type: "error", token: data.token, message: String(error)});
        }
    };
}
