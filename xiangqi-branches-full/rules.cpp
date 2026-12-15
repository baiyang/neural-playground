// Xiangqi board geometry shared by native training and the offline browser.
// 0 = empty, 1..7 = red, 9..15 = black. Positions are row-major from red's view.
enum Piece { King = 1, Advisor, Elephant, Horse, Rook, Cannon, Pawn };
constexpr int Squares = 90;

static int owner(int p) { return p == 0 ? 0 : p < 8 ? 1 : -1; }
static int abs_i(int x) { return x >= 0 ? x : -x; }
static bool inside(int r, int c) { return r >= 0 && r < 10 && c >= 0 && c < 9; }
static bool palace(int r, int c, int side) {
    return c >= 3 && c <= 5 && (side == 1 ? r >= 7 : r <= 2);
}
static bool crossed(int row, int side) { return side == 1 ? row < 5 : row >= 5; }

static int screens(const unsigned char* board, int from, int to) {
    const int step = from / 9 == to / 9 ? 1 : 9;
    int count = 0;
    const int first = from < to ? from : to;
    const int last = from < to ? to : from;
    for (int p = first + step; p < last; p += step) count += board[p] != 0;
    return count;
}

extern "C" int in_check(const unsigned char* board, int side) {
    int king = 0;
    while (king < Squares && board[king] != (side == 1 ? King : King + 8)) ++king;
    if (king == Squares) return 1;
    const int kr = king / 9, kc = king % 9;
    for (int from = 0; from < Squares; ++from) {
        if (owner(board[from]) != -side) continue;
        const int r = from / 9, c = from % 9;
        const int dr = kr - r, dc = kc - c;
        const int ar = abs_i(dr), ac = abs_i(dc);
        switch (board[from] & 7) {
            case King:
                if (dc == 0 && screens(board, from, king) == 0) return 1;
                break;
            case Horse:
                if (ar == 2 && ac == 1 && !board[from + 9 * (dr / 2)]) return 1;
                if (ac == 2 && ar == 1 && !board[from + dc / 2]) return 1;
                break;
            case Rook:
                if ((!dr || !dc) && screens(board, from, king) == 0) return 1;
                break;
            case Cannon:
                if ((!dr || !dc) && screens(board, from, king) == 1) return 1;
                break;
            case Pawn:
                if (dr == side && !dc) return 1;
                if (!dr && ac == 1 && crossed(r, -side)) return 1;
                break;
            // An opposing advisor or elephant cannot reach this palace.
        }
    }
    return 0;
}

struct MoveList {
    unsigned char* board;
    int side;
    int* moves;
    int count = 0;

    void add(int from, int row, int col) {
        if (!inside(row, col)) return;
        const int to = row * 9 + col;
        const int target = board[to];
        if (owner(target) == side || (target & 7) == King) return;
        board[to] = board[from];
        board[from] = 0;
        if (!in_check(board, side)) moves[count++] = from * Squares + to;
        board[from] = board[to];
        board[to] = target;
    }
};

extern "C" int legal_moves(unsigned char* board, int side, int* moves) {
    constexpr int straight[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
    constexpr int diagonal[4][2] = {{-1,-1},{-1,1},{1,-1},{1,1}};
    MoveList out{board, side, moves};
    for (int from = 0; from < Squares; ++from) {
        if (owner(board[from]) != side) continue;
        const int kind = board[from] & 7, r = from / 9, c = from % 9;
        switch (kind) {
            case King:
            case Advisor:
                for (const auto& d : kind == King ? straight : diagonal) {
                    const int rr = r + d[0], cc = c + d[1];
                    if (palace(rr, cc, side)) out.add(from, rr, cc);
                }
                break;
            case Elephant:
                for (const auto& d : diagonal) {
                    const int rr = r + 2*d[0], cc = c + 2*d[1];
                    if (inside(rr, cc) && !crossed(rr, side)
                        && !board[(r + d[0]) * 9 + c + d[1]]) out.add(from, rr, cc);
                }
                break;
            case Horse:
                for (const auto& d : straight) {
                    const int rr = r + d[0], cc = c + d[1];
                    if (!inside(rr, cc) || board[rr * 9 + cc]) continue;
                    out.add(from, rr+d[0]+d[1], cc+d[1]+d[0]);
                    out.add(from, rr+d[0]-d[1], cc+d[1]-d[0]);
                }
                break;
            case Rook:
            case Cannon:
                for (const auto& d : straight) {
                    bool screen = false;
                    for (int rr = r+d[0], cc = c+d[1]; inside(rr, cc); rr += d[0], cc += d[1]) {
                        const bool occupied = board[rr * 9 + cc] != 0;
                        if (kind == Rook) {
                            out.add(from, rr, cc);
                            if (occupied) break;
                        } else if (screen) {
                            if (occupied) {
                                out.add(from, rr, cc);
                                break;
                            }
                        } else if (occupied) {
                            screen = true;
                        } else {
                            out.add(from, rr, cc);
                        }
                    }
                }
                break;
            case Pawn:
                out.add(from, r-side, c);
                if (crossed(r, side)) {
                    out.add(from, r, c-1);
                    out.add(from, r, c+1);
                }
                break;
        }
    }
    return out.count;
}

extern "C" void action_offsets(int* offsets) {
    const int straight[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
    int i = 0;
    for (const auto& d : straight) {
        for (int n = 1; n <= (d[0] ? 9 : 8); ++n) {
            offsets[i++] = d[0] * n;
            offsets[i++] = d[1] * n;
        }
    }
    for (int r = -1; r <= 1; r += 2) {
        for (int c = -1; c <= 1; c += 2) {
            offsets[i++] = r; offsets[i++] = 2*c;
            offsets[i++] = 2*r; offsets[i++] = c;
        }
    }
    for (int n = 1; n <= 2; ++n) {
        for (int r = -n; r <= n; r += 2*n) {
            for (int c = -n; c <= n; c += 2*n) {
                offsets[i++] = r;
                offsets[i++] = c;
            }
        }
    }
}
