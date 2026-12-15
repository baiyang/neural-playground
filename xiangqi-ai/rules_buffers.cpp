// Storage shared with JavaScript by the rules-only WebAssembly module.
static unsigned char board[90];
static int moves[8100];
extern "C" unsigned char* board_ptr() { return board; }
extern "C" int* moves_ptr() { return moves; }
