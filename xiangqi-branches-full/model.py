"""Full branching network. Observations, policy and trajectory values use one anchor side."""

import torch
from torch import nn

ARCHITECTURE = "xiangqi-branches-90x10-v2"
WINDOW = 10
HISTORY = 4 * (1 + WINDOW)
STATE = 7


class CaptureHead(nn.Module):
    """Per move and occupied square: can be taken, can retake, unanswerable capture."""

    def __init__(self, width):
        super().__init__()
        self.keys = nn.Linear(width, 16)
        self.query = nn.Linear(96, 3 * 16)
        self.moved = nn.Linear(96, 3)
        self.policy = nn.Linear(6, 1, bias=False)
        # Start with no preference. Self-play learns the sign and size of the contribution.
        nn.init.zeros_(self.policy.weight)

    def forward(self, squares, act, board, state, legal, ids):
        src = (legal // 90).unsqueeze(-1)
        dst = (legal % 90).unsqueeze(-1)
        # Token colors use the anchor's perspective, which can differ from the mover.
        own = (board != 0) & ((board <= 7) == (state[:, :1] > 0))
        moved = ids == dst
        own_after = (own[:, None, :] & (ids != src)) | moved
        keys = self.keys(squares).transpose(1, 2)
        query = self.query(act).reshape(act.shape[0], -1, 16)
        raw = (query @ keys).reshape(act.shape[0], -1, 3, 90).transpose(2, 3) * 0.25
        # The destination no longer has its old occupant.
        logits = raw + moved.unsqueeze(-1) * self.moved(act).unsqueeze(2)
        any_piece = logits.masked_fill(~own_after.unsqueeze(-1), -1e4).amax(dim=2)
        moved_piece = logits.gather(
            2, dst.long().unsqueeze(-1).expand(-1, -1, 1, 3)
        ).squeeze(2)
        features = torch.cat((any_piece, moved_piece), dim=-1).sigmoid()
        return self.policy(features).squeeze(-1), logits, own_after


class BranchTransformer(nn.Module):
    def __init__(self, width=128, heads=4, layers=6, action_dim=32):
        super().__init__()
        self.config = {
            "width": width,
            "heads": heads,
            "layers": layers,
            "action_dim": action_dim,
        }
        # Exactly one spatial token per intersection. Both boards share coordinates.
        self.before = nn.Embedding(15, width)
        self.after = nn.Embedding(15, width)
        self.rank = nn.Embedding(10, width)
        self.file = nn.Embedding(9, width)
        self.origin = nn.Embedding(91, width, padding_idx=90)
        self.destination = nn.Embedding(91, width, padding_idx=90)
        self.ply = nn.Embedding(WINDOW, width)
        self.context = nn.Linear(4, width, bias=False)
        self.state = nn.Linear(STATE, width)
        self.input_norm = nn.LayerNorm(width)
        block = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        for block in self.encoder.layers:
            for p in block.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        self.register_buffer("squares", torch.arange(90), persistent=False)
        self.rank_offset = nn.Embedding(19, 4)
        self.file_offset = nn.Embedding(17, 4)
        self.from_sq = nn.Linear(width, action_dim)
        self.to_sq = nn.Linear(width, action_dim)
        self.move_features = nn.Sequential(
            nn.Linear(2 * (action_dim + 8), 96), nn.SiLU()
        )
        self.policy = nn.Linear(96, 1)
        self.mate = nn.Linear(96, 1)
        self.danger = nn.Linear(96, 1)
        self.combine_policy = nn.Linear(3, 1)
        self.wdl = nn.Linear(width, 3)
        self.terminal = nn.Sequential(
            nn.Linear(width + STATE, 64), nn.SiLU(), nn.Linear(64, 4)
        )
        self.ranking = nn.Sequential(
            nn.Linear(width + STATE, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.blend = nn.Parameter(torch.tensor(-1.0))

        self.capture = CaptureHead(width)

    def forward(
        self, root, board, prefix, history, state, legal, *, return_capture=False
    ):
        ids = self.squares
        spatial = (
            self.before(root)
            + self.after(board)
            + self.rank(ids // 9)
            + self.file(ids % 9)
        )
        ctx = self.context(history.reshape(-1, 1 + WINDOW, 4))
        present = (prefix != 8100).unsqueeze(-1)
        src = prefix // 90
        dst = torch.where(prefix == 8100, 90, prefix % 90)
        moves = (
            self.origin(src) + self.destination(dst) + self.ply.weight + ctx[:, 1:]
        ) * present
        summary = self.state(state).unsqueeze(1) + ctx[:, :1]
        tokens = self.input_norm(torch.cat((summary, spatial, moves), dim=1))
        # Fixed, zero-padded move slots. No future moves or search labels enter the network.
        out = self.encoder(tokens)
        squares = out[:, 1:91]
        pooled = out[:, 0]
        enemy = torch.where(state[:, :1] > 0, 8, 1)
        king = ((board == enemy).long() * ids).sum(1, keepdim=True)
        offsets = torch.cat(
            (
                self.rank_offset(ids // 9 - king // 9 + 9),
                self.file_offset(ids % 9 - king % 9 + 8),
            ),
            dim=-1,
        )

        def select(h, index):
            features = torch.cat((h, offsets), dim=-1)
            return features.gather(
                1, index.long().unsqueeze(-1).expand(-1, -1, features.shape[-1])
            )

        start = select(self.from_sq(squares), legal // 90)
        end = select(self.to_sq(squares), legal % 90)
        act = self.move_features(torch.cat((start, end), -1))
        actions = torch.cat((self.policy(act), self.mate(act), self.danger(act)), -1)
        logits = self.combine_policy(actions).squeeze(-1)
        residual, risk, occupied = self.capture(squares, act, board, state, legal, ids)
        logits = logits + residual
        value_features = torch.cat((pooled, state), -1)
        terminal = self.terminal(value_features)
        wdl = self.wdl(pooled)
        rank = self.ranking(value_features).squeeze(-1)
        ongoing, win, _, loss = terminal.softmax(-1).unbind(-1)
        win_prob, _, loss_prob = wdl.softmax(-1).unbind(-1)
        weight = self.blend.sigmoid()
        value = (
            win
            - loss
            + ongoing * ((1 - weight) * (win_prob - loss_prob) + weight * rank.tanh())
        )
        outputs = logits, value, terminal, wdl, actions[..., 1:], rank
        if return_capture:
            return (*outputs, risk, occupied)
        return outputs


class OfflineModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, root, board, prefix, history, state, legal):
        logits, value, *_ = self.model(root, board, prefix, history, state, legal)
        return logits, value
