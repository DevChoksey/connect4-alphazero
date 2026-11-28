"""Fast 64-bit bitboard Connect Four engine and neural network state encoder.

Bitboard layout (Pascal Pons convention):
- 7 columns, each occupying 7 bits (6 playable rows + 1 top sentinel bit = 0).
- Bit index of (row_from_bottom, col) is: col * 7 + row_from_bottom
- row_from_bottom = 0 is the bottom row; row_from_bottom = 5 is the top row.
- Bit col * 7 + 6 is always 0 (sentinel guard preventing cross-column bit carries).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple
import numpy as np

ROWS = 6
COLS = 7
STRIDE = 7
MAX_MOVES = ROWS * COLS  # 42

# Column-major bit masks
COL_BOTTOM_MASKS: Tuple[int, ...] = tuple(1 << (c * STRIDE) for c in range(COLS))
COL_TOP_MASKS: Tuple[int, ...] = tuple(1 << (c * STRIDE + (ROWS - 1)) for c in range(COLS))
COL_MASKS: Tuple[int, ...] = tuple(((1 << ROWS) - 1) << (c * STRIDE) for c in range(COLS))

BOTTOM_MASK: int = sum(COL_BOTTOM_MASKS)
BOARD_MASK: int = sum(COL_MASKS)

# Center-out column ordering improves both solver pruning and tie-breaking
CENTER_ORDER: Tuple[int, ...] = (3, 2, 4, 1, 5, 0, 6)

# Precomputed (64, 6) lookup table mapping 6-bit column bits -> top-to-bottom float32 column vector
_COL_LUT: np.ndarray = np.array(
    [[(val >> rb) & 1 for rb in range(ROWS - 1, -1, -1)] for val in range(1 << ROWS)],
    dtype=np.float32,
)


def has_won(bitboard: int) -> bool:
    """Return True if the given single-player bitboard contains 4-in-a-row."""
    # Horizontal (shift 7)
    m = bitboard & (bitboard >> 7)
    if m & (m >> 14):
        return True
    # Diagonal \ (shift 6)
    m = bitboard & (bitboard >> 6)
    if m & (m >> 12):
        return True
    # Diagonal / (shift 8)
    m = bitboard & (bitboard >> 8)
    if m & (m >> 16):
        return True
    # Vertical (shift 1)
    m = bitboard & (bitboard >> 1)
    if m & (m >> 2):
        return True
    return False


def winning_cells_mask(position: int, mask: int) -> int:
    """Return bitmask of all empty playable cells where `position` completes 4-in-a-row."""
    # Vertical: only possible from below (3 stones below empty cell)
    r = (position << 1) & (position << 2) & (position << 3)

    # Horizontal (7), Diagonal \ (6), Diagonal / (8)
    for d in (7, 6, 8):
        p = (position << d) & (position << (2 * d))
        r |= p & (position << (3 * d))
        r |= p & (position >> d)

        p2 = (position >> d) & (position >> (2 * d))
        r |= p2 & (position << d)
        r |= p2 & (position >> (3 * d))

    return r & (BOARD_MASK ^ mask)


def find_winning_line(bitboard: int) -> Optional[List[Tuple[int, int]]]:
    """Return list of 4 (display_row, col) coordinates forming a 4-in-a-row, or None.

    display_row uses matrix convention: 0 = top row, 5 = bottom row.
    """
    # Check each of the 4 directions from bottom-to-top bit coordinates
    directions = ((1, 0, 1), (7, 1, 0), (8, 1, 1), (6, 1, -1))
    for shift, dc, dr_bottom in directions:
        m = bitboard & (bitboard >> shift)
        heads = m & (m >> (2 * shift))
        if heads:
            # Lowest set bit gives the start coordinate
            start_bit = (heads & -heads).bit_length() - 1
            col = start_bit // STRIDE
            row_b = start_bit % STRIDE
            cells: List[Tuple[int, int]] = []
            for k in range(4):
                c = col + k * dc
                rb = row_b + k * dr_bottom
                cells.append((ROWS - 1 - rb, c))
            return cells
    return None


@dataclass(frozen=True)
class Connect4State:
    """Immutable Connect Four game state using 64-bit bitboards.

    Attributes:
        position: Bitboard of the player whose turn it is to move.
        mask: Bitboard of all occupied cells (both players).
        moves: Number of plies played so far (0..42).
        last_move: Column of the last move played, or -1 at start.
    """

    position: int = 0
    mask: int = 0
    moves: int = 0
    last_move: int = -1

    @property
    def key(self) -> int:
        """Unique collision-free 49-bit key for (position, mask)."""
        return self.position + self.mask + BOTTOM_MASK

    @property
    def current_player(self) -> int:
        """1 for first player (Red/Coral), 2 for second player (Yellow/Gold)."""
        return 1 if (self.moves & 1) == 0 else 2

    @property
    def is_draw(self) -> bool:
        return self.moves >= MAX_MOVES and not self.has_winner

    @property
    def has_winner(self) -> bool:
        """True if the player who just moved completed 4-in-a-row."""
        prev_player_bb = self.position ^ self.mask
        return has_won(prev_player_bb)

    @property
    def is_terminal(self) -> bool:
        return self.has_winner or self.moves >= MAX_MOVES

    @property
    def winner(self) -> Optional[int]:
        """Return winning player (1 or 2), 0 for draw, or None if ongoing."""
        if self.has_winner:
            # Previous mover won
            return 2 if (self.moves & 1) == 0 else 1
        if self.moves >= MAX_MOVES:
            return 0
        return None

    def terminal_value_for_current(self) -> Optional[float]:
        """Return outcome from current player's perspective (-1.0 if prev won, 0.0 draw, None ongoing)."""
        if self.has_winner:
            return -1.0
        if self.moves >= MAX_MOVES:
            return 0.0
        return None

    def can_play(self, col: int) -> bool:
        return 0 <= col < COLS and (self.mask & COL_TOP_MASKS[col]) == 0

    def legal_moves(self) -> List[int]:
        return [c for c in range(COLS) if (self.mask & COL_TOP_MASKS[c]) == 0]

    def legal_mask(self) -> np.ndarray:
        """Boolean/float32 mask of length 7 over legal columns."""
        return np.array(
            [1.0 if (self.mask & COL_TOP_MASKS[c]) == 0 else 0.0 for c in range(COLS)],
            dtype=np.float32,
        )

    def landing_row(self, col: int) -> Optional[int]:
        """Return display row (0=top .. 5=bottom) where a disc in `col` would land, or None."""
        if not self.can_play(col):
            return None
        col_bits = (self.mask >> (col * STRIDE)) & ((1 << ROWS) - 1)
        height = col_bits.bit_count()
        return ROWS - 1 - height

    def play(self, col: int) -> "Connect4State":
        """Return a new Connect4State after dropping a disc in column `col`."""
        if not self.can_play(col):
            raise ValueError(f"Illegal move: column {col}")
        new_mask = self.mask | (self.mask + COL_BOTTOM_MASKS[col])
        new_pos = self.position ^ self.mask
        return Connect4State(
            position=new_pos,
            mask=new_mask,
            moves=self.moves + 1,
            last_move=col,
        )

    @classmethod
    def from_moves(cls, move_sequence: Iterable[int] | str) -> "Connect4State":
        """Construct state from 0-indexed column sequence (iterable or string of '0'..'6')."""
        state = cls()
        if isinstance(move_sequence, str):
            for ch in move_sequence.strip():
                if ch.isdigit():
                    state = state.play(int(ch))
        else:
            for col in move_sequence:
                state = state.play(int(col))
        return state

    def can_win_next(self) -> bool:
        """True if current player has an immediate winning move."""
        return bool(winning_cells_mask(self.position, self.mask) & self.possible_moves_mask())

    def possible_moves_mask(self) -> int:
        """Bitmask with exactly the next playable empty cell bit set in each legal column."""
        return (self.mask + BOTTOM_MASK) & BOARD_MASK

    def is_winning_move(self, col: int) -> bool:
        """True if playing `col` wins immediately for the current player."""
        if not self.can_play(col):
            return False
        move_bit = (self.mask + COL_BOTTOM_MASKS[col]) & COL_MASKS[col]
        return has_won(self.position | move_bit)

    def encode(self) -> np.ndarray:
        """Encode state as (3, 6, 7) float32 canonical tensor for the neural network.

        Plane 0: current player's discs (display row 0=top .. 5=bottom)
        Plane 1: opponent's discs
        Plane 2: 1.0 everywhere if current player is Player 1 (even ply), else 0.0
        """
        out = np.zeros((3, ROWS, COLS), dtype=np.float32)
        cur = self.position
        opp = self.position ^ self.mask
        for c in range(COLS):
            shift = c * STRIDE
            out[0, :, c] = _COL_LUT[(cur >> shift) & 0x3F]
            out[1, :, c] = _COL_LUT[(opp >> shift) & 0x3F]
        if (self.moves & 1) == 0:
            out[2, :, :] = 1.0
        return out

    def to_grid(self) -> List[List[int]]:
        """Return 6x7 matrix (row 0 = top, row 5 = bottom) with 0=empty, 1=P1, 2=P2."""
        p1_bb = self.position if (self.moves & 1) == 0 else (self.position ^ self.mask)
        p2_bb = self.mask ^ p1_bb
        grid = [[0] * COLS for _ in range(ROWS)]
        for c in range(COLS):
            p1_col = (p1_bb >> (c * STRIDE)) & 0x3F
            p2_col = (p2_bb >> (c * STRIDE)) & 0x3F
            for rb in range(ROWS):
                bit = 1 << rb
                r_disp = ROWS - 1 - rb
                if p1_col & bit:
                    grid[r_disp][c] = 1
                elif p2_col & bit:
                    grid[r_disp][c] = 2
        return grid

    def winning_line(self) -> Optional[List[Tuple[int, int]]]:
        """If game has a winner, return the 4 (display_row, col) cells of a winning line."""
        if not self.has_winner:
            return None
        return find_winning_line(self.position ^ self.mask)

    def mirrored(self) -> "Connect4State":
        """Return horizontally mirrored Connect4State (col -> 6 - col)."""
        pos_m = 0
        mask_m = 0
        for c in range(COLS):
            mc = COLS - 1 - c
            pos_col = (self.position >> (c * STRIDE)) & 0x3F
            mask_col = (self.mask >> (c * STRIDE)) & 0x3F
            pos_m |= pos_col << (mc * STRIDE)
            mask_m |= mask_col << (mc * STRIDE)
        last_m = (COLS - 1 - self.last_move) if self.last_move >= 0 else -1
        return Connect4State(
            position=pos_m,
            mask=mask_m,
            moves=self.moves,
            last_move=last_m,
        )

    def ascii(self) -> str:
        symbols = {0: ".", 1: "X", 2: "O"}
        grid = self.to_grid()
        lines = [" ".join(symbols[cell] for cell in row) for row in grid]
        lines.append("0 1 2 3 4 5 6")
        return "\n".join(lines)
