"""
FourSight — Connect Four AI with Minimax and Alpha-Beta Pruning
=================================================================

A playable Connect Four game where you face an AI opponent that uses
Minimax search with a heuristic evaluation function. Alpha-Beta Pruning
is used to speed up the AI's decision-making, and the game tracks how
many game-tree nodes were explored so you can SEE the pruning effect
in action (compare it against plain Minimax on demand).

Controls
--------
- Click a column to drop your piece (you are the RED player).
- Press 1 / 2 / 3 to change difficulty (search depth) at any time.
- Press C to compare Minimax vs Alpha-Beta node counts for the AI's
  current move (runs both searches once and prints the result).
- Press R to restart the game.

Requirements
------------
    pip install pygame numpy
"""

import sys
import math
import random
import time

import numpy as np
import pygame

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

ROWS = 6
COLUMNS = 7

EMPTY = 0
HUMAN_PIECE = 1
AI_PIECE = 2

WINDOW_LENGTH = 4  # number of pieces in a row needed to win

# Difficulty presets: name -> search depth
DIFFICULTIES = {
    1: ("Easy", 2),
    2: ("Medium", 4),
    3: ("Hard", 6),
}

# --- Pygame visual settings --- #
SQUARE_SIZE = 100
RADIUS = int(SQUARE_SIZE / 2 - 5)

WIDTH = COLUMNS * SQUARE_SIZE
HEIGHT = (ROWS + 1) * SQUARE_SIZE  # extra row on top for the "piece preview"
PANEL_HEIGHT = 90                  # extra space at the bottom for stats panel
SIZE = (WIDTH, HEIGHT + PANEL_HEIGHT)

BLUE = (30, 60, 200)
BLACK = (10, 10, 10)
RED = (220, 40, 40)
YELLOW = (230, 200, 20)
WHITE = (245, 245, 245)
GREY = (60, 60, 60)


# --------------------------------------------------------------------------- #
# Board logic
# --------------------------------------------------------------------------- #

def create_board():
    """Return an empty ROWS x COLUMNS board."""
    return np.zeros((ROWS, COLUMNS), dtype=int)


def drop_piece(board, row, col, piece):
    board[row][col] = piece


def is_valid_location(board, col):
    """A column is playable if its top cell is still empty."""
    return board[ROWS - 1][col] == EMPTY


def get_next_open_row(board, col):
    for r in range(ROWS):
        if board[r][col] == EMPTY:
            return r
    return None


def get_valid_locations(board):
    return [c for c in range(COLUMNS) if is_valid_location(board, c)]


def winning_move(board, piece):
    """Check the whole board for four-in-a-row of `piece`."""
    # Horizontal
    for r in range(ROWS):
        for c in range(COLUMNS - 3):
            if all(board[r][c + i] == piece for i in range(4)):
                return True

    # Vertical
    for c in range(COLUMNS):
        for r in range(ROWS - 3):
            if all(board[r + i][c] == piece for i in range(4)):
                return True

    # Positive diagonal
    for r in range(ROWS - 3):
        for c in range(COLUMNS - 3):
            if all(board[r + i][c + i] == piece for i in range(4)):
                return True

    # Negative diagonal
    for r in range(3, ROWS):
        for c in range(COLUMNS - 3):
            if all(board[r - i][c + i] == piece for i in range(4)):
                return True

    return False


def is_terminal_node(board):
    return (
        winning_move(board, HUMAN_PIECE)
        or winning_move(board, AI_PIECE)
        or len(get_valid_locations(board)) == 0
    )


# --------------------------------------------------------------------------- #
# Heuristic evaluation function
# --------------------------------------------------------------------------- #

def evaluate_window(window, piece):
    """
    Score a 4-cell "window" for how good it is for `piece`.
    Rewards potential connections, penalizes the opponent's threats.
    """
    opponent_piece = HUMAN_PIECE if piece == AI_PIECE else AI_PIECE

    score = 0
    piece_count = window.count(piece)
    empty_count = window.count(EMPTY)
    opp_count = window.count(opponent_piece)

    if piece_count == 4:
        score += 100
    elif piece_count == 3 and empty_count == 1:
        score += 5
    elif piece_count == 2 and empty_count == 2:
        score += 2

    if opp_count == 3 and empty_count == 1:
        score -= 4  # block opponent's near-win

    return score


def score_position(board, piece):
    """Full-board heuristic score for `piece`."""
    score = 0

    # Prefer center column control (statistically strongest column)
    center_array = [int(i) for i in list(board[:, COLUMNS // 2])]
    score += center_array.count(piece) * 3

    # Horizontal windows
    for r in range(ROWS):
        row_array = [int(i) for i in list(board[r, :])]
        for c in range(COLUMNS - 3):
            window = row_array[c:c + WINDOW_LENGTH]
            score += evaluate_window(window, piece)

    # Vertical windows
    for c in range(COLUMNS):
        col_array = [int(i) for i in list(board[:, c])]
        for r in range(ROWS - 3):
            window = col_array[r:r + WINDOW_LENGTH]
            score += evaluate_window(window, piece)

    # Positive-slope diagonal windows
    for r in range(ROWS - 3):
        for c in range(COLUMNS - 3):
            window = [board[r + i][c + i] for i in range(WINDOW_LENGTH)]
            score += evaluate_window(window, piece)

    # Negative-slope diagonal windows
    for r in range(ROWS - 3):
        for c in range(COLUMNS - 3):
            window = [board[r + 3 - i][c + i] for i in range(WINDOW_LENGTH)]
            score += evaluate_window(window, piece)

    return score


# --------------------------------------------------------------------------- #
# Minimax (plain) — used only for the node-count comparison feature
# --------------------------------------------------------------------------- #

def minimax(board, depth, maximizing_player, node_counter):
    node_counter[0] += 1

    valid_locations = get_valid_locations(board)
    terminal = is_terminal_node(board)

    if depth == 0 or terminal:
        if terminal:
            if winning_move(board, AI_PIECE):
                return (None, 1_000_000_000)
            elif winning_move(board, HUMAN_PIECE):
                return (None, -1_000_000_000)
            else:
                return (None, 0)  # draw
        else:
            return (None, score_position(board, AI_PIECE))

    if maximizing_player:
        value = -math.inf
        best_col = random.choice(valid_locations)
        for col in valid_locations:
            row = get_next_open_row(board, col)
            b_copy = board.copy()
            drop_piece(b_copy, row, col, AI_PIECE)
            new_score = minimax(b_copy, depth - 1, False, node_counter)[1]
            if new_score > value:
                value = new_score
                best_col = col
        return best_col, value

    else:  # minimizing player (human)
        value = math.inf
        best_col = random.choice(valid_locations)
        for col in valid_locations:
            row = get_next_open_row(board, col)
            b_copy = board.copy()
            drop_piece(b_copy, row, col, HUMAN_PIECE)
            new_score = minimax(b_copy, depth - 1, True, node_counter)[1]
            if new_score < value:
                value = new_score
                best_col = col
        return best_col, value


# --------------------------------------------------------------------------- #
# Minimax + Alpha-Beta Pruning — this is what the AI actually plays with
# --------------------------------------------------------------------------- #

def minimax_alpha_beta(board, depth, alpha, beta, maximizing_player, node_counter):
    node_counter[0] += 1

    valid_locations = get_valid_locations(board)
    terminal = is_terminal_node(board)

    if depth == 0 or terminal:
        if terminal:
            if winning_move(board, AI_PIECE):
                return (None, 1_000_000_000)
            elif winning_move(board, HUMAN_PIECE):
                return (None, -1_000_000_000)
            else:
                return (None, 0)  # draw
        else:
            return (None, score_position(board, AI_PIECE))

    if maximizing_player:
        value = -math.inf
        best_col = random.choice(valid_locations)
        for col in valid_locations:
            row = get_next_open_row(board, col)
            b_copy = board.copy()
            drop_piece(b_copy, row, col, AI_PIECE)
            new_score = minimax_alpha_beta(
                b_copy, depth - 1, alpha, beta, False, node_counter
            )[1]
            if new_score > value:
                value = new_score
                best_col = col
            alpha = max(alpha, value)
            if alpha >= beta:
                break  # beta cut-off: prune remaining siblings
        return best_col, value

    else:  # minimizing player (human)
        value = math.inf
        best_col = random.choice(valid_locations)
        for col in valid_locations:
            row = get_next_open_row(board, col)
            b_copy = board.copy()
            drop_piece(b_copy, row, col, HUMAN_PIECE)
            new_score = minimax_alpha_beta(
                b_copy, depth - 1, alpha, beta, True, node_counter
            )[1]
            if new_score < value:
                value = new_score
                best_col = col
            beta = min(beta, value)
            if alpha >= beta:
                break  # alpha cut-off: prune remaining siblings
        return best_col, value


# --------------------------------------------------------------------------- #
# Pygame drawing helpers
# --------------------------------------------------------------------------- #

def draw_board(screen, board, font_small):
    for c in range(COLUMNS):
        for r in range(ROWS):
            pygame.draw.rect(
                screen, BLUE,
                (c * SQUARE_SIZE, r * SQUARE_SIZE + SQUARE_SIZE,
                 SQUARE_SIZE, SQUARE_SIZE),
            )
            pygame.draw.circle(
                screen, BLACK,
                (int(c * SQUARE_SIZE + SQUARE_SIZE / 2),
                 int(r * SQUARE_SIZE + SQUARE_SIZE + SQUARE_SIZE / 2)),
                RADIUS,
            )

    for c in range(COLUMNS):
        for r in range(ROWS):
            piece = board[r][c]
            # Flip row for display: board[0] is bottom row visually
            draw_row = ROWS - 1 - r
            center = (
                int(c * SQUARE_SIZE + SQUARE_SIZE / 2),
                int(draw_row * SQUARE_SIZE + SQUARE_SIZE + SQUARE_SIZE / 2),
            )
            if piece == HUMAN_PIECE:
                pygame.draw.circle(screen, RED, center, RADIUS)
            elif piece == AI_PIECE:
                pygame.draw.circle(screen, YELLOW, center, RADIUS)

    # Stats / info panel at the bottom
    pygame.draw.rect(screen, GREY, (0, HEIGHT, WIDTH, PANEL_HEIGHT))


def render_panel_text(screen, font, lines):
    for i, line in enumerate(lines):
        text_surface = font.render(line, True, WHITE)
        screen.blit(text_surface, (10, HEIGHT + 5 + i * 22))


# --------------------------------------------------------------------------- #
# Main game loop
# --------------------------------------------------------------------------- #

def main():
    pygame.init()
    screen = pygame.display.set_mode(SIZE)
    pygame.display.set_caption("FourSight — Connect Four (Minimax + Alpha-Beta)")

    font_big = pygame.font.SysFont("arial", 40)
    font_small = pygame.font.SysFont("consolas", 18)

    board = create_board()
    game_over = False
    turn = 0  # 0 = human's turn, 1 = AI's turn

    difficulty_level = 2
    _, depth = DIFFICULTIES[difficulty_level]

    last_ab_nodes = 0
    last_ab_time = 0.0
    last_mm_nodes = None
    last_mm_time = None

    status_message = "Your turn — click a column to drop a piece (Red)."

    draw_board(screen, board, font_small)
    pygame.display.update()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    board = create_board()
                    game_over = False
                    turn = 0
                    last_mm_nodes = None
                    last_mm_time = None
                    status_message = "New game! Your turn (Red)."

                if event.key == pygame.K_1:
                    difficulty_level = 1
                elif event.key == pygame.K_2:
                    difficulty_level = 2
                elif event.key == pygame.K_3:
                    difficulty_level = 3
                if event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    name, depth = DIFFICULTIES[difficulty_level]
                    status_message = f"Difficulty set to {name} (depth={depth})."

                if event.key == pygame.K_c and not game_over:
                    # Run BOTH plain Minimax and Alpha-Beta once, from the
                    # current board, to compare node counts. This can be
                    # slow at higher depths since plain Minimax explores
                    # the full tree — that's the point of the demo!
                    status_message = "Comparing Minimax vs Alpha-Beta... (see console)"
                    render_frame(screen, board, font_small, status_message,
                                 last_ab_nodes, last_ab_time,
                                 last_mm_nodes, last_mm_time, difficulty_level)
                    pygame.display.update()

                    mm_counter = [0]
                    t0 = time.time()
                    minimax(board.copy(), depth, True, mm_counter)
                    last_mm_time = time.time() - t0
                    last_mm_nodes = mm_counter[0]

                    ab_counter = [0]
                    t0 = time.time()
                    minimax_alpha_beta(board.copy(), depth, -math.inf, math.inf,
                                        True, ab_counter)
                    last_ab_time = time.time() - t0
                    last_ab_nodes = ab_counter[0]

                    print("=" * 50)
                    print(f"Depth: {depth}")
                    print(f"Plain Minimax:      {last_mm_nodes} nodes, "
                          f"{last_mm_time:.3f}s")
                    print(f"Alpha-Beta Pruning:  {last_ab_nodes} nodes, "
                          f"{last_ab_time:.3f}s")
                    if last_mm_nodes:
                        reduction = 100 * (1 - last_ab_nodes / last_mm_nodes)
                        print(f"Nodes pruned: {reduction:.1f}%")
                    print("=" * 50)
                    status_message = "Comparison done — see console for details."

            if event.type == pygame.MOUSEBUTTONDOWN and turn == 0 and not game_over:
                x_pos = event.pos[0]
                col = int(math.floor(x_pos / SQUARE_SIZE))

                if 0 <= col < COLUMNS and is_valid_location(board, col):
                    row = get_next_open_row(board, col)
                    drop_piece(board, row, col, HUMAN_PIECE)

                    if winning_move(board, HUMAN_PIECE):
                        status_message = "You win! Press R to play again."
                        game_over = True
                    elif len(get_valid_locations(board)) == 0:
                        status_message = "It's a draw! Press R to play again."
                        game_over = True
                    else:
                        turn = 1
                        status_message = "AI is thinking..."

        # --- AI's turn (runs outside the event loop so it executes promptly) ---
        if turn == 1 and not game_over:
            render_frame(screen, board, font_small, status_message,
                         last_ab_nodes, last_ab_time,
                         last_mm_nodes, last_mm_time, difficulty_level)
            pygame.display.update()

            ab_counter = [0]
            t0 = time.time()
            col, _ = minimax_alpha_beta(
                board, depth, -math.inf, math.inf, True, ab_counter
            )
            last_ab_time = time.time() - t0
            last_ab_nodes = ab_counter[0]

            if col is not None and is_valid_location(board, col):
                row = get_next_open_row(board, col)
                drop_piece(board, row, col, AI_PIECE)

                if winning_move(board, AI_PIECE):
                    status_message = "AI wins! Press R to play again."
                    game_over = True
                elif len(get_valid_locations(board)) == 0:
                    status_message = "It's a draw! Press R to play again."
                    game_over = True
                else:
                    status_message = "Your turn — click a column to drop a piece (Red)."

            turn = 0

        render_frame(screen, board, font_small, status_message,
                     last_ab_nodes, last_ab_time,
                     last_mm_nodes, last_mm_time, difficulty_level)
        pygame.display.update()


def render_frame(screen, board, font_small, status_message,
                  ab_nodes, ab_time, mm_nodes, mm_time, difficulty_level):
    screen.fill(BLACK)
    draw_board(screen, board, font_small)

    name, depth = DIFFICULTIES[difficulty_level]
    lines = [
        f"Status: {status_message}",
        f"Difficulty: {name} (depth={depth})   [1=Easy 2=Medium 3=Hard]   "
        f"[C=Compare]   [R=Restart]",
        f"Last AI move -> Alpha-Beta nodes: {ab_nodes}  time: {ab_time:.3f}s"
        + ("" if mm_nodes is None else
           f"   |   Plain Minimax nodes: {mm_nodes}  time: {mm_time:.3f}s"),
    ]
    render_panel_text(screen, font_small, lines)


if __name__ == "__main__":
    main()