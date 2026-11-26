"""
AIML Lab - Experiment 3: Tic-Tac-Toe

Aim
    Build a two-player Tic-Tac-Toe game that runs in the terminal.

Theory
    The 3x3 board is a list of 3 rows, with '-' for an empty cell. After every
    move we check the three rows, three columns and two diagonals for a win,
    then check whether any empty cell is left for a draw. There is no AI here -
    both players type their move, so this is a simple state-based game loop.

Complexity
    A win check scans a fixed 8 lines of 3 cells, so it is O(1); the whole game
    lasts at most 9 moves.

Run
    python 03_tictactoe.py
    Enter a move as row,column (1 to 3), for example: 2,3
"""

import random

EMPTY = "-"


def InitializeBoard():
    """Make a fresh 3x3 board full of '-'."""
    return [[EMPTY for _ in range(3)] for _ in range(3)]


def DisplayBoard(board):
    print()
    for row in board:
        print(" | ".join(row))
        print("-" * 9)
    print()


def CheckWin(board, player):
    # rows and columns
    for i in range(3):
        if all(board[i][j] == player for j in range(3)):
            return True
        if all(board[j][i] == player for j in range(3)):
            return True
    # the two diagonals
    if board[0][0] == board[1][1] == board[2][2] == player:
        return True
    if board[0][2] == board[1][1] == board[2][0] == player:
        return True
    return False


def CheckDraw(board):
    return all(cell != EMPTY for row in board for cell in row)


def PlayerMove(board, player):
    """Keep asking until the player enters a free cell."""
    while True:
        move = input(f"Player {player}, enter your move as row,col: ")
        try:
            row, col = (int(part.strip()) - 1 for part in move.split(","))
            if row not in range(3) or col not in range(3):
                print("Row and column must be between 1 and 3. Try again.")
            elif board[row][col] != EMPTY:
                print("That cell is already taken. Try again.")
            else:
                board[row][col] = player
                return
        except (ValueError, TypeError):
            print("Invalid input. Use the format row,col - for example 2,3.")


def PlayTicTacToe():
    board = InitializeBoard()
    current = random.choice(["X", "O"])  # toss for the first turn
    print("Tic-Tac-Toe! First move:", current)
    DisplayBoard(board)

    while True:
        PlayerMove(board, current)
        DisplayBoard(board)

        if CheckWin(board, current):
            print(f"Player {current} wins!")
            break
        if CheckDraw(board):
            print("It's a draw!")
            break

        current = "O" if current == "X" else "X"


if __name__ == "__main__":
    PlayTicTacToe()
