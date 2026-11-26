# Program to Implement Tic-Tac-Toe Game
# AIML Practical 3

EMPTY = '-'


def InitializeBoard():
    return [[EMPTY for _ in range(3)] for _ in range(3)]


def DisplayBoard(board):
    print()
    for row in board:
        print(' | '.join(row))
        print('-' * 9)
    print()


def CheckWin(board, player):
    for i in range(3):
        if all(board[i][j] == player for j in range(3)):
            return True
        if all(board[j][i] == player for j in range(3)):
            return True
    if board[0][0] == board[1][1] == board[2][2] == player:
        return True
    if board[0][2] == board[1][1] == board[2][0] == player:
        return True
    return False


def CheckDraw(board):
    return all(cell != EMPTY for row in board for cell in row)


def PlayerMove(board, player):
    while True:
        move = input("Player " + player + ", enter your move as row,col: ")
        try:
            row, col = (int(part.strip()) - 1 for part in move.split(','))
            if row not in range(3) or col not in range(3):
                print("Use numbers from 1 to 3. Try again.")
            elif board[row][col] != EMPTY:
                print("Cell already taken. Try again.")
            else:
                board[row][col] = player
                return
        except ValueError:
            print("Invalid input. Example: 2,3")


def PlayTicTacToe():
    board = InitializeBoard()
    current = 'X'   # X plays first
    print("Tic-Tac-Toe! X starts.")
    DisplayBoard(board)

    while True:
        PlayerMove(board, current)
        DisplayBoard(board)

        if CheckWin(board, current):
            print("Player " + current + " wins!")
            break
        if CheckDraw(board):
            print("It's a draw!")
            break

        current = 'O' if current == 'X' else 'X'


PlayTicTacToe()
