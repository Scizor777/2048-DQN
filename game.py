import numpy as np
import random

class Game2048:
    def __init__(self):
        self.score = 0
        self.board = np.zeros((4,4), dtype=int)
        self.add_new_value()
        self.add_new_value()

    def add_new_value(self):
        empty_positions = list(zip(*np.where(self.board == 0)))
        if empty_positions:
            position = random.choice(empty_positions)
            self.board[position] = np.random.choice([2,4], p=[0.9,0.1])

    def isGameOver(self):
        if 0 in self.board:
            return False
        for i in range(4):
            for j in range(3):
                if self.board[i,j] == self.board[i,j+1]:
                    return False
        for i in range(4):
            for j in range(3):
                if self.board[j,i] == self.board[j+1,i]:
                    return False
        return True

    @staticmethod
    def move_left_row(row):
        gain = 0
        row = [x for x in row if x != 0]
        i = 0
        while i < len(row)-1:
            if row[i] == row[i+1]:
                row[i] *= 2
                gain += row[i]
                row.pop(i+1)
            i += 1
        row += [0] * (4 - len(row))
        return row, gain

    def step(self, move):
        oldBoard = self.board.copy()
        gain = 0

        if move == 0:
            for i in range(4):
                self.board[i], gain = self.move_left_row(self.board[i])
                self.score += gain
        elif move == 1:
            for i in range(4):
                row, gain = self.move_left_row(self.board[i][::-1])
                self.board[i] = row[::-1]
                self.score += gain
        elif move == 2:
            self.board = self.board.T
            for i in range(4):
                self.board[i], gain = self.move_left_row(self.board[i])
                self.score += gain
            self.board = self.board.T
        elif move == 3:
            self.board = self.board.T
            for i in range(4):
                row, gain = self.move_left_row(self.board[i][::-1])
                self.board[i] = row[::-1]
                self.score += gain
            self.board = self.board.T
        else:
            print("Invalid Move")

        if not np.array_equal(oldBoard, self.board):
            self.add_new_value()

        done = self.isGameOver()
        return self.board.copy(), gain, done

    def reset(self):
        self.board = np.zeros((4,4), dtype=int)
        self.score = 0
        self.add_new_value()
        self.add_new_value()
        return self.board.copy()
    