import os
import sys
import random
import pygame

BS, W, H, SW, SH = 22, 10, 20, 320, 500
BG, GRID, TXT = (16, 16, 22), (34, 34, 46), (225, 225, 235)
COLORS = [BG, (168, 85, 247), (34, 211, 238), (249, 115, 22), (74, 222, 128), (244, 63, 94), (250, 204, 21), (96, 165, 250)]

SHAPES = [
    [[1, 5, 9, 13], [4, 5, 6, 7]],
    [[4, 5, 9, 10], [2, 6, 5, 9]],
    [[6, 7, 9, 10], [1, 5, 6, 10]],
    [[1, 2, 5, 9], [0, 4, 5, 6], [1, 5, 9, 8], [4, 5, 6, 10]],
    [[1, 2, 6, 10], [5, 6, 7, 9], [2, 6, 10, 11], [3, 5, 6, 7]],
    [[1, 4, 5, 6], [1, 4, 5, 9], [4, 5, 6, 9], [1, 5, 6, 9]],
    [[1, 2, 5, 6]]
]

def get_app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))

def get_writable_path(filename):
    return os.path.join(get_app_dir(), filename)

def get_model_path(filename="best_overall.pth"):
    external_path = get_writable_path(filename)
    if os.path.exists(external_path):
        return external_path
    bundle_dir = getattr(sys, "_MEIPASS", get_app_dir())
    return os.path.join(bundle_dir, filename)

def get_font(size, bold=True):
    for name in ("JetBrainsMono Nerd Font", "DejaVu Sans", "Segoe UI", "Arial"):
        matched = pygame.font.match_font(name, bold=bold)
        if matched:
            return pygame.font.Font(matched, size)
    return pygame.font.Font(None, size + 4)

def get_board_features(field, lines_cleared):
    heights = [0] * W
    holes = 0
    for c in range(W):
        block_found = False
        for r in range(H):
            if field[r][c] != 0:
                if not block_found:
                    heights[c] = H - r
                    block_found = True
            elif block_found:
                holes += 1
    agg_height = sum(heights)
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(W - 1))
    return [lines_cleared, holes, bumpiness, agg_height]

class Figure:
    def __init__(self, x, y, fig_type=None, color=None):
        self.x, self.y, self.rot = x, y, 0
        self.type = random.randrange(len(SHAPES)) if fig_type is None else fig_type
        self.color = random.randint(1, len(COLORS) - 1) if color is None else color

    def img(self):
        return SHAPES[self.type][self.rot]

class Tetris:
    def __init__(self):
        self.score, self.lines_total, self.state, self.bx, self.by = 0, 0, "start", 50, 45
        self.field = [[0] * W for _ in range(H)]
        self.new_fig()

    def new_fig(self):
        self.fig = Figure(3, -1)

    def hit(self, fig=None, field=None):
        fig = fig or self.fig
        field = field or self.field
        for k in fig.img():
            y, x = k // 4 + fig.y, k % 4 + fig.x
            if y >= H or x >= W or x < 0:
                return True
            if y >= 0 and field[y][x]:
                return True
        return False

    def clear_board(self, field):
        lines = 0
        new_field = [row[:] for row in field]
        for r in range(H - 1, -1, -1):
            while all(new_field[r]):
                lines += 1
                new_field = [[0] * W] + new_field[:r] + new_field[r + 1:]
        return new_field, lines

    def get_next_states(self):
        states = {}
        num_rots = len(SHAPES[self.fig.type])
        for rot in range(num_rots):
            for x in range(-2, W + 2):
                test_fig = Figure(x, -2, self.fig.type, self.fig.color)
                test_fig.rot = rot
                if self.hit(test_fig):
                    continue
                while not self.hit(test_fig):
                    test_fig.y += 1
                test_fig.y -= 1
                if any((k // 4 + test_fig.y) < 0 for k in test_fig.img()):
                    continue
                temp_field = [row[:] for row in self.field]
                for k in test_fig.img():
                    fy, fx = k // 4 + test_fig.y, k % 4 + test_fig.x
                    if 0 <= fy < H and 0 <= fx < W:
                        temp_field[fy][fx] = test_fig.color
                temp_field, lines = self.clear_board(temp_field)
                states[(x, rot)] = get_board_features(temp_field, lines)
        return states

    def play_step(self, x, rot):
        self.fig.rot = rot
        self.fig.x = x
        self.fig.y = -2
        while not self.hit():
            self.fig.y += 1
        self.fig.y -= 1
        if any((k // 4 + self.fig.y) < 0 for k in self.fig.img()):
            self.state = "gameover"
            return
        for k in self.fig.img():
            fy, fx = k // 4 + self.fig.y, k % 4 + self.fig.x
            if 0 <= fy < H and 0 <= fx < W:
                self.field[fy][fx] = self.fig.color
        self.field, lines = self.clear_board(self.field)
        self.lines_total += lines
        self.score += 1 + (lines ** 2) * 10
        self.new_fig()
        if self.hit():
            self.state = "gameover"

def draw_board(scr, g):
    scr.fill(BG)
    pygame.draw.rect(scr, (24, 24, 34), (g.bx, g.by, W * BS, H * BS), border_radius=4)
    for r in range(H):
        for c in range(W):
            rect = (g.bx + BS * c, g.by + BS * r, BS, BS)
            pygame.draw.rect(scr, GRID, rect, 1)
            if g.field[r][c]:
                pygame.draw.rect(scr, COLORS[g.field[r][c]], (rect[0] + 2, rect[1] + 2, BS - 4, BS - 4), border_radius=4)
    for k in g.fig.img():
        fy = k // 4 + g.fig.y
        if fy >= 0:
            x, y = g.bx + BS * (k % 4 + g.fig.x), g.by + BS * fy
            pygame.draw.rect(scr, COLORS[g.fig.color], (x + 2, y + 2, BS - 4, BS - 4), border_radius=4)
