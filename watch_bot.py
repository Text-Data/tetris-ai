import pygame, random, os, sys
import torch
import torch.nn as nn

def resource_path(rel_path):
    if os.path.exists(rel_path):
        return rel_path
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, rel_path)

MODEL_PATH = resource_path("best_overall.pth")
MOVE_DELAY_MS = 40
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

class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)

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

def draw(scr, g):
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

def main():
    model = Brain()
    try:
        state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Загружена модель: {MODEL_PATH}")

    pygame.init()
    scr = pygame.display.set_mode((SW, SH))
    pygame.display.set_caption("AI Player")
    f1 = pygame.font.SysFont("JetBrainsMono Nerd Font,DejaVu Sans,Segoe UI", 16, True)
    f2 = pygame.font.SysFont("JetBrainsMono Nerd Font,DejaVu Sans,Segoe UI", 34, True)

    g = Tetris()
    last_move = pygame.time.get_ticks()
    done = False

    while not done:
        now = pygame.time.get_ticks()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                done = True
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                g = Tetris()

        if g.state == "start" and (now - last_move >= MOVE_DELAY_MS):
            next_states = g.get_next_states()
            if not next_states:
                g.state = "gameover"
            else:
                actions = list(next_states.keys())
                feats = torch.tensor(list(next_states.values()), dtype=torch.float32)
                with torch.no_grad():
                    preds = model(feats).squeeze(-1)
                    best_idx = torch.argmax(preds).item()
                g.play_step(*actions[best_idx])
            last_move = now

        draw(scr, g)
        scr.blit(f1.render(f"SCORE: {g.score}   LINES: {g.lines_total}", True, TXT), (g.bx, 12))

        if g.state == "gameover":
            ov = pygame.Surface((SW, SH), pygame.SRCALPHA)
            ov.fill((10, 10, 15, 200))
            scr.blit(ov, (0, 0))
            t1 = f2.render("GAME OVER", True, (244, 63, 94))
            t2 = f1.render("ESC - рестарт", True, TXT)
            scr.blit(t1, t1.get_rect(center=(SW // 2, SH // 2 - 20)))
            scr.blit(t2, t2.get_rect(center=(SW // 2, SH // 2 + 25)))

        pygame.display.flip()

    pygame.quit()

if __name__ == "__main__":
    main()
