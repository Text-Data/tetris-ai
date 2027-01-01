import pygame, random, os, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

MAX_GENERATIONS = 50
GEN_TIMEOUT_SEC = 180
POP_SIZE = 50
GAMES_PER_BOT = 3
CPU_WORKERS = max(1, (os.cpu_count() or 4) - 1)
CHECKPOINT_PATH = "checkpoint.pth"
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
        self.score, self.state, self.bx, self.by = 0, "start", 50, 45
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
        self.score += 1 + (lines ** 2) * 10
        self.new_fig()
        if self.hit():
            self.state = "gameover"

def compute_states_worker(game):
    if game.state == "gameover":
        return None
    return game.get_next_states()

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
    # Запускаем пул воркеров ДО инициализации PyTorch / GPU контекста
    with ProcessPoolExecutor(max_workers=CPU_WORKERS) as executor:
        import torch
        import torch.nn as nn
        try:
            import torch_directml
            device = torch_directml.device()
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        class Brain(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(4, 32),
                    nn.ReLU(),
                    nn.Linear(32, 1)
                )
                for p in self.parameters():
                    p.requires_grad = False

            def forward(self, x):
                return self.net(x)

        def evolve(population, scores, generation, elite_size=8, base_mutation=0.12):
            ranked = [brain for _, brain in sorted(zip(scores, population), key=lambda x: x[0], reverse=True)]
            new_pop = ranked[:elite_size]
            mutation_strength = max(0.02, base_mutation * (0.95 ** generation))
            while len(new_pop) < len(population):
                pool = ranked[:15]
                p1, p2 = random.sample(pool, 2)
                child = Brain().to(device)
                with torch.no_grad():
                    for c_param, p1_param, p2_param in zip(child.parameters(), p1.parameters(), p2.parameters()):
                        mask = torch.rand_like(c_param) > 0.5
                        c_param.copy_(torch.where(mask, p1_param, p2_param))
                        mut_mask = (torch.rand_like(c_param) < 0.25).float()
                        noise = torch.randn_like(c_param) * mutation_strength * mut_mask
                        c_param.add_(noise)
                new_pop.append(child)
            return new_pop

        def save_checkpoint(path, population, generation, best_ever_score):
            data = {
                "generation": generation,
                "best_ever_score": best_ever_score,
                "population": [
                    {k: v.cpu() for k, v in brain.state_dict().items()}
                    for brain in population
                ]
            }
            torch.save(data, path)

        def load_checkpoint(path):
            if not os.path.exists(path):
                return None
            try:
                data = torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                data = torch.load(path, map_location="cpu")
            population = []
            for state in data["population"]:
                brain = Brain().to(device)
                brain.load_state_dict(state)
                population.append(brain)
            return population, data["generation"], data["best_ever_score"]

        pygame.init()
        scr = pygame.display.set_mode((SW, SH))
        pygame.display.set_caption(f"Tetris AI Training [{device}]")
        f1 = pygame.font.SysFont("JetBrainsMono Nerd Font,DejaVu Sans,Segoe UI", 14, True)

        loaded = load_checkpoint(CHECKPOINT_PATH)
        if loaded:
            population, generation, best_ever_score = loaded
            print(f">> Загружен чекпоинт: поколение {generation}, рекорд {best_ever_score}")
        else:
            population = [Brain().to(device) for _ in range(POP_SIZE)]
            generation = 1
            best_ever_score = 0

        games = [[Tetris() for _ in range(GAMES_PER_BOT)] for _ in range(POP_SIZE)]
        render_mode = True
        done = False
        gen_start_time = time.time()

        while not done:
            now = time.time()
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    save_checkpoint(CHECKPOINT_PATH, population, generation, best_ever_score)
                    print(">> Прогресс сохранён перед выходом.")
                    done = True
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_r:
                        render_mode = not render_mode
                    elif e.key == pygame.K_s:
                        save_checkpoint(CHECKPOINT_PATH, population, generation, best_ever_score)
                        print(f">> Мгновенное сохранение (поколение {generation}) выполнено!")
            if done:
                break

            flat_games = [g for bot_games in games for g in bot_games]
            all_next_states = list(executor.map(compute_states_worker, flat_games, chunksize=18))
            alive_count = 0
            idx = 0

            with torch.no_grad():
                for i in range(POP_SIZE):
                    for j in range(GAMES_PER_BOT):
                        g = games[i][j]
                        next_states = all_next_states[idx]
                        idx += 1
                        if g.state == "gameover":
                            continue
                        if not next_states:
                            g.state = "gameover"
                            continue
                        alive_count += 1
                        actions = list(next_states.keys())
                        feats = torch.tensor(list(next_states.values()), dtype=torch.float32, device=device)
                        scores_pred = population[i](feats).squeeze(-1)
                        best_action_idx = torch.argmax(scores_pred).item()
                        g.play_step(*actions[best_action_idx])

            timeout_reached = (now - gen_start_time) >= GEN_TIMEOUT_SEC
            if alive_count == 0 or timeout_reached:
                scores = [sum(g.score for g in bot_games) / GAMES_PER_BOT for bot_games in games]
                best_idx = int(np.argmax(scores))
                max_score = int(scores[best_idx])
                avg_score = sum(scores) / POP_SIZE
                reason = f" [Таймаут {GEN_TIMEOUT_SEC}с]" if timeout_reached else ""
                print(f"Поколение: {generation} | Рекорд (ср.): {max_score} | Средний: {avg_score:.1f}{reason}")
                if max_score > best_ever_score:
                    best_ever_score = max_score
                    cpu_weights = {k: v.cpu() for k, v in population[best_idx].state_dict().items()}
                    torch.save(cpu_weights, "best_overall.pth")
                    print(f">> Новый абсолютный рекорд: {best_ever_score}! Обновлён best_overall.pth")
                if MAX_GENERATIONS is not None and generation >= MAX_GENERATIONS:
                    save_checkpoint(CHECKPOINT_PATH, population, generation, best_ever_score)
                    print(f"Достигнут лимит поколений ({MAX_GENERATIONS}). Обучение завершено!")
                    done = True
                    continue
                population = evolve(population, scores, generation)
                generation += 1
                save_checkpoint(CHECKPOINT_PATH, population, generation, best_ever_score)
                games = [[Tetris() for _ in range(GAMES_PER_BOT)] for _ in range(POP_SIZE)]
                alive_count = POP_SIZE * GAMES_PER_BOT
                gen_start_time = time.time()

            if render_mode and not done:
                active_games = [g for bot_games in games for g in bot_games]
                best_g_idx = int(np.argmax([g.score if g.state != "gameover" else -1 for g in active_games]))
                draw(scr, active_games[best_g_idx])
                status = f"{int(max(0, GEN_TIMEOUT_SEC - (now - gen_start_time)))}s"
                info = f"GEN:{generation} | ALIVE:{alive_count} | TOP:{active_games[best_g_idx].score} | {status}"
                scr.blit(f1.render(info, True, TXT), (10, 14))
                pygame.display.flip()

        pygame.quit()

if __name__ == "__main__":
    main()
