import os
import time
import random
import pygame
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tetris_core import SW, SH, TXT, Tetris, draw_board, get_font, get_writable_path

MAX_GENERATIONS = 50
GEN_TIMEOUT_SEC = 180
POP_SIZE = 50
GAMES_PER_BOT = 3
CPU_WORKERS = max(1, (os.cpu_count() or 4) - 1)
CHECKPOINT_PATH = get_writable_path("checkpoint.pth")
BEST_MODEL_PATH = get_writable_path("best_overall.pth")

def compute_states_worker(game):
    if game.state == "gameover":
        return None
    return game.get_next_states()

def main():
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
        f1 = get_font(14, bold=True)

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
                    print(f">> Прогресс сохранён в {CHECKPOINT_PATH}")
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
                    torch.save(cpu_weights, BEST_MODEL_PATH)
                    print(f">> Новый абсолютный рекорд: {best_ever_score}! Обновлён {BEST_MODEL_PATH}")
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
                draw_board(scr, active_games[best_g_idx])
                status = f"{int(max(0, GEN_TIMEOUT_SEC - (now - gen_start_time)))}s"
                info = f"GEN:{generation} | ALIVE:{alive_count} | TOP:{active_games[best_g_idx].score} | {status}"
                scr.blit(f1.render(info, True, TXT), (10, 14))
                pygame.display.flip()

        pygame.quit()

if __name__ == "__main__":
    main()
