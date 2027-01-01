import pygame
import torch
import torch.nn as nn
from tetris_core import SW, SH, TXT, Tetris, draw_board, get_font, get_model_path

MOVE_DELAY_MS = 40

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

def main():
    model_path = get_model_path("best_overall.pth")
    model = Brain()
    try:
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Загружена модель: {model_path}")

    pygame.init()
    scr = pygame.display.set_mode((SW, SH))
    pygame.display.set_caption("AI Player")
    f1 = get_font(16, bold=True)
    f2 = get_font(34, bold=True)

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

        draw_board(scr, g)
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
