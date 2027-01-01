import multiprocessing
import os
import sys
import train_tetris
import watch_bot
from tetris_core import get_model_path

def main():
    while True:
        os.system('cls' if os.name == 'nt' else 'clear')
        print("========================================")
        print("      TETRIS AI (NEUROEVOLUTION)        ")
        print("========================================")
        print("1. Watch AI Play (watch_bot.py)")
        print("2. Train AI from scratch / checkpoint (train_tetris.py)")
        print("0. Exit")
        print("========================================")
        choice = input("Select mode [1/2/0]: ").strip()
        if choice == "1":
            model_path = get_model_path("best_overall.pth")
            if not os.path.exists(model_path):
                print(f"\n[ERROR] File not found: {model_path}")
                input("Press Enter to return...")
                continue
            print("\nStarting AI Demo... (Press ESC in game to restart, close window to return)")
            watch_bot.main()
        elif choice == "2":
            print("\nStarting AI Training... (R - toggle render, S - save checkpoint)")
            train_tetris.main()
        elif choice == "0":
            sys.exit(0)
        else:
            print("\nInvalid choice!")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
