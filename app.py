import multiprocessing
import os
import sys

# Важно: импортируем ваши скрипты
import train_tetris
import watch_bot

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
            if not os.path.exists("best_overall.pth"):
                print("\n[ERROR] File 'best_overall.pth' not found next to the .exe!")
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
    # ОБЯЗАТЕЛЬНО для работы ProcessPoolExecutor внутри .exe на Windows!
    multiprocessing.freeze_support()
    main()
