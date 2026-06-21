from Game import Game
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import zscore
from sklearn.metrics import confusion_matrix
from hyperparameters import *

game_state = Game(
    num_players, 
    True, 
    num_flips, 
    alpha=alpha, 
    strikes=strikes, 
    buffer=buffer,
    ban_conf_thresh=.75
)

def setup_gamestate():
    print("Running test and training model...")
    for round in range(rounds):
        #print(f"Round {round+1}")
        game_state.run_test()

    ### ML SECTION ###
    game_state.create_training_dataset()
    game_state.train_anticheat_model()

    game_state.reset()

def test_anticheat():
    rounds = 50
    print("\nTesting anticheat...")
    for round in range(rounds):
        print(f"Round {round+1}")
        game_state.run_test()
        game_state.run_anticheat_model()
    
    cheaters = [p for p in game_state.players if p.cheater]

    banned_cheaters = [c for c in cheaters if c.banned]
    escaped_cheaters = [e for e in cheaters if not e.banned]

    banned_chances = []
    banned_winrates = []
    num_smart_banned = 0
    num_dumb_banned = 0

    escaped_chances = []
    escaped_winrates = []
    num_smart_escapes = 0
    num_dumb_escape = 0

    for b in banned_cheaters:
        banned_chances.append(b.chance)
        banned_winrates.append(b.winrate)
        if b.smart: num_smart_banned += 1
        else: num_dumb_banned += 1

    for e in escaped_cheaters:
        escaped_chances.append(e.chance)
        escaped_winrates.append(e.winrate)
        if e.smart: num_smart_escapes += 1
        else: num_dumb_escape += 1
    
    banned_chances = np.array(banned_chances)
    banned_chances = 1 - banned_chances
    banned_winrates = np.array(banned_winrates)

    escaped_chances = np.array(escaped_chances)
    escaped_chances = 1 - escaped_chances
    escaped_winrates = np.array(escaped_winrates)

    print(f"\nBanned cheater metrics:\nChances: {banned_chances.min():.2f}-{banned_chances.max():.2f}; winrates: {banned_winrates.min():.2f}-{banned_winrates.max():.2f}")
    print(f"\nEscape cheater metrics:\nChances: {escaped_chances.min():.2f}-{escaped_chances.max():.2f}; winrates: {escaped_winrates.min():.2f}-{escaped_winrates.max():.2f}")
    print(F"\nDumb cheaters banned: {num_dumb_banned}/{num_dumb_banned+num_dumb_escape}")
    print(f"\nSmart cheaters banned: {num_smart_banned}/{num_smart_banned+num_smart_escapes}")

if __name__ == "__main__":
    setup_gamestate()
    test_anticheat()