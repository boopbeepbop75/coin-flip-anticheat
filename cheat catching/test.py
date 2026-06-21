from Game import Game
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import zscore
from sklearn.metrics import confusion_matrix
from hyperparameters import *

game_state = Game(num_players, True, num_flips, alpha=alpha, strikes=strikes, buffer=buffer)

print("Creating clean, fair dataset")
for round in range(rounds):
    game_state.clean_run()

game_state.reset()

print("Running test")
for round in range(rounds):
    print(f"Round {round+1}")
    game_state.run_test()
    game_state.run_anticheat()

game_state.get_anticheat_results()

# Separate your list of tuples into two separate lists
actuals = [result[0] for result in game_state.anticheat_results]
predictions = [result[1] for result in game_state.anticheat_results]

# Generate the matrix! 
# .ravel() unpacks the matrix directly into the 4 variables
tn, fp, fn, tp = confusion_matrix(actuals, predictions).ravel()

print(f"\nTrue Positives (Cheaters caught): {tp}")
print(f"False Positives (Innocents banned): {fp}")
print(f"True Negatives (Innocents safe): {tn}")
print(f"False Negatives (Cheaters missed): {fn}")
print(f"Innocent wrongly banned %: {(fp / (fp + tn)) * 100:.2f}%")
print(f"Cheaters banned %: {(tp / (tp + fn)) * 100:.2f}%")

banned_results = []
got_away_results = []

for player in game_state.players:
    if not player.cheater: continue

    if player.banned:
        banned_results.append([1-player.chance, player.winrate])
    else:
        got_away_results.append([1-player.chance, player.winrate])

banned_results = np.array(banned_results)
got_away_results = np.array(got_away_results)

print(f"\nNum flips: {rounds*num_flips}\n### Banned ###\nmin winrate banned: {banned_results[:, 1].min()}; max: {banned_results[:, 1].max()}\nmin chance: {banned_results[:, 0].min()}; max chance: {banned_results[:, 0].max()}\n")
print(f"### Escaped ###\nmin winrate got away: {got_away_results[:, 1].min()}; max: {got_away_results[:, 1].max()}\nmin chance: {got_away_results[:, 0].min()}; max chance: {got_away_results[:, 0].max()}\n")
