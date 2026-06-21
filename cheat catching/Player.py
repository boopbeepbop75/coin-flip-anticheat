import numpy as np

class Player:
    def __init__(self, name, cheater):
        self.name = name
        self.cheater = cheater
        self.strikes = 0
        self.status = 0
        self.buffer = 0
        self.banned = False
        self.smart = False

        if cheater:
            weight = round(np.random.uniform(.55, .8), 2)
            self.chance = 1 - weight
            if np.random.randint(0, 2) == 1: self.smart = True

        else:
            self.chance = .5

        self.wins = 0
        self.losses = 0
        self.winrate = 0
        self.results = np.array([])
        self.results_full = []

    def flip(self, num_flips, clean=False):
        chance = self.chance
        if clean:
            chance = .5

        if self.cheater and self.smart:
            if np.random.randint(0, 2) == 1:
                chance = .5

        results = (np.random.uniform(0, 1, num_flips) >= chance).astype(int)
        self.results = results
        self.results_full.append(results.tolist())
        wins = np.sum(results == 1)
        losses = np.sum(results == 0)

        self.wins += wins
        self.losses += losses

        self.winrate = round(self.wins / (self.wins + self.losses), 2).item()

    def describe(self):
        print(f"Player {self.name} description:\nCheater: {self.cheater}\nWinrate: {self.winrate}")

    def return_results(self):
        return np.array(self.results_full).ravel()

    def reset(self):
        self.wins = 0
        self.losses = 0
        self.results = np.array([])
        self.results_full = []