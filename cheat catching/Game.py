import numpy as np
from Player import Player
from scipy import stats
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import hyperparameters as H

class Game:
    def __init__(self, num_players, add_cheaters, num_flips, alpha=.1, strikes=2, buffer=1, ban_conf_thresh=.7) -> None:
        if add_cheaters:
            type_player = np.random.randint(0, 2, num_players).astype(bool)
        else:
            type_player = np.zeros(num_players).astype(bool)

        self.players = np.array([
            Player(player, type_player[player])
            for player in range(num_players)
        ])

        self.num_flips = num_flips
        self.alpha = alpha
        self.strikes = strikes
        self.buffer = buffer
        self.ban_conf_thresh = ban_conf_thresh

        self.winrates = []
        self.anticheat_results = []
    
    def run_test(self):
        for player in self.players:
            #if player.strikes < self.strikes:
            player.flip(self.num_flips)

    def clean_run(self):
        for player in self.players:
            if player.strikes >= self.strikes or player.banned: 
                #continue
                pass
            player.flip(self.num_flips, clean=True)
            self.winrates.append(player.winrate)

    def run_anticheat(self):
        num_banned = 0
        clean_winrates = np.array(self.winrates)
        for player in self.players:
            if player.banned: continue
            percentile = stats.percentileofscore(clean_winrates, player.winrate)
            if (1 - self.alpha) * 100 < percentile:
                player.strikes += 1
                if player.strikes >= self.strikes: 
                    player.banned = True
                    num_banned += 1
            else:
                if player.buffer >= self.buffer:
                    player.strikes -= 1
                    player.strikes = max(0, player.strikes)
                    player.buffer = 0
                else:
                    player.buffer += 1
        print(f"Num players banned: {num_banned}\n")

    def get_anticheat_results(self):
        for player in self.players:
            if player.strikes >= self.strikes:
                self.anticheat_results.append([player.cheater.astype(int), 1])
            else:
                self.anticheat_results.append([player.cheater.astype(int), 0])

    def create_training_dataset(self):
        # We need to import your Hyperparameters file to get the round interval
        # (Assuming it is imported as `import hyperparameters as H` or similar)
        import hyperparameters as H 

        all_player_results = np.stack([player.return_results() for player in self.players])
        num_players = all_player_results.shape[0]

        # Lists to accumulate our snapshots
        X_accumulated = []
        y_accumulated = []

        # Initialize trackers
        max_win_tracker = np.zeros(num_players)
        current_win_streak_tracker = np.zeros(num_players)
        max_loss_tracker = np.zeros(num_players)
        current_loss_streak_tracker = np.zeros(num_players)
        
        # We track running wins to calculate winrates on the fly
        wins_tracker = np.zeros(num_players)

        for flip in range(all_player_results.shape[1]):
            flip_results = all_player_results[:, flip]
            wins_tracker += flip_results

            inverted_flip_results = (~flip_results.astype(bool)).astype(int)

            # Update streaks
            current_win_streak_tracker = (current_win_streak_tracker + 1) * flip_results
            max_win_tracker = np.maximum(current_win_streak_tracker, max_win_tracker)

            current_loss_streak_tracker = (current_loss_streak_tracker + 1) * inverted_flip_results
            max_loss_tracker = np.maximum(current_loss_streak_tracker, max_loss_tracker)

            # Check if we reached the end of a round (e.g., flip 49, 99, 149...)
            current_flips = flip + 1
            if current_flips % H.num_flips == 0:
                # 1. Calculate running winrate up to this point
                current_winrates = wins_tracker / current_flips

                # 2. Log-normalize the streaks using the current amount of flips
                norm_win_streaks = max_win_tracker / np.log2(current_flips)
                norm_loss_streaks = max_loss_tracker / np.log2(current_flips)

                # 3. Create a 1D array of the current flip count for all players
                flip_count_feature = np.full(num_players, current_flips)

                # 4. Stack these 4 features into a temporary 2D snapshot for this round
                # Shape: (num_players, 4)
                round_X = np.stack([
                    current_winrates, 
                    norm_win_streaks, 
                    norm_loss_streaks, 
                    flip_count_feature
                ]).T

                # Append this round's snapshots to our master list
                X_accumulated.append(round_X)
                
                # Append the cheater labels (always the same for each player)
                round_y = np.array([player.cheater for player in self.players])
                y_accumulated.append(round_y)

        # Combine all the round snapshots into one giant 2D matrix
        self.X = np.vstack(X_accumulated)
        self.y = np.concatenate(y_accumulated).astype(int)

        print(f"Dataset generation complete!")
        print(f"X shape: {self.X.shape}") # Will be (num_players * num_rounds, 4)
        print(f"y shape: {self.y.shape}")

    def create_live_dataset(self):
        # Filter for only active players
        active_players = [p for p in self.players if not p.banned]
        self.active_players = active_players # Save this mapping!

        # Gather results only for active players (now they will all have the exact same length!)
        all_player_results = np.stack([p.return_results() for p in active_players])
        all_player_winrates = np.array([p.winrate for p in active_players])

        ### Feature engineering section ###
        print(f"all_player_results shape: {all_player_results.shape}")
        print(f"winrates: {all_player_winrates.shape}; min: {all_player_winrates.min()}; max: {all_player_winrates.max()}")

        max_win_tracker = np.zeros(all_player_results.shape[0]) # zero initial max streak for each player
        current_win_streak_tracker = np.zeros(all_player_results.shape[0]) # zero initial max streak for each player
        max_loss_tracker = np.zeros(all_player_results.shape[0]) # zero initial max streak for each player
        current_loss_streak_tracker = np.zeros(all_player_results.shape[0]) # zero initial max streak for each player

        # Formula = (current streak + 1) * current flip
        #
        # current flip: 0 (loss) resets, 1 (win) keeps same

        for flip in range(all_player_results.shape[1]): #Loop through each flip
            flip_results = all_player_results[:, flip]

            inverted_flip_results = ~flip_results.astype(bool)
            inverted_flip_results = inverted_flip_results.astype(int)

            current_win_streak_tracker = (current_win_streak_tracker + 1) * flip_results
            max_win_tracker = np.maximum(current_win_streak_tracker, max_win_tracker)

            current_loss_streak_tracker = (current_loss_streak_tracker + 1) * inverted_flip_results
            max_loss_tracker = np.maximum(current_loss_streak_tracker, max_loss_tracker)

        
        #Normalize max win and loss streaks
        # Normlize with log to keep probability in line with a variable amount of flips
        max_win_tracker = max_win_tracker / np.log2(all_player_results.shape[1])
        max_loss_tracker = max_loss_tracker / np.log2(all_player_results.shape[1])

        flip_count_feature = np.full(all_player_results.shape[0], all_player_results.shape[1])

        X = np.stack([
            all_player_winrates, 
            max_win_tracker, 
            max_loss_tracker,
            flip_count_feature
        ]).T

        self.X = X
        self.y = np.array([p.cheater for p in active_players]).astype(int)

    def train_anticheat_model(self):
        #Split into training and testing data
        X_train, X_test, y_train, y_test = train_test_split(self.X, self.y, test_size=.2, random_state=42)

        # Initialize xgboost tree
        anticheat = xgb.XGBClassifier(
            n_estimators=10,
            learning_rate=.1,
            max_depth=5,
        )

        #Train model
        anticheat.fit(X_train, y_train)

        self.anticheat = anticheat

        # Manual confidence threshold
        probabilities = anticheat.predict_proba(X_test)[:, 1]
        predictions = (probabilities > self.ban_conf_thresh).astype(int)

        self.print_anticheat_results(y_test, predictions)

    def run_anticheat_model(self):
        self.create_live_dataset()

        # Predict only for the active players
        probabilities = self.anticheat.predict_proba(self.X)[:, 1]
        predictions = (probabilities > self.ban_conf_thresh).astype(int)

        num_banned = 0

        # ZIP over active_players, not self.players!
        for pred, player in zip(predictions, self.active_players):
            if pred == 1: 
                player.strikes += 1
                if player.strikes >= self.strikes: 
                    player.banned = True
                    num_banned += 1
            else:
                if player.buffer >= self.buffer:
                    player.strikes -= 1
                    player.strikes = max(0, player.strikes)
                    player.buffer = 0
                else:
                    player.buffer += 1

        print(f"Num players banned... {num_banned}")
        
        # We can still evaluate the overall results at the end
        if num_banned > 0:
            banned_indices = np.array([p.banned for p in self.players]).astype(int)
            overall_y = np.array([p.cheater for p in self.players]).astype(int)
            self.print_anticheat_results(overall_y, banned_indices)

    def print_anticheat_results(self, y_test, predictions):
        # 6. Evaluate
        tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()

        print(f"\nTrue Positives (Cheaters caught): {tp}")
        print(f"False Positives (Innocents banned): {fp}")
        print(f"True Negatives (Innocents safe): {tn}")
        print(f"False Negatives (Cheaters missed): {fn}")
        print(f"Innocent wrongly banned %: {(fp / (fp + tn)) * 100:.2f}%")
        print(f"Cheaters banned %: {(tp / (tp + fn)) * 100:.2f}%")


    def reset(self):
        for player in self.players:
            player.reset()