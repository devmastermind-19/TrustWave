"""
Baseline recommendation models.
These simple predictors serve as reference points for evaluating complex models.
"""
import numpy as np


class GlobalMeanBaseline:
    """Predicts the global mean rating for all user-item pairs."""
    
    def __init__(self):
        self.global_mean = None
        self.name = "GlobalMean"
    
    def fit(self, train_ratings: dict):
        """
        Fit global mean from training ratings.
        
        Args:
            train_ratings: {user_id: {item_id: rating}}
        """
        all_ratings = []
        for user_items in train_ratings.values():
            all_ratings.extend(user_items.values())
        self.global_mean = np.mean(all_ratings)
        print(f"[{self.name}] Global mean = {self.global_mean:.4f}")
    
    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating: always returns global mean."""
        return self.global_mean


class UserMeanBaseline:
    """Predicts the user's mean rating, falling back to global mean for cold-start."""
    
    def __init__(self):
        self.user_means = {}
        self.global_mean = None
        self.name = "UserMean"
    
    def fit(self, train_ratings: dict):
        """Compute per-user mean ratings."""
        all_ratings = []
        for uid, items in train_ratings.items():
            ratings = list(items.values())
            self.user_means[uid] = np.mean(ratings)
            all_ratings.extend(ratings)
        self.global_mean = np.mean(all_ratings)
        print(f"[{self.name}] Fitted {len(self.user_means)} user means, "
              f"global mean = {self.global_mean:.4f}")
    
    def predict(self, user_id: int, item_id: int) -> float:
        return self.user_means.get(user_id, self.global_mean)


class ItemMeanBaseline:
    """Predicts the item's mean rating, falling back to global mean."""
    
    def __init__(self):
        self.item_means = {}
        self.global_mean = None
        self.name = "ItemMean"
    
    def fit(self, train_ratings: dict, item_ratings: dict = None):
        """Compute per-item mean ratings."""
        all_ratings = []
        item_sums = {}
        item_counts = {}
        
        for uid, items in train_ratings.items():
            for iid, r in items.items():
                all_ratings.append(r)
                item_sums[iid] = item_sums.get(iid, 0.0) + r
                item_counts[iid] = item_counts.get(iid, 0) + 1
        
        self.global_mean = np.mean(all_ratings)
        self.item_means = {iid: item_sums[iid] / item_counts[iid] 
                          for iid in item_sums}
        print(f"[{self.name}] Fitted {len(self.item_means)} item means, "
              f"global mean = {self.global_mean:.4f}")
    
    def predict(self, user_id: int, item_id: int) -> float:
        return self.item_means.get(item_id, self.global_mean)
