"""
User-based Collaborative Filtering.

Predicts ratings based on similar users' preferences.
Uses cosine similarity or Pearson correlation for user-user similarity.
"""
import numpy as np
from collections import defaultdict


class UserBasedCF:
    """
    User-based Collaborative Filtering with configurable similarity measure.
    
    Prediction formula:
        r_hat(u, i) = mu_u + (sum_{v in N(u)} sim(u,v) * (r_vi - mu_v)) /
                              (sum_{v in N(u)} |sim(u,v)|)
    
    where N(u) are the top-K most similar users who have rated item i.
    """
    
    def __init__(self, n_neighbors: int = 30, similarity: str = 'cosine',
                 min_common_items: int = 3):
        self.n_neighbors = n_neighbors
        self.similarity = similarity
        self.min_common_items = min_common_items
        self.name = f"UserCF({similarity}, k={n_neighbors})"
        
        # Fitted data
        self.user_ratings = {}
        self.item_users = defaultdict(set)
        self.user_means = {}
        self.global_mean = None
        self._sim_cache = {}
    
    def fit(self, train_ratings: dict):
        """
        Fit the model using training ratings.
        
        Args:
            train_ratings: {user_id: {item_id: rating}}
        """
        self.user_ratings = train_ratings
        self._sim_cache = {}
        
        # Build item->user index for fast lookup
        self.item_users = defaultdict(set)
        all_ratings = []
        for uid, items in train_ratings.items():
            for iid, r in items.items():
                self.item_users[iid].add(uid)
                all_ratings.append(r)
            self.user_means[uid] = np.mean(list(items.values()))
        
        self.global_mean = np.mean(all_ratings) if all_ratings else 3.0
        print(f"[{self.name}] Fitted with {len(self.user_ratings):,} users")
    
    def _compute_similarity(self, u: int, v: int) -> float:
        """Compute similarity between users u and v."""
        # Check cache
        key = (min(u, v), max(u, v))
        if key in self._sim_cache:
            return self._sim_cache[key]
        
        # Find common items
        u_items = self.user_ratings.get(u, {})
        v_items = self.user_ratings.get(v, {})
        common = set(u_items.keys()) & set(v_items.keys())
        
        if len(common) < self.min_common_items:
            self._sim_cache[key] = 0.0
            return 0.0
        
        u_vals = np.array([u_items[i] for i in common])
        v_vals = np.array([v_items[i] for i in common])
        
        if self.similarity == 'cosine':
            norm_u = np.linalg.norm(u_vals)
            norm_v = np.linalg.norm(v_vals)
            if norm_u == 0 or norm_v == 0:
                sim = 0.0
            else:
                sim = float(np.dot(u_vals, v_vals) / (norm_u * norm_v))
        elif self.similarity == 'pearson':
            u_mean = np.mean(u_vals)
            v_mean = np.mean(v_vals)
            u_dev = u_vals - u_mean
            v_dev = v_vals - v_mean
            denom = np.sqrt(np.sum(u_dev**2)) * np.sqrt(np.sum(v_dev**2))
            if denom == 0:
                sim = 0.0
            else:
                sim = float(np.dot(u_dev, v_dev) / denom)
        else:
            raise ValueError(f"Unknown similarity: {self.similarity}")
        
        self._sim_cache[key] = sim
        return sim
    
    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating for user_id on item_id.
        
        Uses weighted average of similar users' deviations from their means.
        Falls back to user mean or global mean for insufficient neighbors.
        """
        if user_id not in self.user_ratings:
            return self.global_mean
        
        u_mean = self.user_means.get(user_id, self.global_mean)
        
        # Find users who rated this item (candidates for neighbors)
        candidate_users = self.item_users.get(item_id, set()) - {user_id}
        
        if not candidate_users:
            return u_mean
        
        # Compute similarities and select top neighbors
        sims = []
        for v in candidate_users:
            sim = self._compute_similarity(user_id, v)
            if sim > 0:
                sims.append((v, sim))
        
        if not sims:
            return u_mean
        
        # Sort by similarity, take top-k
        sims.sort(key=lambda x: x[1], reverse=True)
        neighbors = sims[:self.n_neighbors]
        
        # Weighted prediction
        weighted_sum = 0.0
        sim_sum = 0.0
        for v, sim in neighbors:
            v_mean = self.user_means.get(v, self.global_mean)
            v_rating = self.user_ratings[v][item_id]
            weighted_sum += sim * (v_rating - v_mean)
            sim_sum += abs(sim)
        
        if sim_sum == 0:
            return u_mean
        
        prediction = u_mean + weighted_sum / sim_sum
        # Clip to valid range
        return float(np.clip(prediction, 1.0, 5.0))
