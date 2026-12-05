"""
Trust-Aware Recommendation.

Combines preference-based prediction with trust-based prediction:
    r_hat(u,i) = (1 - lambda) * r_pref(u,i) + lambda * r_trust(u,i)

Trust prediction uses ratings from trusted neighbors:
    r_trust(u,i) = mean of r(v,i) for trusted neighbors v who have rated item i

When lambda=0: pure preference-based prediction.
When lambda=1: pure trust-based prediction.
"""
import numpy as np
from collections import defaultdict


class TrustAwareRecommender:
    """
    Combines any preference-based recommender with trust neighbor information.
    
    The trust component averages ratings from trusted users for the target item.
    The final prediction blends preference and trust predictions using lambda.
    """
    
    def __init__(self, base_recommender, trust_lambda: float = 0.3):
        """
        Args:
            base_recommender: Any recommender with .predict(user_id, item_id) method.
            trust_lambda: Weight for trust component (0=preference only, 1=trust only).
        """
        self.base = base_recommender
        self.trust_lambda = trust_lambda
        self.name = f"TrustAware(lambda={trust_lambda}, base={base_recommender.name})"
        
        # Trust network: user -> list of users they trust
        self.trusted_by = {}
        # Training ratings for looking up trusted users' ratings
        self.train_ratings = {}
        self.user_means = {}
        self.global_mean = 3.0
    
    def fit(self, train_ratings: dict, trusted_by: dict):
        """
        Fit the trust-aware model.
        
        Args:
            train_ratings: {user_id: {item_id: rating}}
            trusted_by: {user_id: [list of user_ids they trust]}
        """
        self.train_ratings = train_ratings
        self.trusted_by = trusted_by
        
        all_ratings = []
        for uid, items in train_ratings.items():
            ratings = list(items.values())
            self.user_means[uid] = np.mean(ratings)
            all_ratings.extend(ratings)
        self.global_mean = np.mean(all_ratings) if all_ratings else 3.0
        
        # Count users with trust connections
        users_with_trust = sum(1 for u in train_ratings if u in trusted_by and len(trusted_by[u]) > 0)
        print(f"[{self.name}] {users_with_trust:,} users have trust connections out of "
              f"{len(train_ratings):,} rated users")
    
    def predict_trust(self, user_id: int, item_id: int) -> float:
        """
        Predict using trusted neighbors' ratings.
        
        Returns the mean rating from trusted users who have rated item_id.
        Falls back to user mean or global mean if no trusted neighbor rated this item.
        """
        trusted = self.trusted_by.get(user_id, [])
        
        # Gather ratings from trusted neighbors
        neighbor_ratings = []
        for v in trusted:
            if v in self.train_ratings and item_id in self.train_ratings[v]:
                neighbor_ratings.append(self.train_ratings[v][item_id])
        
        if neighbor_ratings:
            return float(np.mean(neighbor_ratings))
        else:
            # Fallback: user mean or global mean
            return self.user_means.get(user_id, self.global_mean)
    
    def predict(self, user_id: int, item_id: int) -> float:
        """
        Combined prediction: (1-lambda) * pref + lambda * trust.
        
        Both components are clipped to [1, 5] before blending.
        """
        r_pref = self.base.predict(user_id, item_id)
        r_trust = self.predict_trust(user_id, item_id)
        
        prediction = (1 - self.trust_lambda) * r_pref + self.trust_lambda * r_trust
        return float(np.clip(prediction, 1.0, 5.0))
    
    def set_lambda(self, new_lambda: float):
        """Update the trust blending weight."""
        self.trust_lambda = new_lambda
        self.name = f"TrustAware(λ={new_lambda}, base={self.base.name})"
