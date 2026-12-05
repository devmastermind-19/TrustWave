"""
Group Recommendation Strategies.

Implements three aggregation strategies for group recommendation:
1. Average Satisfaction: Score(G, i) = mean(r_hat(u, i) for u in G)
2. Least Misery: Score(G, i) = min(r_hat(u, i) for u in G)
3. Most Pleasure: Score(G, i) = max(r_hat(u, i) for u in G)
"""
import numpy as np
from collections import defaultdict


class GroupRecommender:
    """Generates group recommendations using different aggregation strategies."""
    
    def __init__(self, base_recommender):
        """
        Args:
            base_recommender: Any recommender with .predict(user_id, item_id) method
        """
        self.base = base_recommender
        self.name = f"GroupRec(base={base_recommender.name})"
    
    def get_individual_predictions(self, group: list, candidate_items: list) -> dict:
        """
        Get predicted ratings for each group member on each candidate item.
        
        Returns:
            {item_id: {user_id: predicted_rating}}
        """
        predictions = {}
        for iid in candidate_items:
            predictions[iid] = {}
            for uid in group:
                predictions[iid][uid] = self.base.predict(uid, iid)
        return predictions
    
    def average_satisfaction(self, group: list, candidate_items: list,
                             top_n: int = 10) -> list:
        """
        Average Satisfaction: recommends items maximizing average predicted rating.
        
        Score(G, i) = (1/|G|) * sum(r_hat(u, i) for u in G)
        
        Returns:
            List of (item_id, avg_score, individual_scores) tuples, sorted descending.
        """
        predictions = self.get_individual_predictions(group, candidate_items)
        
        scored_items = []
        for iid, user_preds in predictions.items():
            scores = list(user_preds.values())
            avg_score = np.mean(scores)
            scored_items.append((iid, float(avg_score), user_preds))
        
        scored_items.sort(key=lambda x: x[1], reverse=True)
        return scored_items[:top_n]
    
    def least_misery(self, group: list, candidate_items: list,
                     top_n: int = 10) -> list:
        """
        Least Misery: recommends items maximizing the minimum group member satisfaction.
        
        Score(G, i) = min(r_hat(u, i) for u in G)
        
        This ensures no group member is very dissatisfied.
        """
        predictions = self.get_individual_predictions(group, candidate_items)
        
        scored_items = []
        for iid, user_preds in predictions.items():
            scores = list(user_preds.values())
            min_score = min(scores)
            scored_items.append((iid, float(min_score), user_preds))
        
        scored_items.sort(key=lambda x: x[1], reverse=True)
        return scored_items[:top_n]
    
    def most_pleasure(self, group: list, candidate_items: list,
                      top_n: int = 10) -> list:
        """
        Most Pleasure: recommends items maximizing the maximum group member satisfaction.
        
        Score(G, i) = max(r_hat(u, i) for u in G)
        
        This prioritizes items strongly preferred by at least one member.
        """
        predictions = self.get_individual_predictions(group, candidate_items)
        
        scored_items = []
        for iid, user_preds in predictions.items():
            scores = list(user_preds.values())
            max_score = max(scores)
            scored_items.append((iid, float(max_score), user_preds))
        
        scored_items.sort(key=lambda x: x[1], reverse=True)
        return scored_items[:top_n]
    
    def compare_strategies(self, group: list, candidate_items: list,
                           top_n: int = 10) -> dict:
        """
        Compare all three strategies for the same group.
        
        Returns:
            Dict with results for each strategy including fairness metrics.
        """
        avg_results = self.average_satisfaction(group, candidate_items, top_n)
        lm_results = self.least_misery(group, candidate_items, top_n)
        mp_results = self.most_pleasure(group, candidate_items, top_n)
        
        results = {}
        for name, recs in [('avg_satisfaction', avg_results),
                           ('least_misery', lm_results),
                           ('most_pleasure', mp_results)]:
            if recs:
                top_item = recs[0]
                individual_scores = list(top_item[2].values())
                results[name] = {
                    'top_item_id': top_item[0],
                    'aggregate_score': top_item[1],
                    'individual_scores': top_item[2],
                    'score_std': float(np.std(individual_scores)),
                    'min_satisfaction': float(min(individual_scores)),
                    'max_satisfaction': float(max(individual_scores)),
                    'satisfaction_range': float(max(individual_scores) - min(individual_scores)),
                    'all_recommendations': [(iid, score) for iid, score, _ in recs],
                }
        
        return results


def generate_groups(train_ratings: dict, n_groups: int = 10,
                    group_size: int = 5, seed: int = 42,
                    min_ratings: int = 10) -> list:
    """
    Generate random groups of users for group recommendation.
    
    Only includes users with sufficient rating history.
    
    Returns:
        List of groups, each group is a list of user IDs.
    """
    rng = np.random.RandomState(seed)
    
    # Filter users with enough ratings
    eligible_users = [uid for uid, items in train_ratings.items()
                      if len(items) >= min_ratings]
    
    if len(eligible_users) < group_size:
        print(f"[GroupRec] Not enough eligible users ({len(eligible_users)}) for groups")
        return []
    
    groups = []
    for _ in range(n_groups):
        group = list(rng.choice(eligible_users, group_size, replace=False))
        groups.append(group)
    
    print(f"[GroupRec] Generated {len(groups)} groups of size {group_size} "
          f"from {len(eligible_users)} eligible users")
    
    return groups


def get_candidate_items(group: list, train_ratings: dict, all_items: set = None,
                        max_candidates: int = 200, seed: int = 42, **kwargs) -> list:
    """
    Get candidate items for a group: items not already consumed by all members.
    """
    if 'n_candidates' in kwargs:
        max_candidates = kwargs['n_candidates']
        
    if all_items is None:
        all_items = {item for u_items in train_ratings.values() for item in u_items.keys()}

    rng = np.random.RandomState(seed)
    
    # Items consumed by any group member
    consumed = set()
    for uid in group:
        consumed.update(train_ratings.get(uid, {}).keys())
    
    candidates = list(all_items - consumed)
    
    # Sample if too many
    if len(candidates) > max_candidates:
        candidates = list(rng.choice(candidates, max_candidates, replace=False))
    
    return candidates

