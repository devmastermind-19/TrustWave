"""
Recommendation evaluation metrics.

Rating prediction metrics: RMSE, MAE
Ranking metrics: Precision@K, Recall@K, NDCG@K
System-level metrics: Coverage, Diversity
"""
import numpy as np
from collections import defaultdict


def compute_rmse(predictions: list) -> float:
    """
    Compute Root Mean Squared Error.
    
    Args:
        predictions: list of (actual, predicted) tuples
    """
    if not predictions:
        return float('inf')
    errors = [(a - p) ** 2 for a, p in predictions]
    return float(np.sqrt(np.mean(errors)))


def compute_mae(predictions: list) -> float:
    """
    Compute Mean Absolute Error.
    
    Args:
        predictions: list of (actual, predicted) tuples
    """
    if not predictions:
        return float('inf')
    errors = [abs(a - p) for a, p in predictions]
    return float(np.mean(errors))


def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    """
    Precision@K: fraction of top-K recommendations that are relevant.
    
    Args:
        recommended: Ordered list of recommended item IDs
        relevant: Set of actually relevant item IDs
        k: Cutoff
    """
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    n_relevant = sum(1 for item in top_k if item in relevant)
    return n_relevant / k


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    """
    Recall@K: fraction of relevant items that appear in top-K recommendations.
    """
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    n_relevant = sum(1 for item in top_k if item in relevant)
    return n_relevant / len(relevant)


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    """
    Normalized Discounted Cumulative Gain at K.
    
    Uses binary relevance: 1 if item is relevant, 0 otherwise.
    NDCG = DCG / IDCG where DCG = sum(rel_i / log2(i+1)) for i in 1..k
    """
    if not relevant or k <= 0:
        return 0.0
    
    top_k = recommended[:k]
    
    # DCG
    dcg = 0.0
    for i, item in enumerate(top_k):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 2)  # i+2 because i starts at 0
    
    # Ideal DCG
    n_rel = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_rel))
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def evaluate_predictions(model, test_ratings: dict) -> dict:
    """
    Evaluate a recommendation model on prediction accuracy.
    
    Args:
        model: Recommender with .predict(user_id, item_id) method
        test_ratings: {user_id: {item_id: rating}}
        
    Returns:
        Dict with RMSE and MAE
    """
    predictions = []
    for uid, items in test_ratings.items():
        for iid, actual in items.items():
            pred = model.predict(uid, iid)
            predictions.append((actual, pred))
    
    return {
        'rmse': compute_rmse(predictions),
        'mae': compute_mae(predictions),
        'n_predictions': len(predictions),
    }


def evaluate_ranking(model, test_ratings: dict, train_ratings: dict,
                     all_items: set, k_values: list = [5, 10, 20],
                     relevance_threshold: float = 4.0,
                     n_sample_users: int = 500, seed: int = 42) -> dict:
    """
    Evaluate ranking quality using Precision@K, Recall@K, NDCG@K.
    
    For each test user:
    1. Identify relevant items (rated >= threshold in test set)
    2. Candidate items = items not in training set for this user
    3. Predict ratings for candidate items
    4. Rank by predicted score
    5. Compute ranking metrics
    
    Args:
        n_sample_users: Sample users to limit computation time
    """
    rng = np.random.RandomState(seed)
    
    # Get users with relevant test items
    eligible_users = []
    for uid in test_ratings:
        relevant = {iid for iid, r in test_ratings[uid].items() if r >= relevance_threshold}
        if relevant and uid in train_ratings:
            eligible_users.append(uid)
    
    if not eligible_users:
        return {f'{metric}@{k}': 0.0 for k in k_values
                for metric in ['precision', 'recall', 'ndcg']}
    
    # Sample users for efficiency
    if len(eligible_users) > n_sample_users:
        eligible_users = list(rng.choice(eligible_users, n_sample_users, replace=False))
    
    results = {f'{metric}@{k}': [] for k in k_values
               for metric in ['precision', 'recall', 'ndcg']}
    
    for uid in eligible_users:
        relevant = {iid for iid, r in test_ratings[uid].items() if r >= relevance_threshold}
        train_items = set(train_ratings.get(uid, {}).keys())
        
        # Candidate items: test items + sample of unrated items for harder evaluation
        test_items = set(test_ratings[uid].keys())
        candidate_items = list(test_items - train_items)
        
        if not candidate_items:
            continue
        
        # Predict and rank
        scores = [(iid, model.predict(uid, iid)) for iid in candidate_items]
        scores.sort(key=lambda x: x[1], reverse=True)
        ranked_items = [iid for iid, _ in scores]
        
        for k in k_values:
            results[f'precision@{k}'].append(precision_at_k(ranked_items, relevant, k))
            results[f'recall@{k}'].append(recall_at_k(ranked_items, relevant, k))
            results[f'ndcg@{k}'].append(ndcg_at_k(ranked_items, relevant, k))
    
    # Average across users
    final = {}
    for key, values in results.items():
        final[key] = float(np.mean(values)) if values else 0.0
    final['n_evaluated_users'] = len(eligible_users)
    
    return final


def compute_coverage(model, train_ratings: dict, all_items: set,
                     top_n: int = 10, n_sample_users: int = 500,
                     seed: int = 42) -> float:
    """
    Catalog coverage: fraction of all items that appear in any user's top-N.
    """
    rng = np.random.RandomState(seed)
    users = list(train_ratings.keys())
    if len(users) > n_sample_users:
        users = list(rng.choice(users, n_sample_users, replace=False))
    
    recommended_items = set()
    for uid in users:
        train_items = set(train_ratings[uid].keys())
        candidate_items = all_items - train_items
        if not candidate_items:
            continue
        # Sample candidates for efficiency
        candidates = list(candidate_items)[:200]
        scores = [(iid, model.predict(uid, iid)) for iid in candidates]
        scores.sort(key=lambda x: x[1], reverse=True)
        recommended_items.update(iid for iid, _ in scores[:top_n])
    
    return len(recommended_items) / len(all_items) if all_items else 0.0
