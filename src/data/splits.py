"""
Data splitting — train/validation/test splits for recommendation evaluation.
"""
import pandas as pd
import numpy as np
from collections import defaultdict


def random_split(df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15,
                 test_ratio: float = 0.15, seed: int = 42) -> tuple:
    """
    Random split of ratings into train/validation/test sets.
    
    Args:
        df: Ratings DataFrame
        train_ratio, val_ratio, test_ratio: Split proportions (must sum to 1)
        seed: Random seed for reproducibility
        
    Returns:
        (train_df, val_df, test_df)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"
    
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(df))
    
    n_train = int(len(df) * train_ratio)
    n_val = int(len(df) * val_ratio)
    
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    
    print(f"[Split] Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,}")
    
    # Report cold-start stats
    train_users = set(train_df['user_id'])
    train_items = set(train_df['item_id'])
    val_cold_users = set(val_df['user_id']) - train_users
    test_cold_users = set(test_df['user_id']) - train_users
    val_cold_items = set(val_df['item_id']) - train_items
    test_cold_items = set(test_df['item_id']) - train_items
    
    print(f"  Cold-start users: val={len(val_cold_users)}, test={len(test_cold_users)}")
    print(f"  Cold-start items: val={len(val_cold_items)}, test={len(test_cold_items)}")
    
    return train_df, val_df, test_df


def get_user_item_dicts(df: pd.DataFrame) -> tuple:
    """
    Build user->items and item->users dictionaries from ratings.
    
    Returns:
        user_ratings: {user_id: {item_id: rating}},
        item_ratings: {item_id: {user_id: rating}}
    """
    user_ratings = defaultdict(dict)
    item_ratings = defaultdict(dict)
    
    for _, row in df.iterrows():
        u, i, r = int(row['user_id']), int(row['item_id']), float(row['rating'])
        user_ratings[u][i] = r
        item_ratings[i][u] = r
    
    return dict(user_ratings), dict(item_ratings)
