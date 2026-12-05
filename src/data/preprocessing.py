"""
Data preprocessing — cleaning, filtering, and ID remapping.
"""
import pandas as pd
import numpy as np


def clean_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean ratings data:
    - Remove duplicates (keep last occurrence for each user-item pair)
    - Remove rows with missing values
    - Clip ratings to valid range [1, 5]
    """
    n_before = len(df)
    df = df.dropna()
    df = df.drop_duplicates(subset=['user_id', 'item_id'], keep='last')
    df['rating'] = df['rating'].clip(1.0, 5.0)
    n_after = len(df)
    print(f"[Preprocessing] Ratings: {n_before:,} -> {n_after:,} (removed {n_before - n_after:,})")
    return df.reset_index(drop=True)


def clean_trust(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean trust data:
    - Remove self-loops
    - Remove duplicate edges
    - Remove rows with missing values
    """
    n_before = len(df)
    df = df.dropna()
    df = df[df['trustor'] != df['trustee']]  # Remove self-loops
    df = df.drop_duplicates(subset=['trustor', 'trustee'], keep='first')
    n_after = len(df)
    print(f"[Preprocessing] Trust: {n_before:,} -> {n_after:,} (removed {n_before - n_after:,})")
    return df.reset_index(drop=True)


def remap_ids(ratings_df: pd.DataFrame, trust_df: pd.DataFrame):
    """
    Remap user and item IDs to contiguous integers starting from 0.
    This is necessary for matrix-based operations.
    
    Returns:
        ratings_df, trust_df (remapped), user_id_map, item_id_map
    """
    # Collect all user IDs from both datasets
    all_users = sorted(set(ratings_df['user_id'].unique()) | 
                       set(trust_df['trustor'].unique()) | 
                       set(trust_df['trustee'].unique()))
    all_items = sorted(ratings_df['item_id'].unique())
    
    user_id_map = {old: new for new, old in enumerate(all_users)}
    item_id_map = {old: new for new, old in enumerate(all_items)}
    
    # Remap ratings
    ratings_df = ratings_df.copy()
    ratings_df['user_id'] = ratings_df['user_id'].map(user_id_map)
    ratings_df['item_id'] = ratings_df['item_id'].map(item_id_map)
    
    # Remap trust
    trust_df = trust_df.copy()
    trust_df['trustor'] = trust_df['trustor'].map(user_id_map)
    trust_df['trustee'] = trust_df['trustee'].map(user_id_map)
    
    # Drop rows where mapping failed (users in trust but not in combined set)
    trust_df = trust_df.dropna().astype({'trustor': np.int32, 'trustee': np.int32})
    
    n_users = len(user_id_map)
    n_items = len(item_id_map)
    print(f"[Preprocessing] Remapped: {n_users:,} users, {n_items:,} items")
    
    return ratings_df, trust_df, user_id_map, item_id_map, n_users, n_items
