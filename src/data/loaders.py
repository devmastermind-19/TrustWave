"""
Data loaders for the Epinions dataset.
Loads ratings and trust data from space-delimited text files.
"""
import pandas as pd
import numpy as np
import os


def load_ratings(filepath: str) -> pd.DataFrame:
    """
    Load the Epinions ratings dataset.
    
    Format: space-separated, 3 columns (user_id, item_id, rating), no header.
    Ratings are integers from 1 to 5.
    
    Args:
        filepath: Path to ratings_data.txt
        
    Returns:
        DataFrame with columns: user_id, item_id, rating
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Ratings file not found: {filepath}")
    
    df = pd.read_csv(
        filepath, sep=r'\s+', header=None,
        names=['user_id', 'item_id', 'rating'],
        dtype={'user_id': np.int32, 'item_id': np.int32, 'rating': np.float32}
    )
    
    print(f"[Loader] Loaded {len(df):,} ratings from {filepath}")
    print(f"  Users: {df['user_id'].nunique():,}, Items: {df['item_id'].nunique():,}")
    print(f"  Rating range: [{df['rating'].min()}, {df['rating'].max()}]")
    
    return df


def load_trust(filepath: str) -> pd.DataFrame:
    """
    Load the Epinions trust network.
    
    Format: space-separated, 3 columns (trustor, trustee, trust_value), no header.
    Trust values are binary (1 = trust exists).
    The network is directed: trustor trusts trustee.
    
    Args:
        filepath: Path to trust_data.txt
        
    Returns:
        DataFrame with columns: trustor, trustee, trust_value
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Trust file not found: {filepath}")
    
    df = pd.read_csv(
        filepath, sep=r'\s+', header=None,
        names=['trustor', 'trustee', 'trust_value'],
        dtype={'trustor': np.int32, 'trustee': np.int32, 'trust_value': np.int8}
    )
    
    print(f"[Loader] Loaded {len(df):,} trust edges from {filepath}")
    print(f"  Unique trustors: {df['trustor'].nunique():,}")
    print(f"  Unique trustees: {df['trustee'].nunique():,}")
    print(f"  Trust value distribution: {df['trust_value'].value_counts().to_dict()}")
    
    return df
