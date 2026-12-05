"""
Data validation module — checks integrity and quality of loaded datasets.
"""
import pandas as pd
import numpy as np


def validate_ratings(df: pd.DataFrame) -> dict:
    """
    Validate ratings DataFrame and return quality report.
    
    Returns:
        Dictionary with validation results and statistics.
    """
    report = {
        'total_rows': len(df),
        'columns': list(df.columns),
        'dtypes': {col: str(df[col].dtype) for col in df.columns},
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': int(df.duplicated().sum()),
        'duplicate_user_item': int(df.duplicated(subset=['user_id', 'item_id']).sum()),
        'n_users': int(df['user_id'].nunique()),
        'n_items': int(df['item_id'].nunique()),
        'n_ratings': len(df),
        'rating_min': float(df['rating'].min()),
        'rating_max': float(df['rating'].max()),
        'rating_mean': float(df['rating'].mean()),
        'rating_std': float(df['rating'].std()),
        'rating_distribution': df['rating'].value_counts().sort_index().to_dict(),
        'sparsity': 1.0 - len(df) / (df['user_id'].nunique() * df['item_id'].nunique()),
        'user_activity_stats': {
            'mean': float(df.groupby('user_id').size().mean()),
            'median': float(df.groupby('user_id').size().median()),
            'min': int(df.groupby('user_id').size().min()),
            'max': int(df.groupby('user_id').size().max()),
            'std': float(df.groupby('user_id').size().std()),
        },
        'item_popularity_stats': {
            'mean': float(df.groupby('item_id').size().mean()),
            'median': float(df.groupby('item_id').size().median()),
            'min': int(df.groupby('item_id').size().min()),
            'max': int(df.groupby('item_id').size().max()),
            'std': float(df.groupby('item_id').size().std()),
        },
        'issues': [],
    }
    
    # Check for issues
    if report['missing_values']['user_id'] > 0 or report['missing_values']['item_id'] > 0:
        report['issues'].append("Missing user_id or item_id values found")
    if report['duplicate_user_item'] > 0:
        report['issues'].append(f"{report['duplicate_user_item']} duplicate (user, item) pairs found")
    invalid_ratings = df[(df['rating'] < 1) | (df['rating'] > 5)]
    if len(invalid_ratings) > 0:
        report['issues'].append(f"{len(invalid_ratings)} ratings outside [1, 5] range")
    
    if not report['issues']:
        report['issues'].append("No data quality issues detected")
    
    return report


def validate_trust(df: pd.DataFrame) -> dict:
    """
    Validate trust DataFrame and return quality report.
    
    Returns:
        Dictionary with validation results and statistics.
    """
    all_nodes = set(df['trustor'].unique()) | set(df['trustee'].unique())
    
    # Check for self-loops
    self_loops = df[df['trustor'] == df['trustee']]
    
    # Check for duplicate edges
    duplicate_edges = df.duplicated(subset=['trustor', 'trustee']).sum()
    
    # Reciprocity: edges where both (a,b) and (b,a) exist
    edge_set = set(zip(df['trustor'], df['trustee']))
    reciprocal = sum(1 for a, b in edge_set if (b, a) in edge_set)
    
    report = {
        'total_edges': len(df),
        'columns': list(df.columns),
        'dtypes': {col: str(df[col].dtype) for col in df.columns},
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_edges': int(duplicate_edges),
        'n_unique_nodes': len(all_nodes),
        'n_trustors': int(df['trustor'].nunique()),
        'n_trustees': int(df['trustee'].nunique()),
        'self_loops': len(self_loops),
        'trust_value_distribution': df['trust_value'].value_counts().to_dict(),
        'is_binary_trust': bool(set(df['trust_value'].unique()).issubset({0, 1})),
        'is_directed': True,  # Epinions trust is directed (A trusts B ≠ B trusts A)
        'reciprocity': reciprocal / len(edge_set) if len(edge_set) > 0 else 0.0,
        'density': len(df) / (len(all_nodes) * (len(all_nodes) - 1)) if len(all_nodes) > 1 else 0.0,
        'issues': [],
    }
    
    if len(self_loops) > 0:
        report['issues'].append(f"{len(self_loops)} self-loop(s) found")
    if duplicate_edges > 0:
        report['issues'].append(f"{duplicate_edges} duplicate edge(s) found")
    
    if not report['issues']:
        report['issues'].append("No data quality issues detected")
    
    return report


def check_user_overlap(ratings_df: pd.DataFrame, trust_df: pd.DataFrame) -> dict:
    """Check overlap between rating users and trust-network users."""
    rating_users = set(ratings_df['user_id'].unique())
    trust_users = set(trust_df['trustor'].unique()) | set(trust_df['trustee'].unique())
    
    overlap = rating_users & trust_users
    only_ratings = rating_users - trust_users
    only_trust = trust_users - rating_users
    
    return {
        'rating_users': len(rating_users),
        'trust_users': len(trust_users),
        'overlap': len(overlap),
        'only_in_ratings': len(only_ratings),
        'only_in_trust': len(only_trust),
        'overlap_ratio_of_rating_users': len(overlap) / len(rating_users) if rating_users else 0,
        'overlap_ratio_of_trust_users': len(overlap) / len(trust_users) if trust_users else 0,
    }
