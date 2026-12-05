"""
Graph construction from trust data using NetworkX.
Builds directed graph since Epinions trust is directional (A trusts B).
"""
import networkx as nx
import pandas as pd
import numpy as np
from collections import defaultdict


def build_trust_graph(trust_df: pd.DataFrame) -> nx.DiGraph:
    """
    Build a directed trust graph from the trust DataFrame.
    
    Each edge (u, v) means user u trusts user v.
    Edge weight is the trust_value (binary 1 in Epinions).
    
    Args:
        trust_df: DataFrame with columns [trustor, trustee, trust_value]
        
    Returns:
        NetworkX DiGraph
    """
    G = nx.DiGraph()
    
    for _, row in trust_df.iterrows():
        G.add_edge(int(row['trustor']), int(row['trustee']),
                    weight=float(row['trust_value']))
    
    print(f"[Graph] Built directed trust graph: {G.number_of_nodes():,} nodes, "
          f"{G.number_of_edges():,} edges")
    
    return G


def build_trust_adjacency(trust_df: pd.DataFrame, n_users: int) -> dict:
    """
    Build trust adjacency lists for fast neighbor lookup.
    
    Returns:
        trusted_by: {user: [list of users they trust]}
        trusters_of: {user: [list of users who trust them]}
    """
    trusted_by = defaultdict(list)  # user -> who they trust (out-neighbors)
    trusters_of = defaultdict(list)  # user -> who trusts them (in-neighbors)
    
    for _, row in trust_df.iterrows():
        u, v = int(row['trustor']), int(row['trustee'])
        trusted_by[u].append(v)
        trusters_of[v].append(u)
    
    return dict(trusted_by), dict(trusters_of)
