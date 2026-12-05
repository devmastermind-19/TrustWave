"""
Graph metrics computation for network analysis.
"""
import networkx as nx
import numpy as np
from collections import Counter


def compute_graph_metrics(G: nx.DiGraph) -> dict:
    """
    Compute comprehensive network statistics for a directed trust graph.
    
    Args:
        G: Directed NetworkX graph
        
    Returns:
        Dictionary of computed metrics
    """
    metrics = {}
    
    # Basic counts
    metrics['n_nodes'] = G.number_of_nodes()
    metrics['n_edges'] = G.number_of_edges()
    metrics['density'] = nx.density(G)
    
    # Degree statistics
    in_degrees = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]
    
    metrics['avg_in_degree'] = float(np.mean(in_degrees)) if in_degrees else 0
    metrics['avg_out_degree'] = float(np.mean(out_degrees)) if out_degrees else 0
    metrics['max_in_degree'] = max(in_degrees) if in_degrees else 0
    metrics['max_out_degree'] = max(out_degrees) if out_degrees else 0
    metrics['median_in_degree'] = float(np.median(in_degrees)) if in_degrees else 0
    metrics['median_out_degree'] = float(np.median(out_degrees)) if out_degrees else 0
    
    # Isolated nodes (no edges at all)
    isolated = [n for n in G.nodes() if G.in_degree(n) == 0 and G.out_degree(n) == 0]
    metrics['n_isolated_nodes'] = len(isolated)
    
    # Connected components (weakly connected for directed graph)
    n_wcc = nx.number_weakly_connected_components(G)
    metrics['n_weakly_connected_components'] = n_wcc
    
    # Largest weakly connected component
    if n_wcc > 0:
        largest_wcc = max(nx.weakly_connected_components(G), key=len)
        metrics['largest_wcc_size'] = len(largest_wcc)
        metrics['largest_wcc_fraction'] = len(largest_wcc) / G.number_of_nodes()
    
    # Strongly connected components
    n_scc = nx.number_strongly_connected_components(G)
    metrics['n_strongly_connected_components'] = n_scc
    largest_scc = max(nx.strongly_connected_components(G), key=len)
    metrics['largest_scc_size'] = len(largest_scc)
    
    # Reciprocity
    metrics['reciprocity'] = nx.reciprocity(G)
    
    # Clustering coefficient (for directed graph, uses triadic closure)
    # Sample for large graphs to avoid excessive computation
    if G.number_of_nodes() <= 50000:
        metrics['avg_clustering'] = nx.average_clustering(G)
    else:
        sample_nodes = list(G.nodes())[:10000]
        clustering = nx.clustering(G, nodes=sample_nodes)
        metrics['avg_clustering'] = float(np.mean(list(clustering.values())))
        metrics['clustering_note'] = "Computed on sample of 10,000 nodes"
    
    # Degree centrality (top nodes)
    in_centrality = nx.in_degree_centrality(G)
    out_centrality = nx.out_degree_centrality(G)
    
    top_in = sorted(in_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
    top_out = sorted(out_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
    
    metrics['top_10_in_degree_centrality'] = [(int(n), round(c, 6)) for n, c in top_in]
    metrics['top_10_out_degree_centrality'] = [(int(n), round(c, 6)) for n, c in top_out]
    
    print(f"[Metrics] Network: {metrics['n_nodes']:,} nodes, {metrics['n_edges']:,} edges")
    print(f"  Density: {metrics['density']:.6f}")
    print(f"  Avg in-degree: {metrics['avg_in_degree']:.2f}, Avg out-degree: {metrics['avg_out_degree']:.2f}")
    print(f"  Weakly connected components: {n_wcc}")
    print(f"  Largest WCC: {metrics['largest_wcc_size']:,} ({metrics['largest_wcc_fraction']:.2%})")
    print(f"  Reciprocity: {metrics['reciprocity']:.4f}")
    print(f"  Avg clustering: {metrics['avg_clustering']:.4f}")
    
    return metrics


def get_degree_distributions(G: nx.DiGraph) -> tuple:
    """Get in-degree and out-degree distributions."""
    in_degrees = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]
    return in_degrees, out_degrees
