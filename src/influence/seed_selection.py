"""
Seed Selection Strategies for Influence Maximization.

Implements:
1. Random selection: Uniform random selection of seed nodes
2. Degree-based selection: Select highest out-degree nodes (for directed graphs)
3. Greedy influence maximization: Iteratively select node with maximum marginal gain

Reference: Kempe, Kleinberg & Tardos (2003), "Maximizing the Spread of Influence
through a Social Network", KDD.

The greedy algorithm provides a (1 - 1/e) approximation guarantee for submodular
influence functions under the IC model. Note: this guarantee assumes exact computation
of the expected spread. With Monte Carlo estimation, the guarantee holds approximately.
"""
import numpy as np
import networkx as nx
import time
from ..diffusion.independent_cascade import monte_carlo_ic


def random_seed_selection(G: nx.DiGraph, k: int, rng: np.random.Generator = None) -> set:
    """
    Select k seed nodes uniformly at random.
    
    Args:
        G: Directed graph
        k: Number of seeds to select
        rng: Random generator
        
    Returns:
        Set of k unique node IDs
    """
    if rng is None:
        rng = np.random.default_rng(42)
    
    nodes = list(G.nodes())
    k = min(k, len(nodes))
    selected = rng.choice(nodes, k, replace=False)
    return set(selected)


def degree_seed_selection(G: nx.DiGraph, k: int) -> set:
    """
    Select top-k nodes by out-degree (most influential by direct connections).
    
    For a directed graph, out-degree measures the number of users a node can
    directly influence. This is appropriate for the IC model where influence
    flows along out-edges.
    
    Args:
        G: Directed graph
        k: Number of seeds to select
        
    Returns:
        Set of k node IDs with highest out-degree
    """
    out_degrees = sorted(G.out_degree(), key=lambda x: x[1], reverse=True)
    k = min(k, len(out_degrees))
    return set(node for node, _ in out_degrees[:k])


def greedy_influence_maximization(G: nx.DiGraph, k: int, prob: float = 0.05,
                                   n_simulations: int = 100, max_steps: int = 50,
                                   seed: int = 42) -> dict:
    """
    Greedy seed selection for influence maximization.
    
    At each step, selects the node v* that maximizes marginal gain:
        v* = argmax_{v not in S} [f(S ∪ {v}) - f(S)]
    
    where f(S) is the expected spread estimated via Monte Carlo IC simulation.
    
    The greedy algorithm achieves a (1-1/e) ≈ 0.632 approximation ratio for
    submodular objectives. The IC model's expected spread is submodular.
    
    Args:
        G: Directed graph
        k: Number of seeds
        prob: IC activation probability
        n_simulations: MC simulations per spread evaluation
        max_steps: Maximum IC steps
        seed: Random seed
        
    Returns:
        Dict with selected seeds, expected spread, and timing info
    """
    rng = np.random.default_rng(seed)
    
    S = set()
    selected_order = []
    marginal_gains = []
    
    print(f"[Greedy IM] Selecting {k} seeds from {G.number_of_nodes()} nodes "
          f"(prob={prob}, mc={n_simulations})")
    
    total_start = time.time()
    current_spread = 0.0
    
    for step in range(k):
        step_start = time.time()
        best_node = None
        best_gain = -1.0
        
        # Evaluate marginal gain for each candidate
        candidates = set(G.nodes()) - S
        
        # For large graphs, sample candidates to make greedy feasible
        if len(candidates) > 500:
            # Use top out-degree nodes as candidates for efficiency
            cand_list = sorted(candidates,
                              key=lambda n: G.out_degree(n), reverse=True)
            candidates = set(cand_list[:500])
        
        for v in candidates:
            test_set = S | {v}
            mc_seed = int(rng.integers(0, 2**31))
            result = monte_carlo_ic(G, test_set, prob, n_simulations,
                                    max_steps, mc_seed)
            gain = result['mean_spread'] - current_spread
            
            if gain > best_gain:
                best_gain = gain
                best_node = v
        
        S.add(best_node)
        current_spread += best_gain
        selected_order.append(best_node)
        marginal_gains.append(best_gain)
        
        step_time = time.time() - step_start
        print(f"  Step {step+1}/{k}: selected node {best_node}, "
              f"marginal gain={best_gain:.2f}, total spread={current_spread:.2f}, "
              f"time={step_time:.1f}s")
    
    total_time = time.time() - total_start
    
    return {
        'seeds': S,
        'selected_order': selected_order,
        'marginal_gains': marginal_gains,
        'expected_spread': current_spread,
        'total_time': total_time,
    }
