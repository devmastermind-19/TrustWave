"""
Independent Cascade Model (ICM) for information diffusion.

Reference: Kempe, Kleinberg & Tardos (2003), "Maximizing the Spread of Influence
through a Social Network", KDD.

In the IC model:
- Nodes are either active or inactive
- When a node u becomes active at step t, it gets ONE chance to activate each
  inactive neighbor v with probability p(u,v)
- If successful, v becomes active at step t+1
- Once active, a node stays active forever
- Process terminates when no new activations occur
"""
import numpy as np
import networkx as nx
from collections import defaultdict


def independent_cascade(G: nx.DiGraph, seeds: set, prob: float = 0.05,
                        max_steps: int = 50, rng: np.random.Generator = None) -> dict:
    """
    Run a single Independent Cascade simulation.
    
    Args:
        G: Directed graph (edges represent potential influence paths)
        seeds: Set of initially active (seed) nodes
        prob: Constant activation probability for each edge
        max_steps: Maximum simulation steps
        rng: NumPy random generator for reproducibility
        
    Returns:
        Dict with:
        - 'activated': set of all activated nodes
        - 'spread': total number of activated nodes
        - 'steps': number of steps until termination
        - 'activated_per_step': list of sets, one per step
    """
    if rng is None:
        rng = np.random.default_rng(42)
    
    # Initialize
    active = set(seeds)
    newly_active = set(seeds)
    activated_per_step = [set(seeds)]
    
    for step in range(1, max_steps + 1):
        if not newly_active:
            break
        
        next_active = set()
        
        for u in newly_active:
            # Each newly active node tries to activate its out-neighbors
            if u not in G:
                continue
            for v in G.successors(u):
                if v not in active:
                    # One activation attempt with probability p
                    if rng.random() < prob:
                        next_active.add(v)
        
        # Update active sets
        active.update(next_active)
        newly_active = next_active
        activated_per_step.append(set(next_active))
    
    return {
        'activated': active,
        'spread': len(active),
        'steps': len(activated_per_step) - 1,
        'activated_per_step': activated_per_step,
    }


def ic_degree_based_prob(G: nx.DiGraph, seeds: set, max_steps: int = 50,
                         rng: np.random.Generator = None) -> dict:
    """
    IC model with degree-based probability: p(u,v) = 1 / in_degree(v).
    
    This models the idea that influence is divided among all incoming connections.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    
    active = set(seeds)
    newly_active = set(seeds)
    activated_per_step = [set(seeds)]
    
    for step in range(1, max_steps + 1):
        if not newly_active:
            break
        
        next_active = set()
        for u in newly_active:
            if u not in G:
                continue
            for v in G.successors(u):
                if v not in active:
                    in_deg = G.in_degree(v)
                    p = 1.0 / in_deg if in_deg > 0 else 0.0
                    if rng.random() < p:
                        next_active.add(v)
        
        active.update(next_active)
        newly_active = next_active
        activated_per_step.append(set(next_active))
    
    return {
        'activated': active,
        'spread': len(active),
        'steps': len(activated_per_step) - 1,
        'activated_per_step': activated_per_step,
    }


def monte_carlo_ic(G: nx.DiGraph, seeds: set, prob: float = 0.05,
                   n_simulations: int = 200, max_steps: int = 50,
                   seed: int = 42) -> dict:
    """
    Estimate expected spread via Monte Carlo simulation.
    
    Args:
        n_simulations: Number of independent simulations
        
    Returns:
        Dict with mean_spread, std_spread, individual results
    """
    rng = np.random.default_rng(seed)
    spreads = []
    durations = []
    
    # Track average spread over time
    max_timestep = 0
    all_cumulative = []
    
    for i in range(n_simulations):
        sim_rng = np.random.default_rng(rng.integers(0, 2**31))
        result = independent_cascade(G, seeds, prob, max_steps, sim_rng)
        spreads.append(result['spread'])
        durations.append(result['steps'])
        
        # Cumulative spread per step
        cumulative = []
        total = 0
        for step_set in result['activated_per_step']:
            total += len(step_set)
            cumulative.append(total)
        all_cumulative.append(cumulative)
        if len(cumulative) > max_timestep:
            max_timestep = len(cumulative)
    
    # Compute average spread over time
    avg_spread_over_time = []
    for t in range(max_timestep):
        values = [c[t] if t < len(c) else c[-1] for c in all_cumulative]
        avg_spread_over_time.append(float(np.mean(values)))
    
    return {
        'mean_spread': float(np.mean(spreads)),
        'std_spread': float(np.std(spreads)),
        'median_spread': float(np.median(spreads)),
        'min_spread': int(np.min(spreads)),
        'max_spread': int(np.max(spreads)),
        'mean_duration': float(np.mean(durations)),
        'n_simulations': n_simulations,
        'avg_spread_over_time': avg_spread_over_time,
        'ci_95_lower': float(np.percentile(spreads, 2.5)),
        'ci_95_upper': float(np.percentile(spreads, 97.5)),
    }
