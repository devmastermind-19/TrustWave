"""
SIR (Susceptible-Infected-Recovered) epidemiological diffusion model.

Reference: Kermack & McKendrick (1927), adapted for network-based spreading.

States:
- S (Susceptible): Has not been infected, can become infected
- I (Infected): Currently infected, can transmit to susceptible neighbors
- R (Recovered): No longer infected, cannot be re-infected or transmit

Transitions:
- S -> I: A susceptible node becomes infected by an infected neighbor with
          probability beta (infection rate)
- I -> R: An infected node recovers with probability gamma (recovery rate)
"""
import numpy as np
import networkx as nx
from collections import defaultdict


def sir_model(G: nx.DiGraph, seeds: set, beta: float = 0.05,
              gamma: float = 0.1, max_steps: int = 50,
              rng: np.random.Generator = None) -> dict:
    """
    Run a single SIR simulation on the network.
    
    Args:
        G: Directed graph
        seeds: Set of initially infected nodes
        beta: Infection probability per edge per timestep
        gamma: Recovery probability per infected node per timestep
        max_steps: Maximum simulation steps
        rng: Random generator for reproducibility
        
    Returns:
        Dict with state counts over time and final states.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    
    nodes = set(G.nodes())
    
    # Initialize states
    infected = set(seeds) & nodes  # Only keep valid seeds
    recovered = set()
    susceptible = nodes - infected
    
    # Track states over time
    history = [{
        'S': len(susceptible),
        'I': len(infected),
        'R': len(recovered),
    }]
    
    for step in range(1, max_steps + 1):
        if not infected:
            break
        
        new_infected = set()
        new_recovered = set()
        
        # Infection: each infected node tries to infect susceptible neighbors
        for u in infected:
            if u not in G:
                continue
            for v in G.successors(u):
                if v in susceptible:
                    if rng.random() < beta:
                        new_infected.add(v)
        
        # Recovery: each infected node recovers with probability gamma
        for u in infected:
            if rng.random() < gamma:
                new_recovered.add(u)
        
        # Update states (order matters: recover before new infections take effect)
        susceptible -= new_infected
        infected -= new_recovered
        recovered |= new_recovered
        infected |= new_infected
        
        history.append({
            'S': len(susceptible),
            'I': len(infected),
            'R': len(recovered),
        })
    
    return {
        'final_susceptible': len(susceptible),
        'final_infected': len(infected),
        'final_recovered': len(recovered),
        'total_ever_infected': len(recovered) + len(infected),  # including seeds
        'history': history,
        'steps': len(history) - 1,
    }


def monte_carlo_sir(G: nx.DiGraph, seeds: set, beta: float = 0.05,
                    gamma: float = 0.1, n_simulations: int = 200,
                    max_steps: int = 50, seed: int = 42) -> dict:
    """
    Estimate expected SIR spread via Monte Carlo simulation.
    """
    rng = np.random.default_rng(seed)
    
    total_infected_list = []
    all_histories = []
    
    for i in range(n_simulations):
        sim_rng = np.random.default_rng(rng.integers(0, 2**31))
        result = sir_model(G, seeds, beta, gamma, max_steps, sim_rng)
        total_infected_list.append(result['total_ever_infected'])
        all_histories.append(result['history'])
    
    # Average history over time
    max_len = max(len(h) for h in all_histories)
    avg_S, avg_I, avg_R = [], [], []
    for t in range(max_len):
        s_vals, i_vals, r_vals = [], [], []
        for h in all_histories:
            if t < len(h):
                s_vals.append(h[t]['S'])
                i_vals.append(h[t]['I'])
                r_vals.append(h[t]['R'])
            else:
                s_vals.append(h[-1]['S'])
                i_vals.append(h[-1]['I'])
                r_vals.append(h[-1]['R'])
        avg_S.append(float(np.mean(s_vals)))
        avg_I.append(float(np.mean(i_vals)))
        avg_R.append(float(np.mean(r_vals)))
    
    return {
        'mean_total_infected': float(np.mean(total_infected_list)),
        'std_total_infected': float(np.std(total_infected_list)),
        'median_total_infected': float(np.median(total_infected_list)),
        'n_simulations': n_simulations,
        'avg_history': {'S': avg_S, 'I': avg_I, 'R': avg_R},
        'ci_95_lower': float(np.percentile(total_infected_list, 2.5)),
        'ci_95_upper': float(np.percentile(total_infected_list, 97.5)),
    }
