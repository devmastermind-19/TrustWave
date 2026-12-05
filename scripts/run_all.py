"""
Master experiment script: runs all experiments end-to-end.

Trust-Aware Recommendation and Information Diffusion in Social Networks
Student: F233078

Usage: python scripts/run_all.py
"""
import sys
import os
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')
import json
import time
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import yaml

from src.utils.reproducibility import set_global_seed
from src.utils.plotting import (plot_distribution, plot_bar_comparison,
                                 plot_line_chart, plot_spread_over_time, save_figure)
from src.data.loaders import load_ratings, load_trust
from src.data.validation import validate_ratings, validate_trust, check_user_overlap
from src.data.preprocessing import clean_ratings, clean_trust, remap_ids
from src.data.splits import random_split, get_user_item_dicts
from src.network.graph_builder import build_trust_graph, build_trust_adjacency
from src.network.graph_metrics import compute_graph_metrics, get_degree_distributions
from src.recommendation.baselines import GlobalMeanBaseline, UserMeanBaseline, ItemMeanBaseline
from src.recommendation.user_cf import UserBasedCF
from src.recommendation.matrix_factorization import MatrixFactorizationSGD
from src.recommendation.trust_aware import TrustAwareRecommender
from src.recommendation.evaluation import (evaluate_predictions, evaluate_ranking,
                                            compute_coverage)
from src.recommendation.group_recommendation import (GroupRecommender, generate_groups,
                                                      get_candidate_items)
from src.diffusion.independent_cascade import monte_carlo_ic
from src.diffusion.sir_model import monte_carlo_sir
from src.influence.seed_selection import (random_seed_selection, degree_seed_selection,
                                          greedy_influence_maximization)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx


def main():
    start_time = time.time()
    
    # Load config
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'configs', 'default.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    SEED = config['random_seed']
    set_global_seed(SEED)
    
    # Setup output directories
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    figures_dir = os.path.join(base_dir, config['output']['figures_dir'])
    tables_dir = os.path.join(base_dir, config['output']['tables_dir'])
    logs_dir = os.path.join(base_dir, config['output']['logs_dir'])
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    
    # Resolve dataset paths relative to project dir
    ratings_path = os.path.join(base_dir, config['dataset']['ratings_path'])
    trust_path = os.path.join(base_dir, config['dataset']['trust_path'])
    
    print("=" * 70)
    print("PHASE 1: DATA LOADING AND AUDIT")
    print("=" * 70)
    
    # =========================================================================
    # PHASE 1: Data Loading & Audit
    # =========================================================================
    ratings_df = load_ratings(ratings_path)
    trust_df = load_trust(trust_path)
    
    # Validate
    ratings_report = validate_ratings(ratings_df)
    trust_report = validate_trust(trust_df)
    overlap_report = check_user_overlap(ratings_df, trust_df)
    
    print(f"\n--- Ratings Validation ---")
    print(f"  Rows: {ratings_report['total_rows']:,}")
    print(f"  Users: {ratings_report['n_users']:,}, Items: {ratings_report['n_items']:,}")
    print(f"  Sparsity: {ratings_report['sparsity']:.6f}")
    print(f"  Rating distribution: {ratings_report['rating_distribution']}")
    print(f"  Duplicates (user,item): {ratings_report['duplicate_user_item']}")
    print(f"  Issues: {ratings_report['issues']}")
    
    print(f"\n--- Trust Validation ---")
    print(f"  Edges: {trust_report['total_edges']:,}")
    print(f"  Nodes: {trust_report['n_unique_nodes']:,}")
    print(f"  Self-loops: {trust_report['self_loops']}")
    print(f"  Duplicate edges: {trust_report['duplicate_edges']}")
    print(f"  Reciprocity: {trust_report['reciprocity']:.4f}")
    print(f"  Binary trust: {trust_report['is_binary_trust']}")
    print(f"  Issues: {trust_report['issues']}")
    
    print(f"\n--- User Overlap ---")
    for key, val in overlap_report.items():
        print(f"  {key}: {val}")
    
    # Save audit
    audit = {
        'ratings': ratings_report,
        'trust': trust_report,
        'overlap': overlap_report,
    }
    audit_path = os.path.join(tables_dir, 'dataset_audit.json')
    with open(audit_path, 'w') as f:
        json.dump(audit, f, indent=2, default=str)
    print(f"\n[Audit] Saved to {audit_path}")
    
    # =========================================================================
    # PHASE 1b: Data Visualizations
    # =========================================================================
    print("\n--- Generating Data Visualizations ---")
    
    # Rating distribution
    plot_distribution(ratings_df['rating'].values, "Rating Distribution",
                     "Rating", "Count", "01_rating_distribution.png", figures_dir, bins=5)
    
    # User activity distribution
    user_activity = ratings_df.groupby('user_id').size().values
    plot_distribution(user_activity, "User Activity Distribution (Ratings per User)",
                     "Number of Ratings", "Number of Users",
                     "02_user_activity.png", figures_dir, bins=50, log_y=True)
    
    # Item popularity distribution
    item_popularity = ratings_df.groupby('item_id').size().values
    plot_distribution(item_popularity, "Item Popularity Distribution (Ratings per Item)",
                     "Number of Ratings", "Number of Items",
                     "03_item_popularity.png", figures_dir, bins=50, log_y=True)
    
    # =========================================================================
    # PHASE 2: Preprocessing
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 2: PREPROCESSING")
    print("=" * 70)
    
    ratings_clean = clean_ratings(ratings_df)
    trust_clean = clean_trust(trust_df)
    
    ratings_mapped, trust_mapped, user_map, item_map, n_users, n_items = \
        remap_ids(ratings_clean, trust_clean)
    
    # =========================================================================
    # PHASE 3: Build Trust Graph and Compute Metrics
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 3: NETWORK ANALYSIS")
    print("=" * 70)
    
    G = build_trust_graph(trust_mapped)
    graph_metrics = compute_graph_metrics(G)
    
    # Save graph metrics
    metrics_path = os.path.join(tables_dir, 'graph_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(graph_metrics, f, indent=2, default=str)
    
    # Degree distribution plots
    in_degrees, out_degrees = get_degree_distributions(G)
    plot_distribution(in_degrees, "In-Degree Distribution (Trust Network)",
                     "In-Degree", "Frequency",
                     "04_in_degree_distribution.png", figures_dir, bins=50, log_y=True)
    plot_distribution(out_degrees, "Out-Degree Distribution (Trust Network)",
                     "Out-Degree", "Frequency",
                     "05_out_degree_distribution.png", figures_dir, bins=50, log_y=True)
    
    # Network sample visualization
    print("[Plot] Generating network sample visualization...")
    fig, ax = plt.subplots(figsize=(12, 10))
    # Take a subgraph of top-degree nodes for visualization
    top_nodes = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)[:200]
    subG = G.subgraph(top_nodes)
    pos = nx.spring_layout(subG, seed=SEED, k=0.5)
    node_sizes = [min(G.degree(n) * 3, 300) for n in subG.nodes()]
    nx.draw_networkx(subG, pos, ax=ax, node_size=node_sizes,
                     node_color='steelblue', alpha=0.7, with_labels=False,
                     edge_color='gray', arrows=True, arrowsize=5, width=0.3)
    ax.set_title("Trust Network (Top 200 Nodes by Degree)", fontweight='bold')
    save_figure(fig, "06_network_visualization.png", figures_dir)
    
    # =========================================================================
    # PHASE 4: Data Splitting
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 4: TRAIN/VALIDATION/TEST SPLIT")
    print("=" * 70)
    
    train_df, val_df, test_df = random_split(
        ratings_mapped,
        train_ratio=config['splitting']['train_ratio'],
        val_ratio=config['splitting']['val_ratio'],
        test_ratio=config['splitting']['test_ratio'],
        seed=SEED
    )
    
    train_ratings, train_item_ratings = get_user_item_dicts(train_df)
    val_ratings, _ = get_user_item_dicts(val_df)
    test_ratings, _ = get_user_item_dicts(test_df)
    
    all_items = set(ratings_mapped['item_id'].unique())
    
    # Build trust adjacency
    trusted_by, trusters_of = build_trust_adjacency(trust_mapped, n_users)
    
    # =========================================================================
    # PHASE 5: Recommendation Experiments
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 5: RECOMMENDATION EXPERIMENTS")
    print("=" * 70)
    
    rec_results = {}
    
    # --- Baseline Models ---
    print("\n--- Baseline: Global Mean ---")
    gm = GlobalMeanBaseline()
    gm.fit(train_ratings)
    gm_eval = evaluate_predictions(gm, test_ratings)
    rec_results['GlobalMean'] = gm_eval
    print(f"  RMSE={gm_eval['rmse']:.4f}, MAE={gm_eval['mae']:.4f}")
    
    print("\n--- Baseline: User Mean ---")
    um = UserMeanBaseline()
    um.fit(train_ratings)
    um_eval = evaluate_predictions(um, test_ratings)
    rec_results['UserMean'] = um_eval
    print(f"  RMSE={um_eval['rmse']:.4f}, MAE={um_eval['mae']:.4f}")
    
    print("\n--- Baseline: Item Mean ---")
    im = ItemMeanBaseline()
    im.fit(train_ratings)
    im_eval = evaluate_predictions(im, test_ratings)
    rec_results['ItemMean'] = im_eval
    print(f"  RMSE={im_eval['rmse']:.4f}, MAE={im_eval['mae']:.4f}")
    
    # --- User-based CF ---
    print("\n--- User-Based Collaborative Filtering ---")
    ucf = UserBasedCF(
        n_neighbors=config['recommendation']['user_cf']['n_neighbors'],
        similarity=config['recommendation']['user_cf']['similarity'],
        min_common_items=config['recommendation']['user_cf']['min_common_items']
    )
    ucf.fit(train_ratings)
    ucf_eval = evaluate_predictions(ucf, test_ratings)
    rec_results['UserCF'] = ucf_eval
    print(f"  RMSE={ucf_eval['rmse']:.4f}, MAE={ucf_eval['mae']:.4f}")
    
    # --- Matrix Factorization ---
    print("\n--- Matrix Factorization (SGD) ---")
    mf_config = config['recommendation']['matrix_factorization']
    mf = MatrixFactorizationSGD(
        n_factors=mf_config['n_factors'],
        learning_rate=mf_config['learning_rate'],
        regularization=mf_config['regularization'],
        n_epochs=mf_config['n_epochs'],
        min_improvement=mf_config['min_improvement'],
        init_std=mf_config['init_std'],
        seed=SEED
    )
    mf.fit(train_ratings, n_users, n_items, val_ratings)
    mf_eval = evaluate_predictions(mf, test_ratings)
    rec_results['MatrixFactorization'] = mf_eval
    print(f"  RMSE={mf_eval['rmse']:.4f}, MAE={mf_eval['mae']:.4f}")
    
    # --- Trust-Aware Recommendation (Ablation over lambda) ---
    print("\n--- Trust-Aware Recommendation (Lambda Ablation) ---")
    lambda_values = config['recommendation']['trust_aware']['lambda_values']
    trust_ablation = {}
    
    for lam in lambda_values:
        ta = TrustAwareRecommender(mf, trust_lambda=lam)
        ta.fit(train_ratings, trusted_by)
        val_result = evaluate_predictions(ta, val_ratings)
        trust_ablation[lam] = val_result
        print(f"  lambda={lam:.1f}: val RMSE={val_result['rmse']:.4f}, MAE={val_result['mae']:.4f}")
    
    # Select best lambda on validation set
    best_lambda = min(trust_ablation.keys(), key=lambda l: trust_ablation[l]['rmse'])
    print(f"\n  Best lambda = {best_lambda} (val RMSE = {trust_ablation[best_lambda]['rmse']:.4f})")
    
    # Evaluate best trust-aware model on TEST set
    ta_best = TrustAwareRecommender(mf, trust_lambda=best_lambda)
    ta_best.fit(train_ratings, trusted_by)
    ta_eval = evaluate_predictions(ta_best, test_ratings)
    rec_results['TrustAware'] = ta_eval
    rec_results['TrustAware']['best_lambda'] = best_lambda
    print(f"  TrustAware TEST: RMSE={ta_eval['rmse']:.4f}, MAE={ta_eval['mae']:.4f}")
    
    # --- Trust ablation plot ---
    lambdas = sorted(trust_ablation.keys())
    rmse_vals = [trust_ablation[l]['rmse'] for l in lambdas]
    mae_vals = [trust_ablation[l]['mae'] for l in lambdas]
    plot_line_chart(lambdas, {'RMSE': rmse_vals, 'MAE': mae_vals},
                   "Trust Weight (λ) Sensitivity Analysis",
                   "Trust Weight λ", "Error",
                   "07_trust_lambda_sensitivity.png", figures_dir)
    
    # --- Recommendation comparison bar chart ---
    model_names = list(rec_results.keys())
    rmse_values = [rec_results[m]['rmse'] for m in model_names]
    mae_values = [rec_results[m]['mae'] for m in model_names]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    x = np.arange(len(model_names))
    colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
    
    axes[0].bar(x, rmse_values, color=colors, edgecolor='black', alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=45, ha='right')
    axes[0].set_title("RMSE Comparison", fontweight='bold')
    axes[0].set_ylabel("RMSE")
    axes[0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(rmse_values):
        axes[0].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    
    axes[1].bar(x, mae_values, color=colors, edgecolor='black', alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_names, rotation=45, ha='right')
    axes[1].set_title("MAE Comparison", fontweight='bold')
    axes[1].set_ylabel("MAE")
    axes[1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(mae_values):
        axes[1].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    
    fig.suptitle("Recommendation Model Comparison (Test Set)", fontweight='bold', fontsize=14)
    fig.tight_layout()
    save_figure(fig, "08_recommendation_comparison.png", figures_dir)
    
    # --- Ranking Metrics ---
    print("\n--- Ranking Metrics (sampled evaluation) ---")
    ranking_results = {}
    k_values = config['recommendation']['ranking']['k_values']
    threshold = config['recommendation']['ranking']['relevance_threshold']
    
    for name, model in [('UserMean', um), ('UserCF', ucf), ('MF', mf), ('TrustAware', ta_best)]:
        print(f"  Evaluating {name}...")
        rank_eval = evaluate_ranking(model, test_ratings, train_ratings,
                                     all_items, k_values, threshold,
                                     n_sample_users=300, seed=SEED)
        ranking_results[name] = rank_eval
        for k in k_values:
            print(f"    P@{k}={rank_eval[f'precision@{k}']:.4f}, "
                  f"R@{k}={rank_eval[f'recall@{k}']:.4f}, "
                  f"NDCG@{k}={rank_eval[f'ndcg@{k}']:.4f}")
    
    # --- Cold-Start / Sparsity Analysis ---
    print("\n--- Cold-Start / Data Sparsity Analysis ---")
    user_rating_counts = {uid: len(items) for uid, items in train_ratings.items()}
    
    sparsity_groups = {
        'cold (1-5)': [], 'sparse (6-20)': [],
        'medium (21-50)': [], 'active (51+)': []
    }
    
    for uid in test_ratings:
        n_train = user_rating_counts.get(uid, 0)
        if n_train <= 5:
            sparsity_groups['cold (1-5)'].append(uid)
        elif n_train <= 20:
            sparsity_groups['sparse (6-20)'].append(uid)
        elif n_train <= 50:
            sparsity_groups['medium (21-50)'].append(uid)
        else:
            sparsity_groups['active (51+)'].append(uid)
    
    sparsity_results = {}
    for group_name, users in sparsity_groups.items():
        if not users:
            continue
        group_test = {u: test_ratings[u] for u in users if u in test_ratings}
        if not group_test:
            continue
        
        group_eval = {}
        for model_name, model in [('MF', mf), ('TrustAware', ta_best)]:
            predictions = []
            for uid, items in group_test.items():
                for iid, actual in items.items():
                    pred = model.predict(uid, iid)
                    predictions.append((actual, pred))
            
            from src.recommendation.evaluation import compute_rmse, compute_mae
            group_eval[model_name] = {
                'rmse': compute_rmse(predictions),
                'mae': compute_mae(predictions),
                'n_users': len(group_test),
                'n_ratings': len(predictions),
            }
        
        sparsity_results[group_name] = group_eval
        print(f"  {group_name}: {len(group_test)} users, {len(predictions)} ratings")
        for mn, ev in group_eval.items():
            print(f"    {mn}: RMSE={ev['rmse']:.4f}")
    
    # Sparsity plot
    if sparsity_results:
        groups_plot = list(sparsity_results.keys())
        mf_rmse = [sparsity_results[g].get('MF', {}).get('rmse', 0) for g in groups_plot]
        ta_rmse = [sparsity_results[g].get('TrustAware', {}).get('rmse', 0) for g in groups_plot]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(groups_plot))
        width = 0.35
        ax.bar(x - width/2, mf_rmse, width, label='MF', color='steelblue', alpha=0.8)
        ax.bar(x + width/2, ta_rmse, width, label='TrustAware', color='coral', alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(groups_plot)
        ax.set_title("RMSE by User Activity Group", fontweight='bold')
        ax.set_xlabel("User Activity Group (# Training Ratings)")
        ax.set_ylabel("RMSE")
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        save_figure(fig, "09_sparsity_analysis.png", figures_dir)
    
    # Save recommendation results
    rec_results_path = os.path.join(tables_dir, 'recommendation_results.json')
    with open(rec_results_path, 'w') as f:
        json.dump({
            'prediction_metrics': rec_results,
            'ranking_metrics': ranking_results,
            'trust_ablation': {str(k): v for k, v in trust_ablation.items()},
            'sparsity_analysis': sparsity_results,
            'best_lambda': best_lambda,
        }, f, indent=2, default=str)
    
    # =========================================================================
    # PHASE 6: Diffusion Experiments
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 6: DIFFUSION EXPERIMENTS")
    print("=" * 70)
    
    # Use a manageable subgraph for diffusion (largest WCC or sampled)
    if G.number_of_nodes() > 10000:
        # Use largest weakly connected component subgraph for efficiency
        largest_wcc = max(nx.weakly_connected_components(G), key=len)
        # Sample if still too large
        if len(largest_wcc) > 10000:
            rng_sample = np.random.default_rng(SEED)
            sampled_nodes = list(rng_sample.choice(list(largest_wcc), 10000, replace=False))
            G_diff = G.subgraph(sampled_nodes).copy()
        else:
            G_diff = G.subgraph(largest_wcc).copy()
        print(f"[Diffusion] Using subgraph: {G_diff.number_of_nodes()} nodes, "
              f"{G_diff.number_of_edges()} edges")
    else:
        G_diff = G
    
    # --- IC Sensitivity ---
    print("\n--- IC Model: Probability Sensitivity ---")
    ic_probs = config['diffusion']['independent_cascade']['probabilities']
    n_ic_sims = config['diffusion']['independent_cascade']['n_simulations']
    
    # Use degree-based seeds (k=5) for sensitivity analysis
    degree_seeds = degree_seed_selection(G_diff, 5)
    print(f"  Seed nodes (degree-based, k=5): {degree_seeds}")
    
    ic_sensitivity = {}
    for prob in ic_probs:
        result = monte_carlo_ic(G_diff, degree_seeds, prob, n_ic_sims,
                                config['diffusion']['independent_cascade']['max_steps'],
                                SEED)
        ic_sensitivity[prob] = result
        print(f"  p={prob}: mean spread={result['mean_spread']:.1f} ± "
              f"{result['std_spread']:.1f}, 95% CI=[{result['ci_95_lower']:.1f}, "
              f"{result['ci_95_upper']:.1f}]")
    
    # IC spread over time plot
    ic_time_data = {}
    for prob in ic_probs:
        ic_time_data[f'p={prob}'] = ic_sensitivity[prob]['avg_spread_over_time']
    plot_spread_over_time(ic_time_data, "IC Model: Spread Over Time (Varying Probability)",
                         "10_ic_spread_over_time.png", figures_dir)
    
    # IC sensitivity bar chart
    plot_bar_comparison(
        [f'p={p}' for p in ic_probs],
        [ic_sensitivity[p]['mean_spread'] for p in ic_probs],
        "IC Model: Expected Spread vs. Activation Probability",
        "Activation Probability", "Mean Spread",
        "11_ic_sensitivity.png", figures_dir,
        yerr=[ic_sensitivity[p]['std_spread'] for p in ic_probs]
    )
    
    # --- SIR Model ---
    print("\n--- SIR Model ---")
    sir_beta = config['diffusion']['sir']['infection_prob']
    sir_gamma = config['diffusion']['sir']['recovery_prob']
    n_sir_sims = config['diffusion']['sir']['n_simulations']
    
    sir_result = monte_carlo_sir(G_diff, degree_seeds, sir_beta, sir_gamma,
                                  n_sir_sims,
                                  config['diffusion']['sir']['max_steps'],
                                  SEED)
    
    print(f"  SIR (β={sir_beta}, γ={sir_gamma}): "
          f"mean infected={sir_result['mean_total_infected']:.1f} ± "
          f"{sir_result['std_total_infected']:.1f}")
    
    # SIR state plot
    fig, ax = plt.subplots(figsize=(10, 6))
    avg_h = sir_result['avg_history']
    t = range(len(avg_h['S']))
    ax.plot(t, avg_h['S'], label='Susceptible', color='#3498db', linewidth=2)
    ax.plot(t, avg_h['I'], label='Infected', color='#e74c3c', linewidth=2)
    ax.plot(t, avg_h['R'], label='Recovered', color='#2ecc71', linewidth=2)
    ax.set_title(f"SIR Model: State Dynamics (β={sir_beta}, γ={sir_gamma})",
                fontweight='bold')
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Number of Nodes")
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "12_sir_dynamics.png", figures_dir)
    
    # Save diffusion results
    diffusion_results = {
        'ic_sensitivity': {str(k): v for k, v in ic_sensitivity.items()},
        'sir_result': {k: v for k, v in sir_result.items() if k != 'avg_history'},
        'diffusion_graph_size': {
            'nodes': G_diff.number_of_nodes(),
            'edges': G_diff.number_of_edges(),
        },
    }
    diff_path = os.path.join(tables_dir, 'diffusion_results.json')
    with open(diff_path, 'w') as f:
        json.dump(diffusion_results, f, indent=2, default=str)
    
    # =========================================================================
    # PHASE 7: Influence Maximization
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 7: INFLUENCE MAXIMIZATION")
    print("=" * 70)
    
    seed_budgets = config['influence']['seed_budgets']
    ic_prob = 0.02  # Use moderate probability for fair comparison
    n_eval_sims = config['influence']['n_eval_simulations']
    
    influence_results = {}
    
    for k in seed_budgets:
        print(f"\n--- Seed Budget k={k} ---")
        rng_inf = np.random.default_rng(SEED)
        
        # Random selection (average over 10 trials)
        random_spreads = []
        random_times = []
        for trial in range(10):
            t0 = time.time()
            r_seeds = random_seed_selection(G_diff, k, np.random.default_rng(SEED + trial))
            mc = monte_carlo_ic(G_diff, r_seeds, ic_prob, n_eval_sims, 50, SEED)
            random_spreads.append(mc['mean_spread'])
            random_times.append(time.time() - t0)
        
        # Degree-based selection
        t0 = time.time()
        d_seeds = degree_seed_selection(G_diff, k)
        deg_time = time.time() - t0
        mc_deg = monte_carlo_ic(G_diff, d_seeds, ic_prob, n_eval_sims, 50, SEED)
        
        # Greedy (with reduced MC simulations for feasibility)
        greedy_result = greedy_influence_maximization(
            G_diff, k, ic_prob,
            n_simulations=config['influence']['greedy_mc_simulations'],
            max_steps=50, seed=SEED
        )
        # Evaluate greedy seeds with standard MC
        mc_greedy = monte_carlo_ic(G_diff, greedy_result['seeds'], ic_prob,
                                    n_eval_sims, 50, SEED)
        
        influence_results[k] = {
            'random': {
                'mean_spread': float(np.mean(random_spreads)),
                'std_spread': float(np.std(random_spreads)),
                'avg_time': float(np.mean(random_times)),
            },
            'degree': {
                'seeds': list(d_seeds),
                'mean_spread': mc_deg['mean_spread'],
                'std_spread': mc_deg['std_spread'],
                'time': deg_time,
            },
            'greedy': {
                'seeds': list(greedy_result['seeds']),
                'mean_spread': mc_greedy['mean_spread'],
                'std_spread': mc_greedy['std_spread'],
                'time': greedy_result['total_time'],
                'marginal_gains': greedy_result['marginal_gains'],
            },
        }
        
        print(f"  Random:  spread={np.mean(random_spreads):.1f} ± {np.std(random_spreads):.1f}")
        print(f"  Degree:  spread={mc_deg['mean_spread']:.1f} ± {mc_deg['std_spread']:.1f}")
        print(f"  Greedy:  spread={mc_greedy['mean_spread']:.1f} ± {mc_greedy['std_spread']:.1f}")
    
    # Influence maximization plot
    fig, ax = plt.subplots(figsize=(10, 6))
    random_y = [influence_results[k]['random']['mean_spread'] for k in seed_budgets]
    degree_y = [influence_results[k]['degree']['mean_spread'] for k in seed_budgets]
    greedy_y = [influence_results[k]['greedy']['mean_spread'] for k in seed_budgets]
    
    ax.plot(seed_budgets, random_y, 'o-', label='Random', color='#e74c3c', linewidth=2, markersize=8)
    ax.plot(seed_budgets, degree_y, 's-', label='Degree', color='#3498db', linewidth=2, markersize=8)
    ax.plot(seed_budgets, greedy_y, '^-', label='Greedy', color='#2ecc71', linewidth=2, markersize=8)
    ax.set_title("Influence Maximization: Expected Spread vs. Seed Budget",
                fontweight='bold')
    ax.set_xlabel("Seed Budget (k)")
    ax.set_ylabel("Expected Spread")
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "13_influence_maximization.png", figures_dir)
    
    # Runtime comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    for method, color in [('random', '#e74c3c'), ('degree', '#3498db'), ('greedy', '#2ecc71')]:
        times = []
        for k in seed_budgets:
            t = influence_results[k][method].get('time',
                influence_results[k][method].get('avg_time', 0))
            times.append(t)
        ax.plot(seed_budgets, times, 'o-', label=method.capitalize(), color=color,
                linewidth=2, markersize=8)
    ax.set_title("Seed Selection: Runtime Comparison", fontweight='bold')
    ax.set_xlabel("Seed Budget (k)")
    ax.set_ylabel("Runtime (seconds)")
    ax.set_yscale('log')
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "14_runtime_comparison.png", figures_dir)
    
    # Save influence results
    inf_path = os.path.join(tables_dir, 'influence_results.json')
    with open(inf_path, 'w') as f:
        json.dump({str(k): v for k, v in influence_results.items()}, f, indent=2, default=str)
    
    # =========================================================================
    # PHASE 8: Group Recommendation
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 8: GROUP RECOMMENDATION")
    print("=" * 70)
    
    group_rec = GroupRecommender(mf)
    groups = generate_groups(
        train_ratings,
        n_groups=config['group']['n_groups'],
        group_size=config['group']['group_size'],
        seed=SEED
    )
    
    group_results = []
    for gi, group in enumerate(groups):
        candidates = get_candidate_items(group, train_ratings, all_items,
                                          max_candidates=200, seed=SEED + gi)
        if not candidates:
            continue
        
        comparison = group_rec.compare_strategies(
            group, candidates, top_n=config['group']['top_n_items']
        )
        comparison['group_id'] = gi
        comparison['group_members'] = group
        group_results.append(comparison)
        
        if gi < 3:  # Print first 3 groups
            print(f"\n  Group {gi}: members={group}")
            for strat, res in comparison.items():
                if isinstance(res, dict) and 'aggregate_score' in res:
                    print(f"    {strat}: top item={res['top_item_id']}, "
                          f"score={res['aggregate_score']:.3f}, "
                          f"min_sat={res['min_satisfaction']:.3f}, "
                          f"range={res['satisfaction_range']:.3f}")
    
    # Group recommendation comparison plot
    if group_results:
        strategies = ['avg_satisfaction', 'least_misery', 'most_pleasure']
        avg_scores = {s: [] for s in strategies}
        min_sats = {s: [] for s in strategies}
        score_ranges = {s: [] for s in strategies}
        
        for gr in group_results:
            for s in strategies:
                if s in gr and isinstance(gr[s], dict):
                    avg_scores[s].append(gr[s]['aggregate_score'])
                    min_sats[s].append(gr[s]['min_satisfaction'])
                    score_ranges[s].append(gr[s]['satisfaction_range'])
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        strat_labels = ['Avg Satisfaction', 'Least Misery', 'Most Pleasure']
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        # Aggregate score
        vals = [np.mean(avg_scores[s]) for s in strategies]
        axes[0].bar(strat_labels, vals, color=colors, edgecolor='black', alpha=0.8)
        axes[0].set_title("Mean Aggregate Score", fontweight='bold')
        axes[0].set_ylabel("Score")
        axes[0].grid(axis='y', alpha=0.3)
        for i, v in enumerate(vals):
            axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)
        
        # Min satisfaction
        vals = [np.mean(min_sats[s]) for s in strategies]
        axes[1].bar(strat_labels, vals, color=colors, edgecolor='black', alpha=0.8)
        axes[1].set_title("Mean Min-Member Satisfaction", fontweight='bold')
        axes[1].set_ylabel("Min Satisfaction")
        axes[1].grid(axis='y', alpha=0.3)
        for i, v in enumerate(vals):
            axes[1].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)
        
        # Satisfaction range (fairness)
        vals = [np.mean(score_ranges[s]) for s in strategies]
        axes[2].bar(strat_labels, vals, color=colors, edgecolor='black', alpha=0.8)
        axes[2].set_title("Mean Satisfaction Range (Fairness)", fontweight='bold')
        axes[2].set_ylabel("Score Range")
        axes[2].grid(axis='y', alpha=0.3)
        for i, v in enumerate(vals):
            axes[2].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)
        
        fig.suptitle("Group Recommendation Strategy Comparison", fontweight='bold', fontsize=14)
        fig.tight_layout()
        save_figure(fig, "15_group_recommendation.png", figures_dir)
    
    # Save group results
    grp_path = os.path.join(tables_dir, 'group_results.json')
    # Simplify for JSON serialization
    simplified_groups = []
    for gr in group_results:
        sg = {}
        for k_grp, v_grp in gr.items():
            if isinstance(v_grp, dict):
                sg[k_grp] = {kk: vv for kk, vv in v_grp.items()
                            if kk != 'individual_scores'}
            else:
                sg[k_grp] = v_grp
        simplified_groups.append(sg)
    with open(grp_path, 'w') as f:
        json.dump(simplified_groups, f, indent=2, default=str)
    
    # =========================================================================
    # PHASE 9: Integrated Experiment (Recommendation + Diffusion)
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 9: INTEGRATED RECOMMENDATION + DIFFUSION")
    print("=" * 70)
    
    # Select a recommended item from the first group's top recommendation
    if group_results:
        first_group = group_results[0]
        rec_item = first_group.get('avg_satisfaction', {}).get('top_item_id', None)
        group_members = first_group.get('group_members', [])
        
        if rec_item is not None:
            print(f"\n  Recommended item: {rec_item}")
            print(f"  Delivered to group: {group_members}")
            
            # Simulate diffusion from group members as seeds
            seed_set = set(group_members) & set(G_diff.nodes())
            if seed_set:
                int_results = {}
                for prob_int in [0.01, 0.02, 0.05]:
                    mc_int = monte_carlo_ic(G_diff, seed_set, prob_int, 200, 50, SEED)
                    int_results[prob_int] = mc_int
                    print(f"    IC (p={prob_int}): spread from group = "
                          f"{mc_int['mean_spread']:.1f} ± {mc_int['std_spread']:.1f}")
                
                # Compare with degree-based seeds of same size
                deg_seeds_int = degree_seed_selection(G_diff, len(seed_set))
                for prob_int in [0.01, 0.02, 0.05]:
                    mc_deg_int = monte_carlo_ic(G_diff, deg_seeds_int, prob_int, 200, 50, SEED)
                    print(f"    IC (p={prob_int}): spread from degree seeds = "
                          f"{mc_deg_int['mean_spread']:.1f} ± {mc_deg_int['std_spread']:.1f}")
    
    # =========================================================================
    # PHASE 10: Summary
    # =========================================================================
    total_time = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"Total runtime: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    print(f"\nResults saved to:")
    print(f"  Tables: {tables_dir}")
    print(f"  Figures: {figures_dir}")
    
    # Save summary
    summary = {
        'total_runtime_seconds': total_time,
        'dataset': {
            'n_ratings': len(ratings_clean),
            'n_trust_edges': len(trust_clean),
            'n_users': n_users,
            'n_items': n_items,
        },
        'best_recommendation': {
            'model': min(rec_results.keys(), key=lambda m: rec_results[m]['rmse']),
            'rmse': min(r['rmse'] for r in rec_results.values()),
        },
        'trust_aware': {
            'best_lambda': best_lambda,
            'test_rmse': ta_eval['rmse'],
        },
        'figures_generated': len([f for f in os.listdir(figures_dir)
                                  if f.endswith('.png')]),
    }
    summary_path = os.path.join(tables_dir, 'experiment_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"\nBest model: {summary['best_recommendation']['model']} "
          f"(RMSE={summary['best_recommendation']['rmse']:.4f})")
    print(f"Trust-aware best lambda={best_lambda}, test RMSE={ta_eval['rmse']:.4f}")
    print(f"\n{summary['figures_generated']} figures generated.")
    
    return summary


if __name__ == '__main__':
    main()
