import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from scipy.interpolate import PchipInterpolator
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.5

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_FILE = r'C:\Users\Cheng Xu\Downloads\graph_coordinates.xlsx'
OUTPUT_DIR = r'C:\Users\Cheng Xu\MengtingData'

# ── Confidence level ───────────────────────────────────────────────────────
Z_95 = 1.96   # 95 % CI


# ── True data (17 points, X = 7 … 23) ─────────────────────────────────────
def load_true_data(path=DATA_FILE):
    """Extract the unique (X, Y_True) pairs — the 'ground truth'."""
    df = pd.read_excel(path)
    pts = df.drop_duplicates(subset='X')[['X', 'Y_True']].sort_values('X')
    X_all = pts['X'].values.astype(int)
    Y_all = pts['Y_True'].values
    return X_all, Y_all


# ── GP helper ──────────────────────────────────────────────────────────────
def fit_gp(X_train, Y_train):
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=2.0, length_scale_bounds=(0.1, 100.0), nu=2.5)
        + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e2))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel, n_restarts_optimizer=15, normalize_y=True
    )
    gp.fit(np.array(X_train).reshape(-1, 1), np.array(Y_train))
    return gp


# ── Bayesian Optimization loop ─────────────────────────────────────────────
def run_bayesian_optimization(X_all, Y_all, n_iterations=11, random_seed=4):
    """
    Full BO loop:
      - Start with endpoints [7, 23]
      - Each iteration: fit GP, pick the unsampled X with highest uncertainty
      - Record metrics at every step
    """
    np.random.seed(random_seed)

    y_lookup = dict(zip(X_all, Y_all))

    # Initial training set: endpoints
    X_train = [int(X_all[0]), int(X_all[-1])]
    Y_train = [y_lookup[X_train[0]], y_lookup[X_train[1]]]

    history = []

    for iteration in range(n_iterations + 1):
        gp = fit_gp(X_train, Y_train)

        # Predict at ALL 17 true X positions
        Y_pred, Y_std = gp.predict(X_all.reshape(-1, 1), return_std=True)

        # Metrics on ALL 17 points
        residuals_all = Y_all - Y_pred
        mae_all = np.mean(np.abs(residuals_all))
        rmse_all = np.sqrt(np.mean(residuals_all ** 2))

        ci_lower = Y_pred - Z_95 * Y_std
        ci_upper = Y_pred + Z_95 * Y_std
        inside_all = np.sum((Y_all >= ci_lower) & (Y_all <= ci_upper))
        coverage_all = 100.0 * inside_all / len(Y_all)

        # Metrics on TEST POINTS ONLY (unsampled points)
        test_mask = ~np.isin(X_all, X_train)
        n_test = int(np.sum(test_mask))
        if n_test > 0:
            res_test = Y_all[test_mask] - Y_pred[test_mask]
            mae_test = np.mean(np.abs(res_test))
            rmse_test = np.sqrt(np.mean(res_test ** 2))
            inside_test = np.sum(
                (Y_all[test_mask] >= ci_lower[test_mask])
                & (Y_all[test_mask] <= ci_upper[test_mask])
            )
            coverage_test = 100.0 * inside_test / n_test
        else:
            mae_test = rmse_test = coverage_test = 0.0

        history.append({
            'iteration': iteration,
            'n_points': len(X_train),
            'n_test': n_test,
            'X_train': sorted([int(x) for x in X_train]),
            'Y_train': Y_train.copy(),
            'mae': mae_all,
            'rmse': rmse_all,
            'coverage': coverage_all,
            'mae_test': mae_test,
            'rmse_test': rmse_test,
            'coverage_test': coverage_test,
            'gp': gp,
            'Y_pred': Y_pred.copy(),
            'Y_std': Y_std.copy(),
        })

        # Select next point: unsampled X with highest GP uncertainty
        if iteration < n_iterations:
            unsampled_mask = ~np.isin(X_all, X_train)
            if not np.any(unsampled_mask):
                break
            X_candidates = X_all[unsampled_mask]
            _, cand_std = gp.predict(X_candidates.reshape(-1, 1), return_std=True)
            next_x = X_candidates[np.argmax(cand_std)]
            X_train.append(int(next_x))
            Y_train.append(y_lookup[int(next_x)])

    return history


# ── Print iteration table ──────────────────────────────────────────────────
def print_iteration_table(history):
    print("\nFITTING PROCESS - ALL ITERATIONS (95% CI)")
    print("=" * 80)
    print(f"\n{'Iter':<6}{'Points':<9}{'MAE (nm)':<12}{'RMSE (nm)':<12}"
          f"{'Coverage':<12}{'Training X values'}")
    print("-" * 80)
    for h in history:
        x_str = str(h['X_train'])
        print(f"{h['iteration']:<6}{h['n_points']:<9}{h['mae']:<12.2f}"
              f"{h['rmse']:<12.2f}{h['coverage']:<12.1f}{x_str}")
    print("-" * 80)


# ── Summary table for paper ────────────────────────────────────────────────
def print_paper_summary(history):
    """Print the summary table for iterations 1, 3, 8 with test-point-only metrics."""
    iter_map = {h['iteration']: h for h in history}
    selected = [(iter_map[1], 'A'), (iter_map[3], 'B'), (iter_map[8], 'C')]

    print("\n" + "=" * 90)
    print("SUMMARY TABLE FOR PAPER (Iterations 1, 3, 8)")
    print("MAE and RMSE calculated on TEST POINTS ONLY")
    print("=" * 90)
    print(f"\n{'Panel':<8}{'Iteration':<12}{'Training Points':<18}"
          f"{'Test Points':<14}{'MAE (nm)':<12}{'RMSE (nm)':<12}"
          f"{'Coverage (%)':<15}{'Training X'}")
    for h, panel in selected:
        x_str = str(h['X_train'])
        print(f"  {panel:<6}{h['iteration']:<12}{h['n_points']:<18}"
              f"{h['n_test']:<14}{h['mae_test']:<12.2f}{h['rmse_test']:<12.2f}"
              f"{h['coverage_test']:<15.1f}{x_str}")
    print()


# ── Plotting ───────────────────────────────────────────────────────────────
def plot_reference_panels(history, X_all, Y_all, output_path):
    """
    Three-panel figure (D, E, F) from iterations 1, 3, 8 with 95 % CI.
    """
    iter_map = {h['iteration']: h for h in history}
    selected = [iter_map[1], iter_map[3], iter_map[8]]
    labels = ['D', 'E', 'F']

    true_interp = PchipInterpolator(X_all, Y_all)
    X_dense = np.linspace(X_all.min(), X_all.max(), 300)
    Y_true_dense = true_interp(X_dense)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    for idx, (h, label) in enumerate(zip(selected, labels)):
        ax = axes[idx]
        gp = h['gp']
        X_tr = np.array(h['X_train'])
        Y_tr = np.array([dict(zip(X_all, Y_all))[x] for x in X_tr])

        Y_pred, Y_std = gp.predict(X_dense.reshape(-1, 1), return_std=True)

        ci_lower = Y_pred - Z_95 * Y_std
        ci_upper = Y_pred + Z_95 * Y_std

        ax.fill_between(
            X_dense, ci_lower, ci_upper,
            color='#98FB98', alpha=0.7, label='95% Confidence Interval'
        )
        ax.plot(X_dense, Y_true_dense, 'b--', linewidth=1.5, label='True Wavelength')
        ax.plot(X_dense, Y_pred, color='orange', linewidth=2, label='BO Iteration')
        ax.scatter(
            X_tr, Y_tr, c='#32CD32', s=60, zorder=5,
            edgecolors='darkgreen', linewidth=1.5, label='Test Points'
        )

        ax.set_xlim(6.5, 23.5)
        ax.set_ylim(440, 680)
        ax.set_xlabel('Temperature', fontsize=10)
        ax.set_ylabel('Wavelength (nm)', fontsize=10)

        ax.text(0.02, 0.98, label, transform=ax.transAxes,
                fontsize=12, fontweight='bold', va='top')
        ax.text(0.98, 0.02, '95% CI', transform=ax.transAxes,
                fontsize=8, ha='right', va='bottom')
        ax.tick_params(axis='both', which='major', labelsize=9)

        if idx == 0:
            ax.legend(loc='upper right', fontsize=7, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def plot_final_fit(history, X_all, Y_all, output_path):
    """
    Two-panel figure:
      Left  → final selected fit (iteration 8, 10 pts) with 95 % CI
      Right → RMSE vs number of training points across all iterations
    """
    true_interp = PchipInterpolator(X_all, Y_all)
    X_dense = np.linspace(X_all.min(), X_all.max(), 300)

    iter8 = [h for h in history if h['iteration'] == 8][0]
    gp = iter8['gp']
    X_tr = np.array(iter8['X_train'])
    Y_tr = np.array([dict(zip(X_all, Y_all))[x] for x in X_tr])

    Y_pred, Y_std = gp.predict(X_dense.reshape(-1, 1), return_std=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # ── Left: final fit ──
    ax = axes[0]
    ax.fill_between(
        X_dense, Y_pred - Z_95 * Y_std, Y_pred + Z_95 * Y_std,
        color='#90EE90', alpha=0.6, label='95% CI'
    )
    ax.plot(X_dense, true_interp(X_dense), 'b--', linewidth=2, label='True Curve')
    ax.plot(X_dense, Y_pred, 'orange', linewidth=2, label='BO Fit')
    ax.scatter(
        X_tr, Y_tr, c='green', s=80, zorder=5,
        edgecolors='darkgreen', linewidth=2,
        label=f'Test Points (n={len(X_tr)})'
    )
    ax.scatter(
        X_all, Y_all, c='lightblue', s=30, alpha=0.5,
        marker='x', label='All Data Points'
    )
    ax.set_xlabel('Temperature', fontsize=11)
    ax.set_ylabel('Wavelength (nm)', fontsize=11)
    ax.set_title('Final Bayesian Optimization Fit', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Right: RMSE progression ──
    ax = axes[1]
    n_pts = [h['n_points'] for h in history]
    rmses = [h['rmse'] for h in history]

    ax.plot(n_pts, rmses, 'bo-', linewidth=2, markersize=8)
    ax.set_xlabel('Number of Training Points', fontsize=11)
    ax.set_ylabel('RMSE (nm)', fontsize=11)
    ax.set_title('Error Reduction with More Training Points',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    final_rmse = [h['rmse'] for h in history if h['iteration'] == 8][0]
    final_n = [h['n_points'] for h in history if h['iteration'] == 8][0]
    ax.annotate(
        f'Iter 8 RMSE: {final_rmse:.2f} nm',
        xy=(final_n, final_rmse),
        xytext=(final_n - 3, final_rmse + 12),
        fontsize=10, color='blue',
        arrowprops=dict(arrowstyle='->', color='blue', lw=1.5)
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading true data from graph_coordinates.xlsx ...")
    X_all, Y_all = load_true_data()
    print(f"  {len(X_all)} data points, X = {X_all.min()} … {X_all.max()}")
    print(f"  Y range: {Y_all.min():.2f} – {Y_all.max():.2f} nm")

    print("\nRunning full Bayesian Optimization (11 iterations) ...")
    history = run_bayesian_optimization(X_all, Y_all, n_iterations=11)

    print_iteration_table(history)
    print_paper_summary(history)

    print("\nGenerating plots ...")
    plot_reference_panels(
        history, X_all, Y_all,
        os.path.join(OUTPUT_DIR, 'BO_reference_style.png')
    )
    plot_final_fit(
        history, X_all, Y_all,
        os.path.join(OUTPUT_DIR, 'BO_final_comparison.png')
    )

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print("  • BO_reference_style.png  — 3-panel figure (D, E, F)")
    print("  • BO_final_comparison.png — Final fit + error analysis")


if __name__ == "__main__":
    main()
