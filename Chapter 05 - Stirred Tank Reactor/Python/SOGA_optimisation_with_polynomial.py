# =============================================================================
#  A Script that Implements a Single-Objective Constrained Genetic Algorithm 
#  (Deb's constrained-dominance NSGA-II-style GA) using Second Degree (Quadratic) 
#  Polynomial Regression surrogates.
#
#  Excel file loaded from the same directory as this script.
#  Excel file: first 4 cols = factors, last 4 = responses.
#  Surrogate models (Polynomial / RSM Regression).
#
#  Objective:            minimize Y3
#  Constraints:          Y1 >= 0.03   (functional constraint, not an objective)
#                         Y4 >= 2      (functional constraint, not an objective)
#
#  This replaces the earlier "[Y3, total_violation]" bi-objective NSGA-II
#  formulation. That version treated constraint satisfaction as a second
#  objective, which lets high-violation / low-Y3 points survive on the
#  Pareto front purely because nothing dominates them on both axes -- wasting
#  search budget on trade-off regions that were never wanted. Feasibility
#  should gate solutions, not compete with them.
#
#  Constrained-dominance rule (Deb et al., 2002):
#    - any feasible solution dominates any infeasible solution, regardless
#      of objective value
#    - between two infeasible solutions, the one with lower (normalized)
#      total constraint violation dominates
#    - between two feasible solutions, the one with the lower objective
#      (Y3) dominates
# =============================================================================

# Load necessary python libraries
import numpy as np
import pandas as pd
import re
import random
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

# Sanitise column names to valid Python identifiers
def make_valid_name(name: str) -> str:
    s = name.strip().replace(" ", "_")
    s = re.sub(r"[^0-9a-zA-Z_]", "_", s)
    if re.match(r"^\d", s):
        s = f"x_{s}"
    return s


def make_rsm_features(vars_):
    v = np.asarray(vars_, dtype=float).ravel()
    n = v.size
    linear = v
    quad = v ** 2
    inter = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            inter.append(v[i] * v[j])
    return np.concatenate([linear, quad, np.array(inter, dtype=float)]).reshape(1, -1)


def build_rsm_matrix(X):
    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    linear = X
    quad = X ** 2
    inter_cols = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            inter_cols.append((X[:, i] * X[:, j]).reshape(-1, 1))
    inter = np.hstack(inter_cols) if inter_cols else np.empty((X.shape[0], 0))
    return np.hstack([linear, quad, inter])


# ---------------------------------------------------------------------------
# Constrained-dominance (Deb's rule) -- single objective (Y3) + constraints
# ---------------------------------------------------------------------------

def constrained_dominates(fit_a, fit_b):
    """
    fit_a, fit_b: tuples (y3_value, violation)
    Returns True if solution a constrained-dominates solution b.
    """
    y3_a, viol_a = fit_a
    y3_b, viol_b = fit_b
    feas_a = viol_a <= 1e-9
    feas_b = viol_b <= 1e-9

    if feas_a and not feas_b:
        return True
    if not feas_a and feas_b:
        return False
    if not feas_a and not feas_b:
        return viol_a < viol_b
    # both feasible
    return y3_a < y3_b


def tournament_selection(pop, fitness):
    i1 = random.randint(0, len(pop) - 1)
    i2 = random.randint(0, len(pop) - 1)
    if constrained_dominates(fitness[i1], fitness[i2]):
        return pop[i1].copy()
    elif constrained_dominates(fitness[i2], fitness[i1]):
        return pop[i2].copy()
    else:
        lo, hi = min(i1, i2), max(i1, i2)
        return pop[random.randint(lo, hi)].copy()


def rank_by_constrained_dominance(fitness):
    """
    Returns indices sorted best-to-worst under the constrained-dominance
    rule: all feasible (sorted by ascending Y3) before all infeasible
    (sorted by ascending violation).
    """
    idx = list(range(len(fitness)))

    def sort_key(i):
        y3, viol = fitness[i]
        feasible = viol <= 1e-9
        # feasible (0) sorts before infeasible (1); then by the relevant metric
        return (0 if feasible else 1, y3 if feasible else viol)

    idx.sort(key=sort_key)
    return idx


# ---------------------------------------------------------------------------
# Simulated Binary Crossover (SBX)
# ---------------------------------------------------------------------------

def sbx_crossover(p1, p2, low, up, eta_c):
    c1 = p1.copy()
    c2 = p2.copy()
    for i in range(p1.size):
        if random.random() <= 0.5:
            if abs(p1[i] - p2[i]) > 1e-14:
                x1, x2 = min(p1[i], p2[i]), max(p1[i], p2[i])
                rand_beta = random.random()

                beta = 1 + 2 * (x1 - low[i]) / (x2 - x1)
                alpha = 2 - beta ** (-(eta_c + 1))
                if rand_beta <= 1 / alpha:
                    betaq = (rand_beta * alpha) ** (1 / (eta_c + 1))
                else:
                    betaq = (1 / (2 - rand_beta * alpha)) ** (1 / (eta_c + 1))
                c1[i] = 0.5 * ((x1 + x2) - betaq * (x2 - x1))

                beta = 1 + 2 * (up[i] - x2) / (x2 - x1)
                alpha = 2 - beta ** (-(eta_c + 1))
                if rand_beta <= 1 / alpha:
                    betaq = (rand_beta * alpha) ** (1 / (eta_c + 1))
                else:
                    betaq = (1 / (2 - rand_beta * alpha)) ** (1 / (eta_c + 1))
                c2[i] = 0.5 * ((x1 + x2) + betaq * (x2 - x1))

                c1[i] = min(max(c1[i], low[i]), up[i])
                c2[i] = min(max(c2[i], low[i]), up[i])
    return c1, c2


# Polynomial mutation
def polynomial_mutation(child, low, up, eta_m, mutprob):
    out = child.copy()
    for i in range(out.size):
        if random.random() < mutprob:
            x = out[i]
            delta1 = (x - low[i]) / (up[i] - low[i])
            delta2 = (up[i] - x) / (up[i] - low[i])
            rand_mut = random.random()
            mut_pow = 1 / (eta_m + 1)

            if rand_mut < 0.5:
                xy = 1 - delta1
                val = 2 * rand_mut + (1 - 2 * rand_mut) * (xy ** (eta_m + 1))
                deltaq = val ** mut_pow - 1
            else:
                xy = 1 - delta2
                val = 2 * (1 - rand_mut) + 2 * (rand_mut - 0.5) * (xy ** (eta_m + 1))
                deltaq = 1 - val ** mut_pow

            x = x + deltaq * (up[i] - low[i])
            out[i] = min(max(x, low[i]), up[i])
    return out


# ---------------------------------------------------------------------------
# Evaluation: single objective (Y3) + normalized constraint violation
# ---------------------------------------------------------------------------

def evaluate_solution(x, models, y1_col, y3_col, y4_col, y1_lb, y4_lb):
    feat = make_rsm_features(x)
    preds = {name: float(model.predict(feat)[0]) for name, model in models.items()}
    y3 = preds[y3_col]

    # Normalized (relative) violation so Y1 (bound 0.03) and Y4 (bound 2.0)
    # contribute on comparable scales instead of the raw absolute sum, which
    # is dominated by whichever response happens to have larger units.
    y1_viol = max(0.0, (y1_lb - preds[y1_col]) / y1_lb)
    y4_viol = max(0.0, (y4_lb - preds[y4_col]) / y4_lb)
    viol = y1_viol + y4_viol

    return (y3, viol), preds


def get_base_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


# ---------------------------------------------------------------------------
# Cross-validated surrogate diagnostics
# ---------------------------------------------------------------------------

def kfold_r2_mse(X_rsm, y, n_splits=5, seed=42):
    n = X_rsm.shape[0]
    k = min(n_splits, n)
    if k < 2:
        return np.nan, np.nan
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    y_true_all, y_pred_all = [], []
    for train_idx, test_idx in kf.split(X_rsm):
        mdl = LinearRegression(fit_intercept=True)
        mdl.fit(X_rsm[train_idx], y[train_idx])
        pred = mdl.predict(X_rsm[test_idx])
        y_true_all.append(y[test_idx])
        y_pred_all.append(pred)
    y_true_all = np.concatenate(y_true_all)
    y_pred_all = np.concatenate(y_pred_all)
    mse = float(np.mean((y_true_all - y_pred_all) ** 2))
    ss_res = np.sum((y_true_all - y_pred_all) ** 2)
    ss_tot = np.sum((y_true_all - np.mean(y_true_all)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return r2, mse


def main():
    # Reproducibility
    np.random.seed(42)
    random.seed(42)

    # Input file (script dir if .py, cwd if notebook)
    script_dir = get_base_dir()
    file_path = script_dir / "Mixing_tank_multiple_responses.xlsx"

    # Read and clean data
    data = pd.read_excel(file_path)
    data.columns = [make_valid_name(c) for c in data.columns]
    data = data.dropna().reset_index(drop=True)

    predictors = list(data.columns[:4])
    responses = list(data.columns[4:8])
    y1_col = responses[0]
    y3_col = responses[2]
    y4_col = responses[3]

    X = data[predictors].to_numpy(dtype=float)
    X_rsm = build_rsm_matrix(X)

    # Fit one surrogate model per response; report both training-set and
    # 5-fold cross-validated R2/MSE. Training metrics alone can look
    # excellent while the surrogate overfits (14 RSM terms + intercept),
    # which the GA would then happily exploit.
    models = {}
    metrics = {}
    for r in responses:
        y = data[r].to_numpy(dtype=float)
        mdl = LinearRegression(fit_intercept=True)
        mdl.fit(X_rsm, y)
        y_pred = mdl.predict(X_rsm)
        train_mse = float(np.mean((y - y_pred) ** 2))
        train_r2 = float(1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2))
        cv_r2, cv_mse = kfold_r2_mse(X_rsm, y, n_splits=5, seed=42)

        models[r] = mdl
        metrics[r] = {
            "Train_R2": train_r2,
            "Train_MSE": train_mse,
            "CV_R2": cv_r2,
            "CV_MSE": cv_mse,
        }

    metrics_flat = pd.DataFrame({
        "Response": list(metrics.keys()),
        "Train_R2": [metrics[k]["Train_R2"] for k in metrics.keys()],
        "Train_MSE": [metrics[k]["Train_MSE"] for k in metrics.keys()],
        "CV_R2": [metrics[k]["CV_R2"] for k in metrics.keys()],
        "CV_MSE": [metrics[k]["CV_MSE"] for k in metrics.keys()],
    })
    print("Surrogate model metrics (training vs. 5-fold CV):")
    print(metrics_flat)
    if (metrics_flat["Train_R2"] - metrics_flat["CV_R2"] > 0.1).any():
        print("\nWARNING: large gap between training R2 and CV R2 for at least "
              "one response -- surrogate may be overfitting the RSM terms. "
              "Treat optimizer output with caution / consider fewer terms or "
              "more DOE points.")

    # GA parameters
    POP_SIZE = 100
    NGEN = 80
    CXPB = 0.9
    MUTPB = 0.2
    ETA_C = 20.0
    ETA_M = 20.0

    bounds = np.vstack([X.min(axis=0), X.max(axis=0)]).T
    low = bounds[:, 0]
    up = bounds[:, 1]

    y1_lb = 0.03
    y4_lb = 2.0

    # Initialize population
    pop = []
    fitness = []   # list of (y3, viol) tuples
    preds = []
    for i in range(POP_SIZE):
        ind = low + (up - low) * np.random.rand(low.size)
        pop.append(ind)
        fit, p = evaluate_solution(ind, models, y1_col, y3_col, y4_col, y1_lb, y4_lb)
        fitness.append(fit)
        preds.append(p)

    # Evolution loop (single-objective constrained GA with elitist
    # replacement based on constrained-dominance ranking)
    for gen in range(NGEN):
        offspring = []
        while len(offspring) < POP_SIZE:
            p1 = tournament_selection(pop, fitness)
            p2 = tournament_selection(pop, fitness)

            if random.random() < CXPB:
                c1, c2 = sbx_crossover(p1, p2, low, up, ETA_C)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = polynomial_mutation(c1, low, up, ETA_M, MUTPB)
            c2 = polynomial_mutation(c2, low, up, ETA_M, MUTPB)
            offspring.append(c1)
            if len(offspring) < POP_SIZE:
                offspring.append(c2)

        off_fitness = []
        off_preds = []
        for i in range(POP_SIZE):
            fit, p = evaluate_solution(offspring[i], models, y1_col, y3_col, y4_col, y1_lb, y4_lb)
            off_fitness.append(fit)
            off_preds.append(p)

        combined = pop + offspring
        combined_fitness = fitness + off_fitness
        combined_preds = preds + off_preds

        # Elitist selection: rank the combined pool by constrained-dominance
        # (feasible-by-Y3 first, then infeasible-by-violation) and keep the
        # top POP_SIZE. No crowding distance is needed since there is only
        # one true objective once feasibility is enforced as a gate.
        order = rank_by_constrained_dominance(combined_fitness)[:POP_SIZE]

        pop = [combined[i] for i in order]
        fitness = [combined_fitness[i] for i in order]
        preds = [combined_preds[i] for i in order]

    # Final ranking of the last population
    order = rank_by_constrained_dominance(fitness)

    rows = []
    for i in order:
        row = {predictors[j]: pop[i][j] for j in range(len(predictors))}
        row["Y3_obj"] = fitness[i][0]
        row["total_violation"] = fitness[i][1]
        row.update(preds[i])
        rows.append(row)

    result_tbl = pd.DataFrame(rows)
    feasible = result_tbl[result_tbl["total_violation"] <= 1e-9].copy()

    if feasible.empty:
        print("\nWARNING: no feasible solution found after "
              f"{NGEN} generations -- showing the 10 least-infeasible "
              "candidates instead. Consider relaxing constraints, widening "
              "factor bounds, or increasing NGEN/POP_SIZE.")
        feasible = result_tbl.nsmallest(min(10, len(result_tbl)), "total_violation").copy()

    best = feasible.nsmallest(1, "Y3_obj").copy()

    # Save outputs to Excel (same directory as this script)
    out_file = script_dir / "MOGA_Poly_Optimisation_results.xlsx"

    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        result_tbl.to_excel(writer, sheet_name="Final_population_ranked", index=False)
        feasible.to_excel(writer, sheet_name="Feasible", index=False)
        metrics_flat.to_excel(writer, sheet_name="Model_Metrics", index=False)

    # Print surrogate model statistics and the best feasible solution
    print("\nBest feasible solution (minimizes Y3 subject to Y1>=0.03, Y4>=2):")
    cols = predictors + responses + ["total_violation"]
    cols = [c for c in cols if c in best.columns]
    print(best[cols])
    print(f"\nResults saved to {out_file}")


if __name__ == "__main__":
    main()