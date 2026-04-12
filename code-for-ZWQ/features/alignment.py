import numpy as np
import pandas as pd
import argparse
import os
from collections import defaultdict

def detect_mutation_points(seq, omega=5, n_consecutive=5):
    n = len(seq)
    if n <= omega + n_consecutive:
        return seq, 0, n - 1

    s1 = 0
    for t in range(omega, n - n_consecutive):
        window = seq[t - omega: t]
        mu_t = np.mean(window)
        sigma_t = np.std(window)

        T_up = mu_t + 3 * sigma_t
        T_down = mu_t - 3 * sigma_t

        is_mutation = True
        for k in range(n_consecutive + 1):
            val = seq[t + k]
            if not (val > T_up or val < T_down):
                is_mutation = False
                break

        if is_mutation:
            s1 = t
            break

    s2 = n - 1
    for t in range(n - 1 - n_consecutive, omega - 1, -1):
        window = seq[t - omega: t]
        mu_t = np.mean(window)
        sigma_t = np.std(window)

        T_up = mu_t + 3 * sigma_t
        T_down = mu_t - 3 * sigma_t

        is_mutation = True
        for k in range(n_consecutive + 1):
            val = seq[t + k]
            if not (val > T_up or val < T_down):
                is_mutation = False
                break

        if is_mutation:
            s2 = min(t + n_consecutive, n - 1)
            break

    if s1 >= s2:
        s1, s2 = 0, n - 1

    return seq[s1:s2 + 1], s1, s2

def compute_derivative(seq):
    seq = np.array(seq)
    deriv = np.zeros_like(seq, dtype=float)
    n = len(seq)

    if n < 3:
        return seq

    for i in range(1, n - 1):
        deriv[i] = ((seq[i] - seq[i - 1]) + (seq[i + 1] - seq[i - 1]) / 2.0) / 2.0

    deriv[0] = seq[1] - seq[0]
    deriv[-1] = seq[-1] - seq[-2]

    return deriv

def constrained_derivative_dtw(X, Y, r=15):
    X = np.array(X)
    Y = np.array(Y).flatten()
    N = len(X)
    M = len(Y)

    X_norm = np.zeros_like(X, dtype=float)
    for v in range(X.shape[1]):
        std_v = np.std(X[:, v])
        if std_v > 0:
            X_norm[:, v] = (X[:, v] - np.mean(X[:, v])) / std_v

    std_y = np.std(Y)
    Y_norm = (Y - np.mean(Y)) / std_y if std_y > 0 else Y - np.mean(Y)

    X_prime = np.zeros_like(X_norm)
    for v in range(X.shape[1]):
        X_prime[:, v] = compute_derivative(X_norm[:, v])
    Y_prime = compute_derivative(Y_norm)

    D0 = np.full((N, M), np.inf)
    for i in range(N):
        j_start = max(0, i - r)
        j_end = min(M, i + r + 1)
        for j in range(j_start, j_end):
            D0[i, j] = np.mean((X_prime[i, :] - Y_prime[j]) ** 2)

    D = np.full((N, M), np.inf)
    D[0, 0] = D0[0, 0]

    for i in range(N):
        j_start = max(0, i - r)
        j_end = min(M, i + r + 1)
        for j in range(j_start, j_end):
            if i == 0 and j == 0:
                continue

            cost_up = D[i - 1, j] if i > 0 else np.inf
            cost_left = D[i, j - 1] if j > 0 else np.inf
            cost_diag = D[i - 1, j - 1] if (i > 0 and j > 0) else np.inf

            D[i, j] = D0[i, j] + min(cost_up, cost_left, cost_diag)

    path_i = []
    path_j = []
    i, j = N - 1, M - 1

    path_i.append(i)
    path_j.append(j)

    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            cost_up = D[i - 1, j]
            cost_left = D[i, j - 1]
            cost_diag = D[i - 1, j - 1]

            min_cost = min(cost_up, cost_left, cost_diag)

            if min_cost == cost_diag:
                i -= 1
                j -= 1
            elif min_cost == cost_left:
                j -= 1
            else:
                i -= 1

        path_i.append(i)
        path_j.append(j)

    path_i.reverse()
    path_j.reverse()

    Y_star = np.zeros(N)

    mapping = defaultdict(list)
    for idx in range(len(path_i)):
        curr_i = path_i[idx]
        curr_j = path_j[idx]
        mapping[curr_i].append(Y[curr_j])

    for i in range(N):
        if i in mapping and len(mapping[i]) > 0:
            Y_star[i] = np.mean(mapping[i])
        else:
            Y_star[i] = Y_star[i - 1] if i > 0 else 0

    return Y_star

def align_multi_source_data(X_raw, Y_raw):
    Y_valid, s1_y, s2_y = detect_mutation_points(Y_raw, omega=5, n_consecutive=5)

    X_magnitude = np.linalg.norm(X_raw[:, 0:4], axis=1)
    _, s1_x, s2_x = detect_mutation_points(X_magnitude, omega=5, n_consecutive=5)

    X_valid = X_raw[s1_x: s2_x + 1]

    print(f"Original superficial feature sequence length: {len(X_raw)} -> Valid segment length after truncation: {len(X_valid)}")
    print(f"Original subcutaneous feature sequence length: {len(Y_raw)} -> Valid segment length after truncation: {len(Y_valid)}")

    Y_aligned = constrained_derivative_dtw(X_valid, Y_valid, r=15)

    print(f"Subcutaneous sequence length after remapping: {len(Y_aligned)} (strictly causal correspondence to the superficial valid segment length)")

    return X_valid, Y_aligned

def process_excel_files(input_x_path, input_y_path, output_path):
    if not os.path.exists(input_x_path):
        print(f"Error: Superficial feature file not found: {input_x_path}")
        return
    if not os.path.exists(input_y_path):
        print(f"Error: Subcutaneous feature file not found: {input_y_path}")
        return

    print("Reading Excel data...")
    df_x = pd.read_excel(input_x_path)
    df_y = pd.read_excel(input_y_path)

    X_raw = df_x.values
    Y_raw = df_y.values.flatten()

    print("\n--- Starting Multi-Source Feature Alignment Process ---")
    X_final, Y_final = align_multi_source_data(X_raw, Y_raw)

    print("\nGenerating aligned Excel file...")
    output_data = {
        'Feature1': X_final[:, 0],
        'Feature2': X_final[:, 1],
        'Feature3': X_final[:, 2],
        'Feature4': X_final[:, 3],
        'Feature5': X_final[:, 4],
        'Feature6': X_final[:, 5],
        'SlopeFeature': Y_final
    }

    df_output = pd.DataFrame(output_data)

    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    df_output.to_excel(output_path, index=False)
    print(f"Success: Processing completed! Aligned data saved to -> {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Source Feature Alignment (Reads Excel and outputs Excel)")
    parser.add_argument("--input_x", type=str, default="./feature_x_raw.xlsx", help="Superficial MAMs action feature Excel path")
    parser.add_argument("--input_y", type=str, default="./feature_y_raw.xlsx", help="Subcutaneous muscle fascicle slope feature Excel path")
    parser.add_argument("--output", type=str, default="./aligned_features.xlsx", help="Aligned output Excel path")

    args = parser.parse_args()

    args.input_x = "superficial_feature_input.xlsx"
    args.input_y = "subcutaneous_feature_input.xlsx"
    args.output = "aligned_output_features.xlsx"

    process_excel_files(args.input_x, args.input_y, args.output)