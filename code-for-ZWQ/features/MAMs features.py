import numpy as np
import pandas as pd
import os
import argparse

def calculate_angle(v1, v2):
    dot_product = np.sum(v1 * v2, axis=1)
    norm_v1 = np.linalg.norm(v1, axis=1)
    norm_v2 = np.linalg.norm(v2, axis=1)

    denom = norm_v1 * norm_v2
    denom[denom == 0] = 1e-10

    cos_theta = np.clip(dot_product / denom, -1.0, 1.0)
    return np.arccos(cos_theta)

def extract_superficial_features(input_excel, output_excel):
    if not os.path.exists(input_excel):
        print(f"Error: Input file not found: {input_excel}")
        return

    print("Reading Excel data...")
    df = pd.read_excel(input_excel)

    if len(df.columns) < 15:
        print("Error: Input data has less than 15 columns, please check the data format!")
        return

    p0 = df.iloc[:, 0:3].values
    p4 = df.iloc[:, 3:6].values
    p5 = df.iloc[:, 6:9].values
    p6 = df.iloc[:, 9:12].values
    p8 = df.iloc[:, 12:15].values

    print("Calculating amplitude and angle features...")

    x1 = p4[:, 0] - p0[:, 0]
    x2 = p8[:, 0] - p0[:, 0]
    y1 = p4[:, 1] - p0[:, 1]
    y2 = p8[:, 1] - p0[:, 1]

    delta_x1 = x1 - x1[0]
    delta_x2 = x2 - x2[0]
    delta_y1 = y1 - y1[0]
    delta_y2 = y2 - y2[0]

    Q1 = p4 - p0
    V1 = p8 - p0
    theta1 = calculate_angle(Q1, V1)

    Q2 = p5 - p6
    V2 = p8 - p6
    theta2 = calculate_angle(Q2, V2)

    delta_theta1 = theta1 - theta1[0]
    delta_theta2 = theta2 - theta2[0]

    output_df = pd.DataFrame({
        'delta_x1': delta_x1,
        'delta_y1': delta_y1,
        'delta_x2': delta_x2,
        'delta_y2': delta_y2,
        'delta_theta1': delta_theta1,
        'delta_theta2': delta_theta2
    })

    out_dir = os.path.dirname(output_excel)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    output_df.to_excel(output_excel, index=False)
    print(f"Success: Feature extraction successful! 6D feature data saved to -> {output_excel}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Superficial MAMs Action Feature Extraction")
    parser.add_argument("--input", type=str, default="./raw_joints_data.xlsx", help="Excel path containing 15 columns of joint coordinates")
    parser.add_argument("--output", type=str, default="./superficial_features.xlsx", help="Output 6D feature Excel path")

    args = parser.parse_args()
    extract_superficial_features(args.input, args.output)