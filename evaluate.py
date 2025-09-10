
import argparse, joblib, pandas as pd
from .metrics import compute_metrics, pick_threshold
from .data import load_dataset
from .utils import save_json
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--report_path', type=str, default='reports/eval.json')
    args = parser.parse_args()

    bundle = joblib.load(args.model_path)
    model = bundle['model']
    fp = bundle['feature_pipeline']

    df = load_dataset(args.data_path)
    target = 'Class' if 'Class' in df.columns else df.columns[-1]

    X = df.drop(columns=[target])
    y = df[target]
    Xf = fp.transform(X).values
    y_prob = model.predict_proba(Xf)[:,1]
    thr = pick_threshold(y, y_prob, strategy='max_f1')
    metrics = compute_metrics(y, y_prob, threshold=thr)
    save_json(metrics, args.report_path)
    print("Evaluation complete. Saved to", args.report_path)
    print(metrics)

if __name__ == '__main__':
    main()
