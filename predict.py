
import argparse, joblib, pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--input_csv', type=str, required=True)
    parser.add_argument('--output_csv', type=str, required=True)
    args = parser.parse_args()

    bundle = joblib.load(args.model_path)
    model = bundle['model']
    fp = bundle['feature_pipeline']

    df = pd.read_csv(args.input_csv)
    X = df.drop(columns=['Class'], errors='ignore')
    Xf = fp.transform(X).values
    proba = model.predict_proba(Xf)[:,1]
    preds = (proba >= 0.5).astype(int)

    out = df.copy()
    out['fraud_probability'] = proba
    out['fraud_pred'] = preds
    out.to_csv(args.output_csv, index=False)
    print("Scored file written to", args.output_csv)

if __name__ == '__main__':
    main()
