import argparse
import os
import time
import joblib

from job_posting import CATEGORICAL_COLUMNS, load_dataset
from main import CSV_FILE_DELIMITER, SEED, build_pipeline, set_seed

DEFAULT_DATA_PATH = os.path.join("data", "raw", "fake_job_postings.csv")
DEFAULT_OUT_PATH = os.path.join("artifacts", "model.joblib")
DEFAULT_THRESHOLD = 0.7565
VERIFIED_CV_METRICS = {
	"row_cv": {
		"roc_auc": 0.9853,
		"pr_auc": 0.9011,
		"f1_tuned": 0.8410,
		"precision_tuned": 0.8684,
		"recall_tuned": 0.8152,
		"strict_nested_f1": 0.8381,
	},
	"group_cv": {
		"roc_auc": 0.9335,
		"pr_auc": 0.6927,
		"f1_tuned": 0.6257,
		"precision_tuned": 0.7107,
		"recall_tuned": 0.5589,
	},
}


def extract_fitted_categories(pipeline):
	col_transformer = pipeline.named_steps["preprocess"].named_steps["columns"]
	ohe = col_transformer.named_transformers_["categoricals"].named_steps["ohe"]
	categories = {}
	for col, cats in zip(CATEGORICAL_COLUMNS, ohe.categories_):
		cleaned = sorted(str(c) for c in cats if str(c) != "MISSING")
		categories[col] = cleaned
	return categories


def parse_args():
	parser = argparse.ArgumentParser(description="Train final Fake Job Posting MLP and save artifact")
	parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to full dataset CSV")
	parser.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output path for saved joblib artifact")
	return parser.parse_args()


def main():
	args = parse_args()
	set_seed(SEED)

	t0 = time.time()
	print(f"Loading dataset from: {args.data}")
	X_df, y = load_dataset(args.data, delimiter=CSV_FILE_DELIMITER)
	print(f"Loaded {len(y)} rows | Real (0): {(y == 0).sum()} | Fake (1): {(y == 1).sum()}")

	print("Fitting final PyTorch MLP pipeline on full dataset (CPU)...")
	pipeline = build_pipeline(device="cpu", seed=SEED)
	pipeline.fit(X_df, y)

	categories = extract_fitted_categories(pipeline)
	print("Extracted OHE categories:", {k: len(v) for k, v in categories.items()})

	out_dir = os.path.dirname(args.out)
	if out_dir:
		os.makedirs(out_dir, exist_ok=True)

	artifact = {
		"pipeline": pipeline,
		"threshold": DEFAULT_THRESHOLD,
		"metrics": VERIFIED_CV_METRICS,
		"categories": categories,
	}
	joblib.dump(artifact, args.out)
	size_mb = os.path.getsize(args.out) / (1024 * 1024)
	print(f"Saved model artifact to {args.out} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
	main()
