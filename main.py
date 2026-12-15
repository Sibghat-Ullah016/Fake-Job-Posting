import argparse
import math
import random
import numpy as np
import torch
from pycm import ConfusionMatrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
	average_precision_score,
	f1_score,
	precision_recall_curve,
	precision_score,
	recall_score,
	roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from skorch import NeuralNetBinaryClassifier
from skorch.callbacks import EarlyStopping
from skorch.dataset import ValidSplit

import network
from job_posting import build_preprocessor, load_dataset

CSV_FILENAME = "dataset.csv"
CSV_FILE_DELIMITER = ","
SEED = 42
EPOCHS_COUNT = 60
LEARNING_RATE = 0.001
BATCH_SIZE = 32
KFOLD_PARTITIONS_COUNT = 5
TRAINING_PARALLEL_JOBS_COUNT = 1


def set_seed(seed=SEED):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


class DynamicNetBinaryClassifier(NeuralNetBinaryClassifier):
	def fit(self, X, y=None, **fit_params):
		X_arr = np.asarray(X, dtype=np.float32)
		y_arr = np.asarray(y, dtype=np.float32).ravel()
		n_pos = float((y_arr == 1.0).sum())
		n_neg = float((y_arr == 0.0).sum())
		pos_weight = torch.tensor([math.sqrt(n_neg / max(n_pos, 1.0))], dtype=torch.float32)
		print(f"  [Fold fit] n_samples={X_arr.shape[0]}, n_features={X_arr.shape[1]}, pos_weight={pos_weight.item():.2f}")
		self.set_params(
			module__input_size=X_arr.shape[1],
			criterion__pos_weight=pos_weight,
		)
		return super().fit(X_arr, y_arr, **fit_params)

	def predict_proba(self, X):
		if not isinstance(X, torch.utils.data.Dataset):
			X = np.asarray(X, dtype=np.float32)
		return super().predict_proba(X)

	def predict(self, X):
		if not isinstance(X, torch.utils.data.Dataset):
			X = np.asarray(X, dtype=np.float32)
		return super().predict(X)


def build_pipeline(device, seed=SEED):
	clf = DynamicNetBinaryClassifier(
		module=network.Network,
		max_epochs=EPOCHS_COUNT,
		lr=LEARNING_RATE,
		batch_size=BATCH_SIZE,
		optimizer=torch.optim.Adam,
		criterion=torch.nn.BCEWithLogitsLoss,
		train_split=ValidSplit(0.15, stratified=True, random_state=seed),
		iterator_train__shuffle=True,
		iterator_train__drop_last=True,
		callbacks=[
			("early_stopping", EarlyStopping(monitor="valid_loss", patience=8, load_best=True)),
		],
		device=device,
		verbose=0,
	)
	return Pipeline([
		("preprocess", build_preprocessor()),
		("clf", clf),
	])


def build_benchmark_pipeline(seed=SEED):
	return Pipeline([
		("preprocess", build_preprocessor()),
		("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
	])


def find_best_f1_threshold(y_true, probs):
	precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
	if len(thresholds) == 0:
		return 0.5
	f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
	best_idx = int(np.argmax(f1_scores))
	return float(thresholds[best_idx])


def report_threshold_metrics(label, y_true, probs, threshold, show_cm=True):
	preds = (probs >= threshold).astype(int)
	prec = precision_score(y_true, preds, zero_division=0)
	rec = recall_score(y_true, preds, zero_division=0)
	f1 = f1_score(y_true, preds, zero_division=0)
	print(f"\n=== {label} (threshold={threshold:.4f}) ===")
	print(f"Fraud Precision: {prec:.4f} | Fraud Recall: {rec:.4f} | Fraud F1: {f1:.4f}")
	if show_cm:
		cm = ConfusionMatrix(y_true.tolist(), preds.tolist())
		print(cm.table)


def parse_args():
	parser = argparse.ArgumentParser(description="Fake Job Posting Detection (Stratified 5-Fold CV)")
	parser.add_argument("--data", default=CSV_FILENAME, help="Path to dataset CSV file")
	parser.add_argument("--benchmark", action="store_true", help="Also run LogisticRegression 5-fold baseline")
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	set_seed(SEED)
	device = "cuda" if torch.cuda.is_available() else "cpu"
	print(f"Device: {device} | Seed: {SEED} | Data: {args.data}")

	X_df, y = load_dataset(args.data, delimiter=CSV_FILE_DELIMITER)
	print(f"Loaded {len(y)} rows | Real (0): {(y == 0).sum()} | Fake (1): {(y == 1).sum()}")

	pipeline = build_pipeline(device=device, seed=SEED)
	cv = StratifiedKFold(n_splits=KFOLD_PARTITIONS_COUNT, shuffle=True, random_state=SEED)

	print("\nRunning PyTorch MLP leakage-free Stratified 5-Fold CV...")
	oof_proba = cross_val_predict(
		pipeline,
		X_df,
		y,
		cv=cv,
		method="predict_proba",
		n_jobs=TRAINING_PARALLEL_JOBS_COUNT,
		verbose=1,
	)
	fraud_probs = oof_proba[:, 1] if oof_proba.ndim == 2 else oof_proba

	roc_auc = roc_auc_score(y, fraud_probs)
	pr_auc = average_precision_score(y, fraud_probs)
	print(f"\n[PyTorch MLP] OOF ROC-AUC: {roc_auc:.4f} | OOF PR-AUC (Average Precision): {pr_auc:.4f}")

	report_threshold_metrics("PyTorch MLP - Default Threshold", y, fraud_probs, threshold=0.50)

	best_thresh = find_best_f1_threshold(y, fraud_probs)
	report_threshold_metrics("PyTorch MLP - OOF-Tuned Best-F1 Threshold", y, fraud_probs, threshold=best_thresh)

	if args.benchmark:
		print("\nRunning LogisticRegression baseline on exact same Stratified 5-Fold CV...")
		bench_pipe = build_benchmark_pipeline(seed=SEED)
		bench_proba = cross_val_predict(
			bench_pipe,
			X_df,
			y,
			cv=cv,
			method="predict_proba",
			n_jobs=TRAINING_PARALLEL_JOBS_COUNT,
			verbose=1,
		)[:, 1]
		print(
			f"\n[LogisticRegression] OOF ROC-AUC: {roc_auc_score(y, bench_proba):.4f} | "
			f"OOF PR-AUC: {average_precision_score(y, bench_proba):.4f}"
		)
		report_threshold_metrics("LogReg - Default Threshold", y, bench_proba, threshold=0.50, show_cm=False)
		bench_best = find_best_f1_threshold(y, bench_proba)
		report_threshold_metrics("LogReg - OOF-Tuned Best-F1 Threshold", y, bench_proba, threshold=bench_best, show_cm=False)
