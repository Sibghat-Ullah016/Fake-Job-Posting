import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SMALL_TEXT_VECTOR_SIZE = 10
MEDIUM_TEXT_VECTOR_SIZE = 25
LARGE_TEXT_VECTOR_SIZE = 50

TEXT_COLUMNS_CONFIG = [
	("title", MEDIUM_TEXT_VECTOR_SIZE),
	("location", MEDIUM_TEXT_VECTOR_SIZE),
	("department", SMALL_TEXT_VECTOR_SIZE),
	("company_profile", LARGE_TEXT_VECTOR_SIZE),
	("description", LARGE_TEXT_VECTOR_SIZE),
	("requirements", LARGE_TEXT_VECTOR_SIZE),
	("benefits", LARGE_TEXT_VECTOR_SIZE),
	("employment_type", SMALL_TEXT_VECTOR_SIZE),
	("required_experience", SMALL_TEXT_VECTOR_SIZE),
	("required_education", SMALL_TEXT_VECTOR_SIZE),
	("industry", MEDIUM_TEXT_VECTOR_SIZE),
	("function", MEDIUM_TEXT_VECTOR_SIZE),
]

BINARY_COLUMNS = ["telecommuting", "has_company_logo", "has_questions"]
SALARY_COLUMN = "salary_range"
TARGET_COLUMN = "fraudulent"
FEATURE_COLUMNS = [col for col, _ in TEXT_COLUMNS_CONFIG] + [SALARY_COLUMN] + BINARY_COLUMNS


def preprocess_text(text):
	if not isinstance(text, str):
		return ""
	text = re.sub(r"<[^>]*>", "", text)
	symbols = re.findall(r"(?::|;|=)(?:-)?(?:\)|\(|D|P)", text)
	text = re.sub(r"[\W]+", " ", text.lower()) + " ".join(symbols).replace("-", "")
	return text


def fillna_text_1d(col):
	if isinstance(col, pd.DataFrame):
		col = col.iloc[:, 0]
	return pd.Series(col).fillna("").astype(str)


def parse_salary_range(col):
	if isinstance(col, pd.DataFrame):
		series = col.iloc[:, 0]
	else:
		series = pd.Series(col)
	rows = []
	for val in series:
		if isinstance(val, str):
			parts = val.split("-")
			if len(parts) == 2:
				try:
					low = max(int(parts[0].strip()), 0)
					high = max(int(parts[1].strip()), 0)
					rows.append((np.log1p(low), np.log1p(high), 1.0))
					continue
				except ValueError:
					pass
		rows.append((0.0, 0.0, 0.0))
	return np.asarray(rows, dtype=np.float32)


def _safe_binary(val):
	if isinstance(val, (int, np.integer)):
		return 1.0 if int(val) == 1 else 0.0
	if isinstance(val, str):
		s = val.strip()
		if s.isdigit():
			return 1.0 if int(s) == 1 else 0.0
	return 0.0


def parse_binary_flags(df):
	if isinstance(df, pd.DataFrame):
		values = df.to_numpy()
	else:
		values = np.asarray(df)
	out = np.zeros(values.shape, dtype=np.float32)
	for i in range(values.shape[0]):
		for j in range(values.shape[1]):
			out[i, j] = _safe_binary(values[i, j])
	return out


def to_float32_dense(X):
	if hasattr(X, "toarray"):
		X = X.toarray()
	arr = np.asarray(X, dtype=np.float32)
	return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def build_preprocessor():
	transformers = []
	for col_name, max_feats in TEXT_COLUMNS_CONFIG:
		text_pipe = Pipeline([
			("fillna", FunctionTransformer(fillna_text_1d, validate=False)),
			("tfidf", TfidfVectorizer(max_features=max_feats, preprocessor=preprocess_text)),
		])
		transformers.append((f"tfidf_{col_name}", text_pipe, col_name))

	salary_pipe = Pipeline([
		("parse", FunctionTransformer(parse_salary_range, validate=False)),
		("scale", StandardScaler()),
	])
	transformers.append(("salary", salary_pipe, [SALARY_COLUMN]))

	binary_pipe = FunctionTransformer(parse_binary_flags, validate=False)
	transformers.append(("binary", binary_pipe, BINARY_COLUMNS))

	col_transformer = ColumnTransformer(
		transformers=transformers,
		remainder="drop",
		sparse_threshold=0.0,
	)
	return Pipeline([
		("columns", col_transformer),
		("to_float32", FunctionTransformer(to_float32_dense, validate=False)),
	])


def load_dataset(csv_filename, delimiter=","):
	df = pd.read_csv(csv_filename, delimiter=delimiter, dtype=str)
	X_df = df[FEATURE_COLUMNS].copy()
	y = df[TARGET_COLUMN].fillna("0").astype(str).str.strip().astype(int).to_numpy(dtype=np.int64)
	return X_df, y
