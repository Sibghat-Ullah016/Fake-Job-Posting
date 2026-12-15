import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]
MISSING_FLAG_COLUMNS = ["company_profile", "requirements", "benefits", "department"]
CATEGORICAL_COLUMNS = [
	"employment_type",
	"required_experience",
	"required_education",
	"industry",
	"function",
]
LOCATION_COLUMN = "location"
SALARY_COLUMN = "salary_range"
BINARY_COLUMNS = ["telecommuting", "has_company_logo", "has_questions"]
TARGET_COLUMN = "fraudulent"

FEATURE_COLUMNS = list(
	dict.fromkeys(
		TEXT_COLUMNS
		+ MISSING_FLAG_COLUMNS
		+ CATEGORICAL_COLUMNS
		+ [LOCATION_COLUMN, SALARY_COLUMN]
		+ BINARY_COLUMNS
	)
)

URL_HASH_RE = re.compile(r"#URL_[0-9a-fA-F]{64}#|https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_HASH_RE = re.compile(r"#EMAIL_[0-9a-fA-F]{64}#|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_HASH_RE = re.compile(
	r"#PHONE_[0-9a-fA-F]{64}#|(?:(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d))"
)
HTML_TAG_RE = re.compile(r"<[^>]*>")
EMOTICON_RE = re.compile(r"(?::|;|=)(?:-)?(?:\)|\(|D|P)")
NON_WORD_RE = re.compile(r"[\W]+")


def preprocess_text(text):
	if not isinstance(text, str):
		return ""
	text = URL_HASH_RE.sub(" tok_url ", text)
	text = EMAIL_HASH_RE.sub(" tok_email ", text)
	text = PHONE_HASH_RE.sub(" tok_phone ", text)
	text = HTML_TAG_RE.sub(" ", text)
	symbols = EMOTICON_RE.findall(text)
	cleaned = NON_WORD_RE.sub(" ", text.lower())
	if symbols:
		cleaned = cleaned + " " + " ".join(symbols).replace("-", "")
	return cleaned


def combine_text_columns(df):
	if isinstance(df, pd.DataFrame):
		return df.fillna("").astype(str).agg(" ".join, axis=1)
	arr = np.asarray(df, dtype=object)
	return pd.Series([" ".join("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) for row in arr])


def extract_missing_flags(df):
	if not isinstance(df, pd.DataFrame):
		df = pd.DataFrame(df)
	out = np.zeros(df.shape, dtype=np.float32)
	for j, col in enumerate(df.columns):
		s = df[col]
		is_miss = s.isna() | (s.fillna("").astype(str).str.strip() == "")
		out[:, j] = is_miss.to_numpy(dtype=np.float32)
	return out


def extract_hash_flags(df):
	joined = combine_text_columns(df)
	has_url = joined.str.contains(URL_HASH_RE, regex=True).to_numpy(dtype=np.float32)
	has_email = joined.str.contains(EMAIL_HASH_RE, regex=True).to_numpy(dtype=np.float32)
	has_phone = joined.str.contains(PHONE_HASH_RE, regex=True).to_numpy(dtype=np.float32)
	return np.column_stack([has_url, has_email, has_phone]).astype(np.float32)


def prepare_categoricals(df):
	if not isinstance(df, pd.DataFrame):
		df = pd.DataFrame(df, columns=CATEGORICAL_COLUMNS + [LOCATION_COLUMN])
	out = pd.DataFrame(index=df.index)
	for col in CATEGORICAL_COLUMNS:
		out[col] = df[col].fillna("MISSING").astype(str).str.strip().replace("", "MISSING")
	country = df[LOCATION_COLUMN].fillna("").astype(str).str.split(",").str[0].str.strip()
	out["country"] = country.replace("", "MISSING")
	return out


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
	text_pipe = Pipeline([
		("combine", FunctionTransformer(combine_text_columns, validate=False)),
		(
			"tfidf",
			TfidfVectorizer(
				stop_words="english",
				sublinear_tf=True,
				ngram_range=(1, 2),
				max_features=3000,
				preprocessor=preprocess_text,
			),
		),
	])

	cat_pipe = Pipeline([
		("prep", FunctionTransformer(prepare_categoricals, validate=False)),
		("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)),
	])

	salary_pipe = Pipeline([
		("parse", FunctionTransformer(parse_salary_range, validate=False)),
		("scale", StandardScaler()),
	])

	col_transformer = ColumnTransformer(
		transformers=[
			("text_tfidf", text_pipe, TEXT_COLUMNS),
			("categoricals", cat_pipe, CATEGORICAL_COLUMNS + [LOCATION_COLUMN]),
			("missing_flags", FunctionTransformer(extract_missing_flags, validate=False), MISSING_FLAG_COLUMNS),
			("hash_flags", FunctionTransformer(extract_hash_flags, validate=False), TEXT_COLUMNS),
			("salary", salary_pipe, [SALARY_COLUMN]),
			("binary", FunctionTransformer(parse_binary_flags, validate=False), BINARY_COLUMNS),
		],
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
