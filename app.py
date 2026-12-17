import hashlib
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from job_posting import (
	CATEGORICAL_COLUMNS,
	EMAIL_HASH_RE,
	FEATURE_COLUMNS,
	PHONE_HASH_RE,
	TEXT_COLUMNS,
	URL_HASH_RE,
)

MODEL_PATH = Path("artifacts") / "model.joblib"
MODEL_RELEASE_URL = (
	"https://github.com/Sibghat-Ullah016/Fake-Job-Posting/releases/download/v1.0.0/model.joblib"
)
EXPECTED_MODEL_SHA256 = "93d8c6cfad1ca704c8389386456f0f19589941de23aa8655011e78444aa13652"

COUNTRY_ALIASES = {
	"united states": "US",
	"united states of america": "US",
	"usa": "US",
	"u.s.": "US",
	"u.s.a.": "US",
	"united kingdom": "GB",
	"uk": "GB",
	"great britain": "GB",
	"england": "GB",
	"pakistan": "PK",
	"canada": "CA",
	"india": "IN",
	"germany": "DE",
	"australia": "AU",
	"france": "FR",
	"netherlands": "NL",
	"singapore": "SG",
	"united arab emirates": "AE",
	"uae": "AE",
}

REAL_SAMPLE = {
	"title": "Senior Backend Python Engineer",
	"location": "United States, CA, San Francisco",
	"department": "Engineering",
	"salary_range": "$130,000 - $165,000",
	"company_profile": (
		"CloudScale Analytics is a Series B SaaS company founded in 2018 helping enterprise teams "
		"monitor distributed data pipelines. We have 180 employees across San Francisco and Austin "
		"and are backed by leading institutional investors."
	),
	"description": (
		"We are hiring a Senior Backend Python Engineer to design and maintain reliable REST APIs "
		"and streaming ingestion services. You will collaborate with product managers, review PRs, "
		"write automated pytest suites, and mentor junior engineers."
	),
	"requirements": (
		"5+ years of production Python experience, strong SQL and PostgreSQL skills, familiarity with "
		"Docker, CI/CD pipelines, and AWS cloud services. BS in Computer Science or equivalent experience."
	),
	"benefits": (
		"Comprehensive medical, dental, and vision insurance, 401(k) match, flexible PTO, annual "
		"learning stipend, and hybrid office setup."
	),
	"employment_type": "Full-time",
	"required_experience": "Mid-Senior level",
	"required_education": "Bachelor's Degree",
	"industry": "FinTech",
	"function": "Engineering",
	"telecommuting": False,
	"has_company_logo": True,
	"has_questions": True,
}

FAKE_SAMPLE = {
	"title": "Urgent Data Entry Clerk - Work From Home Daily Payout",
	"location": "US, TX, Houston",
	"department": "",
	"salary_range": "90k-140k",
	"company_profile": "",
	"description": (
		"Immediate opening! Earn $500-$900 weekly working just 2 hours a day from home. No experience "
		"needed, start today! Contact our HR hiring manager directly at hr.fastpay2026@gmail.com, "
		"visit https://fast-remote-hire.biz, or call +1-555-019-8372 for instant onboarding."
	),
	"requirements": "Must have a smartphone or laptop and share your bank details for direct payroll setup.",
	"benefits": "",
	"employment_type": "Part-time",
	"required_experience": "Entry level",
	"required_education": "Unspecified",
	"industry": "Financial Services",
	"function": "Administrative",
	"telecommuting": True,
	"has_company_logo": False,
	"has_questions": False,
}

AI_SCAM_SAMPLE = {
	"title": "Remote AI Operations & Digital Settlement Coordinator",
	"location": "US, NY, New York",
	"department": "Operations",
	"salary_range": "$85,000 - $110,000",
	"company_profile": (
		"Apex Global Digital Solutions is an established enterprise technology consultancy founded in 2018 "
		"in New York, delivering automated treasury workflows, cloud operations, and compliance analytics "
		"for over 200 institutional partners worldwide."
	),
	"description": (
		"We are hiring a remote coordinator to reconcile daily digital settlement batches and coordinate "
		"partner payouts via our internal portal. Onboarding is conducted directly on Telegram with our "
		"lead recruiter @apex_hr_desk. New hires complete a refundable $150 verification transfer in USDT "
		"prior to receiving encrypted workstation credentials."
	),
	"requirements": "Strong attention to detail, reliable internet connection, and Telegram installed for onboarding.",
	"benefits": "Flexible remote schedule, weekly performance bonuses, and paid training.",
	"employment_type": "Full-time",
	"required_experience": "Associate",
	"required_education": "Bachelor's Degree",
	"industry": "Information Technology and Services",
	"function": "Operations",
	"telecommuting": True,
	"has_company_logo": True,
	"has_questions": True,
}

UPFRONT_PAYMENT_RE = re.compile(
	r"\b(?:refundable\s+(?:\$\d[\d,]*\s+)?(?:security\s+)?deposit|security\s+deposit|"
	r"verification\s+transfer|registration\s+fee|training\s+fee|equipment\s+fee|"
	r"bank\s+details|check\s+deposit|pay\s+to\s+start|upfront\s+(?:fee|payment|deposit))\b|"
	r"\$\d[\d,]*\s+(?:refundable\s+)?(?:security\s+)?deposit\b",
	re.IGNORECASE,
)
CRYPTO_RAILS_RE = re.compile(
	r"\b(?:usdt|bitcoin|crypto\s+wallet|cryptocurrency|zelle|venmo|cashapp|wire\s+transfers?|gift\s+cards?)\b",
	re.IGNORECASE,
)
OFF_PLATFORM_CHAT_RE = re.compile(
	r"\b(?:telegram|whatsapp|signal\s+app)\b|@[a-z0-9_]*hr[a-z0-9_]*",
	re.IGNORECASE,
)
SALARY_TOKEN_RE = re.compile(r"^\s*[$€£]?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kK])?\s*$")


def compute_sha256(file_path):
	path = Path(file_path)
	hasher = hashlib.sha256()
	with path.open("rb") as fh:
		for chunk in iter(lambda: fh.read(1024 * 1024), b""):
			hasher.update(chunk)
	return hasher.hexdigest()


def verify_model_checksum(file_path, expected_sha256=EXPECTED_MODEL_SHA256):
	actual = compute_sha256(file_path)
	return actual.lower() == expected_sha256.lower(), actual


def resolve_model_url():
	env_url = os.environ.get("MODEL_URL", "").strip()
	if env_url:
		return env_url
	try:
		secret_url = str(st.secrets.get("MODEL_URL", "")).strip()
		if secret_url:
			return secret_url
	except Exception:
		pass
	return MODEL_RELEASE_URL


def ensure_model_artifact(model_path=MODEL_PATH, expected_sha256=EXPECTED_MODEL_SHA256):
	target = Path(model_path)
	if target.exists():
		return target

	target.parent.mkdir(parents=True, exist_ok=True)
	tmp_path = target.with_suffix(target.suffix + ".tmp")
	download_url = resolve_model_url()
	request = urllib.request.Request(
		download_url,
		headers={"User-Agent": "FakeJobPostingDetector/1.0"},
	)

	try:
		with urllib.request.urlopen(request, timeout=60) as resp, tmp_path.open("wb") as out_fh:
			while True:
				chunk = resp.read(1024 * 1024)
				if not chunk:
					break
				out_fh.write(chunk)

		ok, actual_sha = verify_model_checksum(tmp_path, expected_sha256)
		if not ok:
			tmp_path.unlink(missing_ok=True)
			raise RuntimeError(
				f"Model integrity check failed (SHA-256 mismatch). "
				f"Expected {expected_sha256[:12]}..., got {actual_sha[:12]}...."
			)

		os.replace(tmp_path, target)
		return target
	except urllib.error.URLError as exc:
		tmp_path.unlink(missing_ok=True)
		raise RuntimeError(
			f"Could not download model artifact from {download_url}: {exc}"
		) from exc
	except Exception:
		tmp_path.unlink(missing_ok=True)
		raise


def _extract_categories_fallback(pipeline):
	col_transformer = pipeline.named_steps["preprocess"].named_steps["columns"]
	ohe = col_transformer.named_transformers_["categoricals"].named_steps["ohe"]
	return {
		col: sorted(str(c) for c in cats if str(c) != "MISSING")
		for col, cats in zip(CATEGORICAL_COLUMNS, ohe.categories_)
	}


@st.cache_resource
def load_artifact(path_str, mtime):
	_ = mtime  # Forces cache invalidation whenever artifacts/model.joblib is rebuilt
	artifact = joblib.load(Path(path_str))
	if not artifact.get("categories"):
		artifact["categories"] = _extract_categories_fallback(artifact["pipeline"])
	return artifact


def normalize_location_input(raw_location):
	if not isinstance(raw_location, str) or not raw_location.strip():
		return ""
	parts = [p.strip() for p in raw_location.split(",")]
	first_lower = parts[0].lower()
	if first_lower in COUNTRY_ALIASES:
		parts[0] = COUNTRY_ALIASES[first_lower]
	return ", ".join(parts)


def _parse_single_salary_amount(token):
	m = SALARY_TOKEN_RE.match(token)
	if not m:
		return None
	num = float(m.group(1).replace(",", ""))
	if m.group(2):
		num *= 1000.0
	return int(round(max(num, 0.0)))


def normalize_salary_input(raw_salary):
	if not isinstance(raw_salary, str) or not raw_salary.strip():
		return ""
	cleaned = raw_salary.strip().replace("–", "-").replace("—", "-")
	parts = cleaned.split("-")
	if len(parts) != 2:
		return cleaned
	low = _parse_single_salary_amount(parts[0])
	high = _parse_single_salary_amount(parts[1])
	if low is None or high is None:
		return cleaned
	return f"{low}-{high}"


def set_form_values(sample_dict, categories=None, preset_label=None):
	categories = categories or {}
	closed_fields = {"employment_type", "required_experience", "required_education"}
	for key, val in sample_dict.items():
		if key in closed_fields and key in categories and val not in ("", *categories[key]):
			val = ""
		st.session_state[f"inp_{key}"] = val
	if preset_label is not None:
		st.session_state["active_preset_label"] = preset_label


def evaluate_policy_guardrail(row):
	combined_text = " ".join(str(row.get(col, "")) for col in TEXT_COLUMNS)
	triggered = {}
	upfront_hits = sorted({m.group(0).lower() for m in UPFRONT_PAYMENT_RE.finditer(combined_text)})
	if upfront_hits:
		triggered["upfront_payment"] = {
			"label": "Upfront Payment / Fee / Deposit / Bank Details Request",
			"matches": upfront_hits,
		}
	crypto_hits = sorted({m.group(0).lower() for m in CRYPTO_RAILS_RE.finditer(combined_text)})
	if crypto_hits:
		triggered["crypto_rails"] = {
			"label": "Crypto / Irreversible Payment Rails",
			"matches": crypto_hits,
		}
	chat_hits = sorted({m.group(0).lower() for m in OFF_PLATFORM_CHAT_RE.finditer(combined_text)})
	if chat_hits:
		triggered["off_platform_chat"] = {
			"label": "Off-Platform Encrypted Chat Onboarding",
			"matches": chat_hits,
		}
	return triggered


def compute_final_verdict(ml_prob, threshold, guardrail_triggered):
	if ml_prob >= threshold:
		return {
			"level": "error",
			"verdict": "FAKE / HIGH RISK (ML Model)",
			"explanation": f"Layer 1 PyTorch MLP risk score ({ml_prob * 100:.2f}%) exceeded threshold ({threshold * 100:.2f}%).",
		}
	if len(guardrail_triggered) >= 2 or "upfront_payment" in guardrail_triggered:
		return {
			"level": "error",
			"verdict": "HIGH RISK — POLICY GUARDRAIL OVERRIDE",
			"explanation": (
				f"Layer 1 ML score was low ({ml_prob * 100:.2f}%) due to 2012–2014 EMSCAD dataset vocabulary gap, "
				f"but Layer 2 Modern Scam Policy Guardrail flagged {len(guardrail_triggered)} high-risk rule(s)."
			),
		}
	if len(guardrail_triggered) == 1:
		return {
			"level": "warning",
			"verdict": "CAUTION / MANUAL REVIEW RECOMMENDED",
			"explanation": (
				f"Layer 1 ML score was below threshold ({ml_prob * 100:.2f}%), "
				"but 1 Layer 2 modern scam policy indicator was detected."
			),
		}
	return {
		"level": "success",
		"verdict": "LEGITIMATE / LOW RISK",
		"explanation": f"Both Layer 1 ML score ({ml_prob * 100:.2f}%) and Layer 2 Policy Guardrail passed.",
	}


def predict_with_guardrail(pipeline, row_data, threshold):
	normalized = dict(row_data)
	normalized["location"] = normalize_location_input(normalized.get("location", ""))
	normalized["salary_range"] = normalize_salary_input(normalized.get("salary_range", ""))
	row_df = pd.DataFrame([normalized])[FEATURE_COLUMNS]
	ml_prob = float(pipeline.predict_proba(row_df)[0, 1])
	guardrail_triggered = evaluate_policy_guardrail(normalized)
	final_result = compute_final_verdict(ml_prob, threshold, guardrail_triggered)
	return ml_prob, guardrail_triggered, final_result


def detect_structural_flags(row):
	flags = []
	if not str(row["company_profile"]).strip():
		flags.append("Missing `company_profile` (9.27x higher fraud rate in training data)")
	if str(row["has_company_logo"]).strip() == "0":
		flags.append("Missing company logo (`has_company_logo = 0`)")
	if not str(row["requirements"]).strip():
		flags.append("Missing `requirements` section")
	if not str(row["benefits"]).strip():
		flags.append("Missing `benefits` section")

	combined_text = " ".join(str(row[col]) for col in TEXT_COLUMNS)
	if EMAIL_HASH_RE.search(combined_text):
		flags.append("Email / `#EMAIL_#` contact detected (normalized to `tok_email`, 3.3x fraud signal)")
	if PHONE_HASH_RE.search(combined_text):
		flags.append("Phone / `#PHONE_#` contact detected (normalized to `tok_phone`, 3.3x fraud signal)")
	if URL_HASH_RE.search(combined_text):
		flags.append("External URL / `#URL_#` detected (normalized to `tok_url`)")
	if str(row["telecommuting"]).strip() == "1" and not str(row["company_profile"]).strip():
		flags.append("Remote (`telecommuting = 1`) combined with missing company profile")
	return flags


def main():
	st.set_page_config(page_title="Fake Job Posting Detector", page_icon="🛡️", layout="wide")
	st.title("🛡️ Fake Job Posting Detector (2-Layer Hybrid System)")
	st.caption(
		"Layer 1: Leakage-Free PyTorch MLP (TF-IDF + Domain Signals) | "
		"Layer 2: Transparent Modern Scam Policy Guardrail | By : Sibghat Ullah"
	)

	if not MODEL_PATH.exists():
		try:
			with st.spinner("Downloading trained model artifact (5.27 MB)..."):
				ensure_model_artifact(MODEL_PATH, EXPECTED_MODEL_SHA256)
		except Exception as exc:
			st.error(
				f"Unable to load model artifact at `{MODEL_PATH}`: {exc}\n\n"
				"For local runs, run `python train_and_save.py` or verify the GitHub Release URL."
			)
			st.stop()

	artifact = load_artifact(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
	pipeline = artifact["pipeline"]
	default_threshold = float(artifact.get("threshold", 0.7565))
	metrics = artifact.get("metrics", {})
	row_cv = metrics.get("row_cv", metrics)
	group_cv = metrics.get("group_cv", {})
	categories = artifact["categories"]

	with st.sidebar:
		st.header("Verified 17,880-Row CV Metrics")
		st.subheader("Row-Level Stratified 5-Fold CV")
		st.metric("OOF PR-AUC", f"{row_cv.get('pr_auc', 0.9011):.4f}")
		st.metric("Fraud F1 (Tuned @ 0.7565)", f"{row_cv.get('f1_tuned', 0.8410):.4f}")
		st.caption(
			f"ROC-AUC: `{row_cv.get('roc_auc', 0.9853):.4f}` | "
			f"Strict Nested F1: `{row_cv.get('strict_nested_f1', 0.8381):.4f}`"
		)

		st.subheader("Unseen-Company Group 5-Fold CV")
		st.metric("Group PR-AUC", f"{group_cv.get('pr_auc', 0.6927):.4f}")
		st.metric("Group Fraud F1", f"{group_cv.get('f1_tuned', 0.6257):.4f}")
		st.caption(
			f"ROC-AUC: `{group_cv.get('roc_auc', 0.9335):.4f}` | "
			"Zero company overlap across folds"
		)

		st.divider()
		threshold = st.slider(
			"ML Decision Threshold",
			min_value=0.05,
			max_value=0.95,
			value=default_threshold,
			step=0.01,
			help=(
				"Because BCEWithLogitsLoss uses pos_weight=4.43 to handle 4.84% fraud imbalance, "
				"raw scores shift upward; 75.65% is the OOF-tuned Best-F1 decision boundary."
			),
		)

	if "inp_title" not in st.session_state:
		set_form_values(REAL_SAMPLE, categories, preset_label="Legitimate Backend Role")

	st.subheader("Try Instant Live Examples (1-Click)")
	col_p1, col_p2, col_p3 = st.columns(3)
	with col_p1:
		st.button(
			"Legitimate Backend Role",
			on_click=set_form_values,
			args=(REAL_SAMPLE, categories, "Legitimate Backend Role"),
			use_container_width=True,
		)
		st.caption("Modern `FinTech` engineer + `$130k–$165k` salary + profile & logo -> low Layer 1 ML risk (Legitimate).")
	with col_p2:
		st.button(
			"Classic Urgent Scam",
			on_click=set_form_values,
			args=(FAKE_SAMPLE, categories, "Classic Urgent Scam"),
			use_container_width=True,
		)
		st.caption("`90k-140k` salary + live email/URL/phone + missing profile & logo -> high Layer 1 ML catch (Fake).")
	with col_p3:
		st.button(
			"AI Telegram/USDT Scam",
			on_click=set_form_values,
			args=(AI_SCAM_SAMPLE, categories, "AI Telegram/USDT Scam"),
			use_container_width=True,
		)
		st.caption("Fake profile & logo + Telegram/USDT/$150 transfer -> low Layer 1 OOV -> Layer 2 Policy Override.")

	fmt_opt = lambda x: "Not Specified" if x == "" else x

	with st.form("job_form"):
		st.subheader("Job Posting Details")
		c1, c2, c3, c4 = st.columns(4)
		with c1:
			title = st.text_input("Title", key="inp_title")
			employment_type = st.selectbox(
				"Employment Type",
				options=[""] + categories["employment_type"],
				format_func=fmt_opt,
				key="inp_employment_type",
			)
		with c2:
			location = st.text_input(
				"Location",
				placeholder="US, CA, San Francisco or GB, LND, London",
				help="Use ISO country prefix (e.g. US, GB, PK, CA, IN). Full names like 'United States' or 'Pakistan' are auto-normalized.",
				key="inp_location",
			)
			required_experience = st.selectbox(
				"Required Experience",
				options=[""] + categories["required_experience"],
				format_func=fmt_opt,
				key="inp_required_experience",
			)
		with c3:
			department = st.text_input("Department", key="inp_department")
			required_education = st.selectbox(
				"Required Education",
				options=[""] + categories["required_education"],
				format_func=fmt_opt,
				key="inp_required_education",
			)
		with c4:
			salary_range = st.text_input(
				"Salary Range",
				placeholder="60000-80000, $130,000 - $165,000, or 130k-165k",
				help="Formats like '$130,000 - $165,000' or '130k-165k' are automatically normalized.",
				key="inp_salary_range",
			)
			industry = st.selectbox(
				"Industry (select or type custom)",
				options=[""] + categories["industry"],
				format_func=fmt_opt,
				accept_new_options=True,
				key="inp_industry",
			)

		c5, c6, c7, c8 = st.columns(4)
		with c5:
			function = st.selectbox(
				"Function (select or type custom)",
				options=[""] + categories["function"],
				format_func=fmt_opt,
				accept_new_options=True,
				key="inp_function",
			)
		with c6:
			telecommuting = st.checkbox("Telecommuting (Remote)", key="inp_telecommuting")
		with c7:
			has_company_logo = st.checkbox("Has Company Logo", key="inp_has_company_logo")
		with c8:
			has_questions = st.checkbox("Has Screening Questions", key="inp_has_questions")

		st.caption(
			"Trained EMSCAD categories in Industry & Function map directly to the OneHotEncoder; "
			"custom typed values are safely handled as unseen/other."
		)

		company_profile = st.text_area("Company Profile", height=90, key="inp_company_profile")
		description = st.text_area("Job Description", height=110, key="inp_description")
		requirements = st.text_area("Requirements", height=90, key="inp_requirements")
		benefits = st.text_area("Benefits", height=80, key="inp_benefits")

		submitted = st.form_submit_button("Analyze Job Posting", type="primary", use_container_width=True)

	if submitted:
		row_data = {
			"title": title,
			"location": location,
			"department": department,
			"salary_range": salary_range,
			"company_profile": company_profile,
			"description": description,
			"requirements": requirements,
			"benefits": benefits,
			"employment_type": employment_type or "",
			"required_experience": required_experience or "",
			"required_education": required_education or "",
			"industry": industry or "",
			"function": function or "",
			"telecommuting": "1" if telecommuting else "0",
			"has_company_logo": "1" if has_company_logo else "0",
			"has_questions": "1" if has_questions else "0",
		}
		ml_prob, guardrail_triggered, final_result = predict_with_guardrail(pipeline, row_data, threshold)
		structural_flags = detect_structural_flags(row_data)

		st.divider()
		st.subheader("Final System Verdict")
		if final_result["level"] == "error":
			st.error(f"**{final_result['verdict']}** — {final_result['explanation']}")
		elif final_result["level"] == "warning":
			st.warning(f"**{final_result['verdict']}** — {final_result['explanation']}")
		else:
			st.success(f"**{final_result['verdict']}** — {final_result['explanation']}")

		col_l1, col_l2 = st.columns(2)
		with col_l1:
			st.markdown("### Layer 1: PyTorch MLP Model")
			st.metric("ML Fraud Risk Score", f"{ml_prob * 100:.2f}%")
			st.caption(
				f"Note: `pos_weight=4.43` shifts scores upward for rare-fraud recall, so the tuned decision threshold is `{threshold * 100:.2f}%`."
			)
			ml_verdict = "FAKE / HIGH RISK" if ml_prob >= threshold else "BELOW THRESHOLD"
			st.write(f"**Layer 1 Verdict:** `{ml_verdict}`")
			if structural_flags:
				st.markdown("**Structural Signals Detected:**")
				for flag in structural_flags:
					st.info(flag)

		with col_l2:
			st.markdown("### Layer 2: Modern Scam Policy Guardrail")
			if guardrail_triggered:
				for info in guardrail_triggered.values():
					st.warning(f"**{info['label']}** — matched: `{', '.join(info['matches'])}`")
			else:
				st.success("No modern scam policy rules triggered (upfront fee, crypto rails, or encrypted chat onboarding).")


if __name__ == "__main__":
	main()
