import utils.session
import csv
import io

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Page configuration
st.set_page_config(
    page_title="IndicStance AI",
    page_icon="🌍",
    layout="centered",
)

# DEPLOYMENT VERIFICATION
DEPLOYMENT_VERSION = "a7ef99e"
st.sidebar.caption(f"Deployment Version: {DEPLOYMENT_VERSION}")

MODEL_ID = "riyabhati1222/indic-stance-xlm-roberta"

LABELS = {
    0: "AGAINST",
    1: "FAVOR",
    2: "NONE",
}
LABEL_ORDER = ["AGAINST", "FAVOR", "NONE"]

LABEL_ALIASES = {
    "against": "AGAINST",
    "0": "AGAINST",
    "favor": "FAVOR",
    "favour": "FAVOR",
    "1": "FAVOR",
    "none": "NONE",
    "neutral": "NONE",
    "neither": "NONE",
    "2": "NONE",
}

TEXT_COL_CANDIDATES = (
    "clean_comment",
    "comment",
    "tweet",
    "text",
    "statement",
    "sentence",
    "content",
)
LABEL_COL_CANDIDATES = (
    "label",
    "stance",
    "y_true",
    "true_label",
    "ground_truth",
    "target_label",
)


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    device = torch.device("cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device


def decode_uploaded_bytes(raw_bytes: bytes) -> str:
    """Decode uploaded bytes trying UTF-8 (with BOM) before legacy encodings."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def detect_delimiter(sample_text: str, filename: str) -> str | None:
    """Detect whether an uploaded table is tab- or comma-separated."""
    lower_name = filename.lower()
    if lower_name.endswith(".tsv"):
        return "\t"

    lines = [line for line in sample_text.splitlines() if line.strip()][:10]
    if not lines:
        return ","

    header = lines[0]
    if "\t" in header and "," not in header:
        return "\t"

    try:
        dialect = csv.Sniffer().sniff("\n".join(lines), delimiters=",\t;|")
        return dialect.delimiter
    except csv.Error:
        return "\t" if "\t" in header else ","


def parse_uploaded_file(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse an uploaded CSV, TSV, or TXT dataset into a DataFrame."""
    text = decode_uploaded_bytes(raw_bytes)
    delimiter = detect_delimiter(text, filename)

    df = pd.read_csv(io.StringIO(text), sep=delimiter)

    # If a .txt file has plain one-comment-per-line text without a recognized header,
    # treat all non-empty lines (including line 1) as comments.
    if (
        filename.lower().endswith(".txt")
        and len(df.columns) == 1
        and str(df.columns[0]).strip().lower() not in TEXT_COL_CANDIDATES
    ):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        df = pd.DataFrame({"comment": lines})

    return df


def find_matching_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    """Find the first column matching any candidate name case-insensitively."""
    lower_map = {str(col).strip().lower(): col for col in columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def normalize_label(value) -> str | None:
    """Normalize dataset stance labels into AGAINST, FAVOR, or NONE."""
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    if key.endswith(".0") and key[:-2].isdigit():
        key = key[:-2]
    return LABEL_ALIASES.get(key)


def predict_batch(
    texts: list[str],
    tokenizer,
    model,
    device,
    batch_size: int = 16,
    progress_callback=None,
) -> tuple[list[str], list[float]]:
    """Run batched stance inference and return predicted labels and confidence percentages."""
    predictions: list[str] = []
    confidences: list[float] = []
    total = len(texts)

    for start in range(0, total, batch_size):
        batch_texts = [str(t) for t in texts[start : start + batch_size]]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)

        pred_ids = torch.argmax(probs, dim=1).tolist()
        for row_idx, pred_id in enumerate(pred_ids):
            predictions.append(LABELS[int(pred_id)])
            confidences.append(float(probs[row_idx, pred_id]) * 100.0)

        if progress_callback is not None and total > 0:
            progress_callback(min(start + len(batch_texts), total) / total)

    return predictions, confidences


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
) -> dict:
    """Compute accuracy, macro/per-class precision/recall/F1, and confusion matrix."""
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = (correct / total) if total else 0.0

    matrix = {
        true_lbl: {pred_lbl: 0 for pred_lbl in LABEL_ORDER}
        for true_lbl in LABEL_ORDER
    }
    for t, p in zip(y_true, y_pred):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1

    per_class_rows = []
    for lbl in LABEL_ORDER:
        tp = matrix[lbl][lbl]
        fp = sum(matrix[other][lbl] for other in LABEL_ORDER if other != lbl)
        fn = sum(matrix[lbl][other] for other in LABEL_ORDER if other != lbl)
        support = sum(matrix[lbl].values())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class_rows.append(
            {
                "Class": lbl,
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1-score": round(f1, 4),
                "Support": support,
            }
        )

    macro_precision = sum(r["Precision"] for r in per_class_rows) / len(LABEL_ORDER)
    macro_recall = sum(r["Recall"] for r in per_class_rows) / len(LABEL_ORDER)
    macro_f1 = sum(r["F1-score"] for r in per_class_rows) / len(LABEL_ORDER)

    confusion_df = pd.DataFrame(
        [
            [matrix[true_lbl][pred_lbl] for pred_lbl in LABEL_ORDER]
            for true_lbl in LABEL_ORDER
        ],
        index=[f"Actual: {lbl}" for lbl in LABEL_ORDER],
        columns=[f"Pred: {lbl}" for lbl in LABEL_ORDER],
    )

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class_df": pd.DataFrame(per_class_rows),
        "confusion_df": confusion_df,
    }


st.title("🌍 IndicStance AI")
st.subheader("Multilingual Climate Stance Detection")

st.write(
    "Analyze whether a comment supports, opposes, "
    "or expresses no clear stance on climate change "
    "as a serious concern."
)

st.info("Experimental model: predictions may be inaccurate, especially for Bengali.")

tab_single, tab_file = st.tabs(["💬 Single Statement", "📁 Upload Dataset File"])

with tab_single:
    language = st.selectbox(
        "Select comment language",
        ["Hindi", "Bengali", "English"],
    )

    comment = st.text_area(
        "Enter your comment",
        placeholder="Type your comment here...",
        height=150,
    )

    if st.button("Analyze Stance", type="primary"):
        if not comment.strip():
            st.warning("Please enter a comment.")
        else:
            try:
                with st.spinner("Analyzing your comment..."):
                    tokenizer, model, device = load_model()

                    inputs = tokenizer(
                        comment,
                        return_tensors="pt",
                        truncation=True,
                        max_length=128,
                        padding=True,
                    )

                    inputs = {
                        key: value.to(device)
                        for key, value in inputs.items()
                    }

                    with torch.no_grad():
                        outputs = model(**inputs)

                    probabilities = torch.softmax(outputs.logits, dim=1)[0]

                    prediction_id = int(torch.argmax(probabilities))
                    prediction = LABELS[prediction_id]
                    confidence = float(probabilities[prediction_id]) * 100

                st.success("Prediction completed!")

                st.metric("Predicted Stance", prediction)
                st.metric("Model Confidence", f"{confidence:.2f}%")

                st.caption(
                    "Confidence is the model's predicted probability, "
                    "not a guarantee of correctness."
                )

                st.subheader("Class probabilities")

                for index, label in LABELS.items():
                    st.write(f"{label}: {probabilities[index].item() * 100:.2f}%")

            except Exception as e:
                st.error(f"Error loading or running model: {e}")

with tab_file:
    st.write(
        "Upload a `.csv`, `.tsv`, or `.txt` file containing comments "
        "(and optional ground-truth labels such as `FAVOR`/`Favour`, "
        "`AGAINST`/`Against`, `NONE`/`Neutral`) to run batch predictions "
        "and evaluate model accuracy."
    )

    uploaded_file = st.file_uploader(
        "Upload dataset file",
        type=["csv", "tsv", "txt"],
    )

    if uploaded_file is not None:
        try:
            df = parse_uploaded_file(uploaded_file.getvalue(), uploaded_file.name)
        except Exception as e:
            st.error(f"Could not parse uploaded file: {e}")
            df = None

        if df is not None and df.empty:
            st.warning("The uploaded file contains no rows.")
        elif df is not None:
            st.caption(f"Loaded `{uploaded_file.name}` ({len(df)} rows, {len(df.columns)} columns)")

            with st.expander("Preview uploaded data", expanded=False):
                st.dataframe(df.head(5), use_container_width=True)

            columns = [str(c) for c in df.columns]
            default_text_col = find_matching_column(columns, TEXT_COL_CANDIDATES)
            default_label_col = find_matching_column(columns, LABEL_COL_CANDIDATES)

            text_col_index = columns.index(default_text_col) if default_text_col in columns else 0
            text_col = st.selectbox(
                "Comment / text column",
                options=columns,
                index=text_col_index,
            )

            no_label_option = "None (Predictions only — skip accuracy)"
            label_options = [no_label_option] + columns
            label_col_index = (
                label_options.index(default_label_col)
                if default_label_col in label_options
                else 0
            )
            label_col = st.selectbox(
                "Ground-truth label column (optional, required for accuracy)",
                options=label_options,
                index=label_col_index,
            )

            # Optional Target filter (helpful for multi-target datasets like SemEval-2016)
            filtered_df = df.copy()
            target_col = find_matching_column(columns, ("target",))
            if target_col is not None:
                unique_targets = [
                    str(t) for t in filtered_df[target_col].dropna().unique().tolist()
                ]
                if len(unique_targets) > 1:
                    all_targets_opt = "All targets"
                    target_options = [all_targets_opt] + unique_targets
                    default_target = "Climate Change is a Real Concern"
                    default_target_idx = (
                        target_options.index(default_target)
                        if default_target in target_options
                        else 0
                    )
                    selected_target = st.selectbox(
                        f"Filter by `{target_col}`",
                        options=target_options,
                        index=default_target_idx,
                    )
                    if selected_target != all_targets_opt:
                        filtered_df = filtered_df[
                            filtered_df[target_col].astype(str) == selected_target
                        ].copy()
                        st.caption(f"Filtered to {len(filtered_df)} rows for target: `{selected_target}`")

            batch_size = st.select_slider(
                "Batch size",
                options=[8, 16, 32, 64],
                value=16,
            )

            selected_target_key = (
                selected_target
                if target_col is not None and len(unique_targets) > 1
                else None
            )
            current_signature = (
                uploaded_file.name,
                uploaded_file.size,
                text_col,
                label_col,
                selected_target_key,
            )

            if st.button("Run File Evaluation", type="primary"):
                valid_text_mask = (
                    filtered_df[text_col].notna()
                    & filtered_df[text_col].astype(str).str.strip().ne("")
                )
                eval_df = filtered_df[valid_text_mask].copy().reset_index(drop=True)

                if eval_df.empty:
                    st.warning(f"No non-empty text rows found in `{text_col}`.")
                    st.session_state.pop("file_eval_result", None)
                else:
                    try:
                        with st.spinner("Loading model..."):
                            tokenizer, model, device = load_model()

                        progress_bar = st.progress(0.0, text="Running model inference...")
                        preds, confs = predict_batch(
                            eval_df[text_col].astype(str).tolist(),
                            tokenizer,
                            model,
                            device,
                            batch_size=batch_size,
                            progress_callback=lambda frac: progress_bar.progress(
                                frac,
                                text=f"Running model inference... ({int(frac * 100)}%)",
                            ),
                        )
                        progress_bar.empty()

                        eval_df["predicted_stance"] = preds
                        eval_df["confidence_%"] = [round(c, 2) for c in confs]

                        metrics = None
                        skipped_count = 0
                        has_label_col = label_col != no_label_option

                        if has_label_col:
                            eval_df["true_stance"] = eval_df[label_col].apply(normalize_label)
                            labelled_mask = eval_df["true_stance"].notna()
                            labelled_df = eval_df[labelled_mask]
                            skipped_count = int((~labelled_mask).sum())

                            if not labelled_df.empty:
                                metrics = compute_classification_metrics(
                                    labelled_df["true_stance"].tolist(),
                                    labelled_df["predicted_stance"].tolist(),
                                )
                                eval_df["is_correct"] = (
                                    eval_df["true_stance"] == eval_df["predicted_stance"]
                                )

                        st.session_state["file_eval_result"] = {
                            "signature": current_signature,
                            "eval_df": eval_df,
                            "metrics": metrics,
                            "skipped_count": skipped_count,
                            "has_label_col": has_label_col,
                            "text_col": text_col,
                            "label_col": label_col,
                            "filename": uploaded_file.name,
                        }

                    except Exception as e:
                        st.error(f"Error running file evaluation: {e}")

            saved_result = st.session_state.get("file_eval_result")
            if saved_result and saved_result["signature"] == current_signature:
                eval_df = saved_result["eval_df"]
                metrics = saved_result["metrics"]
                skipped_count = saved_result["skipped_count"]
                has_label_col = saved_result["has_label_col"]
                res_text_col = saved_result["text_col"]
                res_label_col = saved_result["label_col"]

                st.success(f"Completed predictions on {len(eval_df)} rows!")

                if has_label_col:
                    if skipped_count > 0:
                        st.warning(
                            f"Skipped {skipped_count} row(s) with missing or unrecognized "
                            f"labels in `{res_label_col}` when calculating accuracy."
                        )

                    if metrics is None:
                        st.error(
                            f"No recognized labels (`AGAINST`, `FAVOR`/`Favour`, "
                            f"`NONE`/`Neutral`) found in `{res_label_col}`."
                        )
                    else:
                        st.subheader("Model Evaluation Metrics")
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric(
                            "Accuracy",
                            f"{metrics['accuracy'] * 100:.2f}%",
                            help=f"{metrics['correct']} / {metrics['total']} correct",
                        )
                        col2.metric("Macro F1", f"{metrics['macro_f1']:.4f}")
                        col3.metric("Macro Precision", f"{metrics['macro_precision']:.4f}")
                        col4.metric("Macro Recall", f"{metrics['macro_recall']:.4f}")

                        st.caption(
                            f"Evaluated on {metrics['total']} labelled rows "
                            f"({metrics['correct']} correct)."
                        )

                        st.subheader("Per-Class Metrics")
                        st.dataframe(
                            metrics["per_class_df"],
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.subheader("Confusion Matrix")
                        st.dataframe(metrics["confusion_df"], use_container_width=True)

                st.subheader("Predicted Class Distribution")
                dist_df = (
                    eval_df["predicted_stance"]
                    .value_counts()
                    .reindex(LABEL_ORDER, fill_value=0)
                    .rename_axis("Stance")
                    .reset_index(name="Count")
                )
                st.dataframe(dist_df, use_container_width=True, hide_index=True)

                st.subheader("Predictions Preview")
                display_cols = [res_text_col]
                if has_label_col and "true_stance" in eval_df.columns:
                    display_cols.append("true_stance")
                display_cols.extend(["predicted_stance", "confidence_%"])
                if "is_correct" in eval_df.columns:
                    display_cols.append("is_correct")

                preview_df = eval_df[display_cols]
                if "is_correct" in eval_df.columns:
                    filter_choice = st.radio(
                        "Filter rows",
                        ["All rows", "Misclassified only", "Correct only"],
                        horizontal=True,
                    )
                    if filter_choice == "Misclassified only":
                        preview_df = preview_df[eval_df["is_correct"] == False]  # noqa: E712
                    elif filter_choice == "Correct only":
                        preview_df = preview_df[eval_df["is_correct"] == True]  # noqa: E712

                st.dataframe(preview_df, use_container_width=True)

                csv_bytes = eval_df.to_csv(index=False).encode("utf-8-sig")
                base_name = saved_result["filename"].rsplit(".", 1)[0]
                st.download_button(
                    label="Download Predictions CSV",
                    data=csv_bytes,
                    file_name=f"{base_name}_predictions.csv",
                    mime="text/csv",
                )

st.divider()
st.caption("Powered by XLM-RoBERTa | Indic Language NLP Project")
