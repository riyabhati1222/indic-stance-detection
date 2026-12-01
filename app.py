
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Page configuration
st.set_page_config(
    page_title="IndicStance AI",
    page_icon="🌍",
    layout="centered"
)

# DEPLOYMENT VERIFICATION
DEPLOYMENT_VERSION = "a7ef99e"
st.sidebar.caption(f"Deployment Version: {DEPLOYMENT_VERSION}")

MODEL_ID = "riyabhati1222/indic-stance-xlm-roberta"

LABELS = {
    0: "AGAINST",
    1: "FAVOR",
    2: "NONE"
}

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    device = torch.device("cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device

st.title("🌍 IndicStance AI")
st.subheader("Multilingual Climate Stance Detection")

st.write(
    "Analyze whether a comment supports, opposes, "
    "or expresses no clear stance on climate change "
    "as a serious concern."
)

st.info("Experimental model: predictions may be inaccurate, especially for Bengali.")

language = st.selectbox(
    "Select comment language",
    ["Hindi", "Bengali"]
)

comment = st.text_area(
    "Enter your comment",
    placeholder="Type your comment here...",
    height=150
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
                    padding=True
                )

                inputs = {
                    key: value.to(device)
                    for key, value in inputs.items()
                }

                with torch.no_grad():
                    outputs = model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits, dim=1
                )[0]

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
                st.write(f"{label}: {probabilities[index].item()*100:.2f}%")

        except Exception as e:
            st.error(f"Error loading or running model: {e}")

st.divider()
st.caption("Powered by XLM-RoBERTa | Indic Language NLP Project")
