# 🌍 IndicStance AI – Multilingual Climate Stance Detection

## 📌 Project Overview

IndicStance AI is a multilingual Natural Language Processing (NLP) project that identifies people's opinions about climate change and global warming.

It classifies text comments into three categories:

- **FAVOR:** Supports the view that climate change is a serious concern.
- **AGAINST:** Opposes or disagrees with the view.
- **NONE:** Neutral, unrelated, or no clear stance.

The system supports three languages:
- English 🇬🇧
- Hindi 🇮🇳
- Bengali 🇧🇩

## 🎯 Project Objective

The main objective is to develop a multilingual stance detection system that can understand climate-related comments in English, Hindi, and Bengali and automatically classify their opinions.

## 🤖 Model Architecture

- **Model:** XLM-RoBERTa-base
- **Model Type:** Transformer-based multilingual language model
- **Task:** Text Classification
- **Number of Classes:** 3
- **Version:** V2

XLM-RoBERTa was selected because it supports multiple languages and is suitable for multilingual NLP tasks.

## 📊 V2 – Final Evaluation Results

The following are the reported evaluation results for V2:

| Language | Accuracy | Macro-F1 |
|---|---:|---:|
| English | 80.47% | 0.5891 |
| Bengali | 85.62% | 0.8560 |
| Hindi | 70.94% | 0.7102 |

### Performance Analysis

- **English:** Good overall accuracy, but AGAINST detection needs improvement.
- **Bengali:** Strong reported performance with a macro-F1 score of 0.8560.
- **Hindi:** Good reported performance with a macro-F1 score of 0.7102.

### English Class-wise F1 Scores

| Class | F1 Score |
|---|---:|
| FAVOR | 0.8794 |
| NONE | 0.6774 |
| AGAINST | 0.2105 |

**Observation:** The model performs less effectively when identifying AGAINST comments in English. This indicates an area for future improvement.

## ⚙️ Technologies Used

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- XLM-RoBERTa
- Pandas
- Scikit-learn
- Streamlit
- Git and GitHub

## 🔄 Project Workflow

1. Collected and prepared climate-related text datasets.
2. Cleaned and preprocessed the text data.
3. Assigned three stance labels: FAVOR, AGAINST, and NONE.
4. Selected the XLM-RoBERTa-base multilingual model.
5. Fine-tuned the model for climate stance classification.
6. Evaluated the model on English, Hindi, and Bengali datasets.
7. Saved and uploaded the trained V2 model to Hugging Face.
8. Developed a Streamlit web application.
9. Deployed the application for online predictions.

## 🌐 Live Application

Try the deployed application:

[IndicStance AI – Streamlit App](https://indic-stance-detection-pszqqupkxt4ycuh4ngwqql.streamlit.app/)

## 🤗 Hugging Face Model

The trained model is hosted on Hugging Face:

[IndicStance AI – XLM-RoBERTa Model](https://huggingface.co/riyabhati1222/indic-stance-xlm-roberta)

## 💻 GitHub Repository

[View Source Code on GitHub](https://github.com/riyabhati1222/indic-stance-detection)

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/riyabhati1222/indic-stance-detection.git
```

### 2. Navigate to the project folder

```bash
cd indic-stance-detection
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

## ✨ Key Features

- Multilingual climate stance detection.
- Supports English, Hindi, and Bengali text input.
- Three-class classification: FAVOR, AGAINST, and NONE.
- Displays prediction confidence scores.
- Shows class-wise prediction probabilities.
- Web-based interface using Streamlit.
- Trained model hosted on Hugging Face.

## ⚠️ Limitations

- Performance varies across languages and stance categories.
- English AGAINST detection requires further improvement.
- Confidence scores represent model probabilities, not guaranteed correctness.
- Further testing is required to verify dataset quality, remove possible duplicates, and rule out train-test data leakage.
- Results depend on the quality and representativeness of the evaluation datasets.

## 🔮 Future Improvements

- Improve English AGAINST classification.
- Increase the size and diversity of multilingual training data.
- Perform additional data leakage and duplicate checks.
- Improve generalization across languages.
- Experiment with additional multilingual transformer models.
- Improve prediction reliability through further evaluation.

## 👩‍💻 Project Information

**Project Name:** IndicStance AI – Multilingual Climate Stance Detection  
**Model Version:** V2  
**Domain:** Natural Language Processing (NLP), Machine Learning, Multilingual AI  
**Languages:** English, Hindi, Bengali  
**Classification:** FAVOR, AGAINST, NONE

---

*IndicStance AI aims to make climate opinion analysis more accessible across multiple languages using multilingual Natural Language Processing.*
https://indic-stance-detection-pszqqupkxt4ycuh4ngwqql.streamlit.app/
