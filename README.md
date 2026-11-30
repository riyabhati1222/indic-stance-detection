# 🌍 IndicStance AI – Multilingual Climate Stance Detection

An AI-powered Natural Language Processing (NLP) application that classifies comments related to climate change and global warming into three stance categories: **FAVOR, AGAINST, and NONE**.

The project uses a fine-tuned **XLM-RoBERTa (Cross-lingual Language Model – RoBERTa)** transformer model and provides a web-based interface built using Streamlit.

## 🚀 Live Demo

**Hugging Face Model:**  
https://huggingface.co/riyabhati1222/indic-stance-xlm-roberta

**Streamlit Application:**  
[Add your public Streamlit URL here]

## 📌 Project Objective

The objective of this project is to identify people's opinions and attitudes toward the statement:

> "Climate change and global warming is a serious concern."

The system classifies text comments into three categories:

| Class | Description |
|---|---|
| FAVOR | Supports the idea that climate change is a serious concern. |
| AGAINST | Opposes or denies that climate change is a serious concern. |
| NONE | Expresses no clear stance or is unrelated to the claim. |

## 🧠 Model Architecture

This project uses **XLM-RoBERTa-base**, a multilingual transformer model.

- Pretrained model: `FacebookAI/xlm-roberta-base`
- Fine-tuning framework: Hugging Face Transformers
- Number of output classes: 3
- Maximum token length: 128
- Training epochs: 5
- Learning rate: 2e-5
- Batch size: 8
- Loss function: Weighted Cross Entropy Loss

Class weights were applied to help address the imbalance in the English training dataset.

## 📊 Dataset

The model was trained using English climate-related stance data derived from the SemEval-2016 Task 6 dataset.

The filtered English dataset contained **445 comments**.

| Dataset split | Number of comments |
|---|---:|
| Training | 356 |
| Validation | 89 |
| Total | 445 |

### English training label distribution

| Label | Comments |
|---|---:|
| AGAINST | 65 |
| FAVOR | 212 |
| NONE | 168 |

Hindi and Bengali comments were also used for language-wise prediction experiments.

The Bengali evaluation dataset contained 100 labelled comments:
- FAVOR: 50
- AGAINST: 30
- NONE: 20

The Hindi prediction dataset contained 235 comments without ground-truth labels.

## 📈 Model Evaluation

### English validation results

| Metric | Score |
|---|---:|
| Accuracy | 75% |
| Precision (Macro) | 0.68 |
| Recall (Macro) | 0.69 |
| Macro F1-score | 0.69 |

### Bengali evaluation results

| Metric | Score |
|---|---:|
| Accuracy | 40% |
| Precision (Macro) | 0.27 |
| Recall (Macro) | 0.38 |
| Macro F1-score | 0.29 |

**Hindi evaluation:** Formal accuracy and F1-score have not been calculated because the Hindi dataset does not contain ground-truth labels.

### Observations

- The model performed better on English validation data.
- Bengali classification performance was limited.
- The model struggled to identify neutral Bengali comments.
- Hindi predictions require further validation using a labelled Hindi test dataset.

These results highlight the challenges of cross-lingual stance detection when training data is primarily available in one language.

## 🖥️ Application Features

- Hindi and Bengali language selection.
- Text input for climate-related comments.
- Automated stance prediction.
- Prediction confidence score.
- Probability distribution for all three classes.
- Interactive Streamlit interface.
- Public web deployment.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Model training and experimentation |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| PyTorch | Deep learning |
| Hugging Face Transformers | XLM-RoBERTa model |
| Scikit-learn | Model evaluation |
| Streamlit | Web application |
| Hugging Face Hub | Model hosting |
| GitHub | Source code management |

## 📁 Project Structure

```text
indic-stance-detection/
│
├── app.py
├── requirements.txt
├── README.md
│
└── Model hosted separately on Hugging Face
```

## ⚙️ Installation and Local Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/indic-stance-detection.git
```

### 2. Open the project directory

```bash
cd indic-stance-detection
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your local browser.

## 🔗 Important Links

- **Hugging Face Model:** https://huggingface.co/riyabhati1222/indic-stance-xlm-roberta
- **Streamlit Community Cloud:** https://share.streamlit.io/
- **Hugging Face:** https://huggingface.co/
- **GitHub:** https://github.com/

## ⚠️ Limitations

- The model was primarily trained on English data.
- Hindi and Bengali cross-lingual predictions may be inaccurate.
- Bengali evaluation performance is currently limited.
- Hindi predictions have not been evaluated against labelled ground-truth data.
- Prediction confidence represents model probability, not guaranteed correctness.
- The model is designed for climate-related stance detection, not general sentiment analysis.

## 🔮 Future Improvements

- Expand the labelled Hindi and Bengali training datasets.
- Fine-tune the model using high-quality Indic-language examples.
- Improve neutral stance detection.
- Evaluate performance using independent language-specific test datasets.
- Experiment with multilingual transformer architectures.
- Improve inference speed and deployment efficiency.

## 👩‍💻 Project Information

**Project Title:** Detecting Stance in Media on Global Warming for Indic Languages

**Model:** XLM-RoBERTa-base

**Application:** IndicStance AI

**Deployment:** Streamlit Community Cloud

---

*This project was developed as an academic NLP and multilingual machine learning project.*
https://indic-stance-detection-pszqqupkxt4ycuh4ngwqql.streamlit.app/
