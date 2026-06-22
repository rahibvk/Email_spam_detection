# Email Spam Classifier

An interactive, responsive web application that classifies email text as **Spam** or **Safe (Not Spam)**. This project uses a pre-trained **Multinomial Naive Bayes** classifier model trained against a bag-of-words CountVectorizer pipeline.

---

## 🚀 Features

- **Machine Learning Powered**: Uses a pre-trained `scikit-learn` Naive Bayes model trained on a standard email spam dataset.
- **Interactive Quick-Sample Library**: Easily click and test pre-loaded spam/safe templates (Lottery scams, SIH Hackathon messages, etc.).
- **Dynamic Frontend Dashboard**: Built with modern Tailwind CSS and smooth slide-up/fade transitions.
- **Real-time Confidence Metrics**: Displays classification probabilities (e.g. 99.9% Spam Probability or Safe Confidence) with visual progress bars.
- **No Page Reloads**: Uses AJAX/Fetch APIs for server communication and shows elegant loader skeletons during analysis.
- **Double-fallback Backend**: Handles both JSON requests and traditional HTML form posts seamlessly.

---

## 📁 Project Structure

```text
├── app.py                      # Flask backend application
├── requirements.txt            # Project python dependencies
├── .gitignore                  # Git ignore rules
├── templates/
│   └── spam_classifier.html    # Tailwind CSS dashboard template
└── model/
    ├── cv.pkl                  # CountVectorizer model
    └── clf.pkl                 # Naive Bayes Classifier model
```

---

## 🛠️ Installation & Setup

### Prerequisites
Make sure you have **Python 3.7+** installed.

### 1. Clone the repository
```bash
git clone https://github.com/rahibvk/Email_spam_detection.git
cd Email_spam_detection
```

### 2. Create and Activate Virtual Environment

Using standard Python virtual environments:
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

Or using **Conda**:
```bash
conda create -n spam-classifier python=3.7.10 -y
conda activate spam-classifier
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Flask Server
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000/`.

---

## 🧠 How It Works

1. **Vectorization**: The input email content is transformed into a frequency matrix of tokens using the pre-loaded `CountVectorizer` (`cv.pkl`).
2. **Classification**: The vector is classified using the `MultinomialNB` model (`clf.pkl`) to identify if it matches spam word distributions.
3. **Probability Scoring**: `predict_proba()` computes the confidence interval of the classification to show exactly how sure the model is about its decision.
