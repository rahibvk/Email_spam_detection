import os
import pickle
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load the vectorizer and classifier
model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
cv_path = os.path.join(model_dir, "cv.pkl")
clf_path = os.path.join(model_dir, "clf.pkl")

if os.path.exists(cv_path) and os.path.exists(clf_path):
    cv = pickle.load(open(cv_path, 'rb'))
    clf = pickle.load(open(clf_path, 'rb'))
else:
    cv = None
    clf = None

@app.route('/', methods=['GET'])
def home():
    return render_template('spam_classifier.html', email_content="", prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    if not cv or not clf:
        error_msg = "Model files not found or loaded. Please check the model directory."
        if request.is_json:
            return jsonify({'error': error_msg}), 500
        return render_template('spam_classifier.html', error=error_msg)

    # Handle both JSON fetch requests and standard form posts
    if request.is_json:
        data = request.get_json()
        email = data.get('email', '')
    else:
        email = request.form.get('email-content', '')

    if not email or not email.strip():
        error_msg = "Please type or paste some email content."
        if request.is_json:
            return jsonify({'error': error_msg}), 400
        return render_template('spam_classifier.html', error=error_msg)

    # Make prediction
    X = cv.transform([email])
    prediction = int(clf.predict(X)[0])
    probabilities = clf.predict_proba(X)[0]
    
    prob_ham = float(probabilities[0])
    prob_spam = float(probabilities[1])
    
    label = "Spam" if prediction == 1 else "Not Spam"
    
    result = {
        'prediction': prediction,
        'label': label,
        'prob_spam': round(prob_spam * 100, 2),
        'prob_ham': round(prob_ham * 100, 2)
    }
    
    if request.is_json:
        return jsonify(result)
        
    return render_template('spam_classifier.html', 
                           email_content=email,
                           prediction=prediction, 
                           label=label,
                           prob_spam=result['prob_spam'],
                           prob_ham=result['prob_ham'])

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)