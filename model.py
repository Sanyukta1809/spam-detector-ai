import pandas as pd
import pickle
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# LOAD DATASET
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
data = pd.read_csv(url, sep="\t", names=["label", "message"])

# CONVERT LABELS
data["label"] = data["label"].map({"ham": 0, "spam": 1})

# TEXT CLEANING FUNCTION
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\\S+', '', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# CLEAN MESSAGES
data["message"] = data["message"].apply(clean_text)

# SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    data["message"],
    data["label"],
    test_size=0.2,
    random_state=42
)

# BETTER TEXT UNDERSTANDING
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1,2),
    max_features=5000
)

X_train_vec = vectorizer.fit_transform(X_train)

# BETTER MODEL
model = LogisticRegression(max_iter=2000)

model.fit(X_train_vec, y_train)

# SAVE FILES
pickle.dump(model, open("model/spam_model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("Improved spam detector trained successfully!")