import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load Dataset
# spam.csv has columns: v1 = label (ham/spam), v2 = message
df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "message"]
df["label"] = df["label"].map({"ham": 0, "spam": 1})

print("Dataset Shape:", df.shape)
print(df.head())

# 2. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42
)

# 3. Convert Text to Numbers (TF-IDF)
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Train Model - Naive Bayes (Best for Spam)
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 5. Test Model
y_pred = model.predict(X_test_vec)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 6. Predict Your Own Message
def predict_spam(text):
    vec = vectorizer.transform([text])
    result = model.predict(vec)[0]
    return "🚨 SPAM" if result == 1 else "✅ NOT SPAM"

# 7. Try it!
print("\n--- Try Your Own Messages ---")
while True:
    msg = input("\nEnter a message (or type 'exit'): ")
    if msg.lower() == "exit":
        break
    print("Result:", predict_spam(msg))