from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Hi, meeting tomorrow at 10am",
    "Your assignment is due tomorrow",
    "Congratulations! You won 1 lakh prize, click here",
    "Free money, win lottery now",
    "Please send your notes",
    "Get free recharge offer now"
]
y = [0, 0, 1, 1, 0, 1]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, y)

test_emails = ["You won free prize click now", "Class tomorrow at 9am"]
test_X = vectorizer.transform(test_emails)

print("Predictions:", model.predict(test_X))
print("1 = Spam, 0 = Not Spam")
