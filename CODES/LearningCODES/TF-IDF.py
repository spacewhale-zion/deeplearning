from sklearn.feature_extraction.text import TfidfVectorizer

documents = [
    "model dropout dropout",
    "model training",
    "model evaluation",
    "model dropout"
]

vectorizer = TfidfVectorizer()
document_vectors=vectorizer.fit_transform(documents)

print(vectorizer.get_feature_names_out())

print(vectorizer.idf_.round(3))

print(document_vectors.toarray().round(3))

query_vector = vectorizer.transform(["model dropout"])
scores=(document_vectors@query_vector.T).toarray().ravel()
print(scores.round(3))