from sklearn.feature_extraction.text import CountVectorizer

univectorizer = CountVectorizer()
corpus=[
    "python makes coding fun",
    "python makes learning fun"
]
X=univectorizer.fit_transform(corpus)
print(univectorizer.get_feature_names_out())
print(X.toarray())

bivectorizer = CountVectorizer(ngram_range=(2, 2))
X=bivectorizer.fit_transform(corpus)
print(bivectorizer.get_feature_names_out())
print(X.toarray())