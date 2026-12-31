sentence = "students study machine learning daily"

tokens=sentence.split()
window_size = 2

center_word="machine"
center_idx=tokens.index(center_word)

context_words = []
for i in range(center_idx - window_size, center_idx + window_size + 1):
    if i != center_idx and 0 <= i < len(tokens):
        context_words.append(tokens[i])

print(f"Center word: {center_word}")
print(f"Context words: {context_words}")

cbow=(context_words,center_word)

print("\nCBOW Training Example:")
print(cbow)

skip_gram=[]
for word in context_words:
    skip_gram.append((center_word, word))

print("\nSkip-gram Training Example:")
for pair in skip_gram:
    print(pair)