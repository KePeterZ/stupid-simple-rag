import bm25s

# Create your corpus here
corpus = [
    "The cat is on the roof.",
]

# Tokenize the corpus and index it
ret_loaded = bm25s.BM25.load("bm25s_index_animals", load_corpus=True)

corpus_tokens = bm25s.tokenize(corpus)
ret_loaded.index(corpus_tokens)

print(corpus_tokens)

# You can now search the corpus with a query
query = "where is the cat?"
query_tokens = bm25s.tokenize(query)
docs, scores = ret_loaded.retrieve(query_tokens, k=2)
print(f"Best result (score: {scores[0, 0]:.2f}): {docs[0, 0]}")

# Happy with your index? Save it for later...
ret_loaded.save("bm25s_index_animals")

# ...and load it when needed
