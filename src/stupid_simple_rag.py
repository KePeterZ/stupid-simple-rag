import os
import polars as pl
import bm25s
from bm25s.tokenization import tokenize

class StupidSimpleRAG:
    def __init__(self):
        # Load the indexed document list from parquet file if it exists
        os.makedirs("data", exist_ok=True)
        if os.path.exists("data/chunks.parquet"):
            self.documents = pl.read_parquet("data/chunks.parquet")
        else:
            self.documents = pl.DataFrame(
                schema={
                    "chunk_id": pl.Int64,
                    "doc_path": pl.Utf8,
                    "chunk_text": pl.Utf8
                }
            )
        
        # Initialize the reader and chunker 
        self.reader = Reader()
        self.chunker = Chunker()

        # Initialise the index
        self.index = Index()


    def index_document(self, document_path: str):
        already_indexed = set(self.documents["doc_path"].to_list()) if len(self.documents) > 0 else set()
        if document_path in already_indexed:
            print(f"Skipping {document_path} (already indexed).")
            return

        text = self.reader.read(document_path)

        if len(text) == 0:
            print(f"Skipping {document_path} as it could not be read.")
            return

        chunks = self.chunker.chunk_text(text)

        start_id = len(self.documents)

        new_rows = pl.DataFrame({
            "chunk_id": list(range(start_id, start_id + len(chunks))),
            "doc_path": [document_path] * len(chunks),
            "chunk_text": chunks
        })

        self.documents = pl.concat([self.documents, new_rows])

        # send chunk text to BM25
        self.index.index_chunks(chunks)
    
    def index_folder(self, folder_path: str):
        files = os.listdir(folder_path)
        print(f"Found {len(files)} files in {folder_path}. Starting indexing...")

        already_indexed = set(self.documents["doc_path"].to_list()) if len(self.documents) > 0 else set()

        all_chunks: list[str] = []
        all_paths: list[str] = []

        for i, file in enumerate(files):
            file_path = os.path.join(folder_path, file)
            if not os.path.isfile(file_path):
                continue

            if file_path in already_indexed:
                print(f"Skipping {file_path} (already indexed).")
                continue

            text = self.reader.read(file_path)
            if len(text) == 0:
                print(f"Skipping {file_path} as it could not be read.")
                continue

            chunks = self.chunker.chunk_text(text)
            all_chunks.extend(chunks)
            all_paths.extend([file_path] * len(chunks))
            print(f"Read {i+1}/{len(files)} files.")

        if not all_chunks:
            print("No new files to index.")
            return

        start_id = len(self.documents)
        new_rows = pl.DataFrame({
            "chunk_id": list(range(start_id, start_id + len(all_chunks))),
            "doc_path": all_paths,
            "chunk_text": all_chunks,
        })
        self.documents = pl.concat([self.documents, new_rows])

        # Index all chunks in a single pass
        self.index.index_chunks(all_chunks)
        print(f"Indexed {len(all_chunks)} chunks from {len(all_paths)} files.")
        
    def save_chunks(self):
        # Save the indexed document list to a parquet file
        self.documents.write_parquet("data/chunks.parquet")
    
    def retrieve(self, query: str, k: int = 5):
        query_tokens = tokenize(query)
        docs, scores = self.index.retriever.retrieve(query_tokens, k=k)

        # docs[0] contains BM25S corpus indices — use them directly to look up
        # chunk text from the index's corpus, which stays in sync with the BM25S index.
        retrieved_chunks = [self.index.corpus[doc] for doc in docs[0]]

        return retrieved_chunks, scores[0]

class Reader:
    def __init__(self):
        self.readers = {
            "md": self.read_markdown_file,
        }
    
    def read(self, document_path: str):
        # Get file extension
        ext = document_path.split(".")[-1]
        if ext in self.readers:
            return self.readers[ext](document_path)
        else:
            print(f"Unsupported file type: {ext}")
            return ""

    def read_markdown_file(self, file_path: str) -> str:
        text = ""

        with open(file_path, "r") as f:
            text = f.read()

        return text

class Chunker:
    def __init__(self, chunk_size: int = 100):
        self.chunk_size = chunk_size

    def chunk_text(self, text: str):
        words = text.split()
        chunks = []

        for i in range(0, len(words), self.chunk_size):
            chunk = " ".join(words[i:i+self.chunk_size])
            chunks.append(chunk)

        return chunks
    
class Index:
    def __init__(self):
        try:
            self.retriever = bm25s.BM25.load("data/bm25s_index")
            # Load corpus separately and keep it as a plain list of strings.
            # We don't use load_corpus=True because BM25S then returns corpus
            # objects (dicts) from retrieve() instead of integer indices.
            corpus_path = os.path.join("data/bm25s_index", "corpus.jsonl")
            if os.path.exists(corpus_path):
                import json
                with open(corpus_path, "r") as f:
                    self.corpus = [json.loads(line)["text"] for line in f if line.strip()]
            else:
                self.corpus = []
        except:  # noqa: E722
            self.retriever = bm25s.BM25()
            self.corpus = []

    def index_chunks(self, chunks: list[str]):
        # Get existing corpus
        corpus = list(self.corpus)

        # Append new chunks
        corpus.extend(chunks)

        # Tokenize everything
        tokens = tokenize(corpus)

        # Rebuild index
        self.retriever = bm25s.BM25()
        self.retriever.index(tokens)

        # Keep corpus in sync with the BM25S index
        self.corpus = corpus

        # Save index and corpus
        os.makedirs("data", exist_ok=True)
        self.retriever.save("data/bm25s_index", corpus=corpus)