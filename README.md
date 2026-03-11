# `stupid-simple-rag`

This is just a demo project to show off how RAG can be done. 

# Architecture

## Indexing

Files need to be indexed first for the RAG to work. The path to the files that are indexed are stored in the `tables/documents.parquet` file. It has an extremely simple layout:
- `path`: file path as a string.
- `index`: a sequential integer index. This index is used for the other tables.

To index a file, you can use `ssrag index [filename]`. To index a folder, same command, it will just walk the directory.

## Chunking

When a file gets indexed, it uses the default chunking behaviour defined in the `StupidSimpleRAG` class. 

## Embedding

For embedding, I just used BM25S, a quick Python library that works locally. Good enough for this project.

