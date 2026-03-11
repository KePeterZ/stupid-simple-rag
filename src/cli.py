import typer
from stupid_simple_rag import StupidSimpleRAG

app = typer.Typer()


@app.command()
def _cmd(name: str):
    print(f"Hello {name}")


@app.command()
def test():
    rag = StupidSimpleRAG()
    rag.index_folder("corpus")
    rag.save_chunks()

    print(f"Currently there are {len(rag.documents)} chunks indexed.")
    print(rag.retrieve("is the axolotl endangered", k=3))

@app.command()
def chat():
    rag = StupidSimpleRAG()
    rag.index_folder("corpus")
    rag.save_chunks()

    while True:
        text = input("Enter your query (or 'exit' to quit): ")
        if text.lower() == "exit":
            break
        print(rag.retrieve(text, k=1))


def main():
    app()


if __name__ == "__main__":
    main()