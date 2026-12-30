import argparse


def main():
    parser = argparse.ArgumentParser(description="WorldCup AI")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="build the vector database")
    ask = commands.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    args = parser.parse_args()

    if args.command == "index":
        from refassist_rag.vectorstore import build_index
        db = build_index()
        print(f"Indexed {len(db.get()['ids'])} chunks.")
    else:
        from refassist_rag.chain import chain
        question = args.question.strip()
        if not question:
            parser.error("the question is empty")
        result = chain.invoke(question)
        print(result["answer"])
        for source in result["sources"]:
            print(f"- {source}")


if __name__ == "__main__":
    main()