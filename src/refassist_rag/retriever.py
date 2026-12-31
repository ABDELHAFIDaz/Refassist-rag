from .vectorstore import get_vectorstore

retriever = get_vectorstore().as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 4, "score_threshold": 0.60},
)


def retrieve(question):
    return retriever.invoke(question)