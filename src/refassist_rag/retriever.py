from .vectorstore import get_vectorstore

THRESHOLD = 0.40
TOP_K = 4

db = get_vectorstore()


def retrieve(question):
    results = db.similarity_search_with_score(question, k=TOP_K)
    return [doc for doc, score in results if score <= THRESHOLD]