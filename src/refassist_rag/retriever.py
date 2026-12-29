from .vectorstore import get_vectorstore

THRESHOLD = 0.40   # maximum distance we accept
TOP_K = 4          # number of chunks we ask for

db = get_vectorstore()


def retrieve(question):
    results = db.similarity_search_with_score(question, k=TOP_K)
    return [doc for doc, score in results if score <= THRESHOLD]