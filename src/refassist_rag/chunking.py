import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
ARTICLE = re.compile(r"^ARTICLE (\d+):\s*(.*)")


def group_by_article(pages):
    """Turn page documents into a list of articles."""
    articles = []
    for page in pages:
        number = page.metadata["page_number"]
        for line in page.page_content.splitlines():
            match = ARTICLE.match(line)
            if match:
                articles.append(
                    {"article": int(match[1]), "title": match[2], "lines": []}
                )
            elif articles:
                current = articles[-1]
                # a title continuing onto a second line is all capitals
                if not current["lines"] and line.isupper() and not line[0].isdigit():
                    current["title"] += " " + line
                else:
                    current["lines"].append((line, number))
    return articles


def split_articles(pages):
    """Split each article into chunks with citation metadata."""
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=350, chunk_overlap=50
    )
    chunks = []
    for art in group_by_article(pages):
        text = "\n".join(line for line, _ in art["lines"])
        # page number of every character in the text
        page_of = [p for line, p in art["lines"] for _ in line + "\n"]
        header = f"Article {art['article']}: {art['title']}"

        start = -1
        for piece in splitter.split_text(text):
            start = text.find(piece, start + 1)
            end = start + len(piece) - 1
            chunks.append(
                Document(
                    page_content=f"{header}\n{piece}",
                    metadata={
                        "article": art["article"],
                        "title": art["title"],
                        "page_start": page_of[start],
                        "page_end": page_of[end],
                    },
                )
            )
    return chunks


def format_source(meta):
    """Format a chunk's metadata as a citation."""
    start, end = meta["page_start"], meta["page_end"]
    pages = f"p. {start}" if start == end else f"pp. {start}-{end}"
    return f"Article {meta['article']}: {meta['title']} ({pages})"