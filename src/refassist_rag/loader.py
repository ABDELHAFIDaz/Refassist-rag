from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

PDF_PATH = Path(__file__).resolve().parents[2] / "data" / "fwc26-regulations.pdf"

def clean_text(text: str, page_number: int) -> str:
    text = text.replace("\u2011", "-").replace("\u00ad", "")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line]

    # drop the header: everything up to the page number, near the top
    for i, line in enumerate(lines[:5]):
        if line == str(page_number):
            lines = lines[i + 1:]
            break

    return "\n".join(lines)

def load_pages():
    pages = PyPDFLoader(str(PDF_PATH)).load()[7:72]
    for page in pages:
        number = page.metadata["page"] + 1
        page.page_content = clean_text(page.page_content, number)
        page.metadata["page_number"] = number
    return pages