"""Turn uploaded files into plain text. Unsupported types fail loudly."""
import io

SUPPORTED = (".pdf", ".docx", ".txt", ".md")


class ParseError(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
    elif name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(data))
        text = "\n\n".join(p.text for p in doc.paragraphs)
    elif name.endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="replace")
    else:
        raise ParseError(f"Unsupported file type. Use one of: {', '.join(SUPPORTED)}")

    text = text.strip()
    if len(text) < 50:
        raise ParseError(
            "Couldn't read any text from this file. Scanned PDFs need OCR, which isn't supported yet."
        )
    return text
