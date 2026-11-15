"""Step 1: get plain text out of an uploaded contract (PDF, DOCX, TXT, scans, photos)."""
from pathlib import Path

_ocr_reader = None


def extract_text(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _from_pdf(path)
    if ext == ".docx":
        return _from_docx(path)
    if ext == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        return _ocr(path.read_bytes())
    raise ValueError(f"Unsupported file type: {ext}")


def _from_pdf(path):
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        text = "\n".join((p.extract_text() or "") for p in pdf.pages).strip()
    if len(text) >= 50:
        return text
    return _ocr_pdf(path)   # no text layer -> scanned document


def _from_docx(path):
    import docx
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:                      # contracts often keep terms in tables
        for row in t.rows:
            parts.append(" ".join(c.text.strip() for c in row.cells if c.text.strip()))
    return "\n".join(parts)


def _ocr_pdf(path):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    out = []
    with fitz.open(str(path)) as pdf:
        for page in pdf:
            pix = page.get_pixmap(dpi=200)
            out.append(_ocr(pix.tobytes("png")))
    text = "\n".join(out).strip()
    if not text:
        raise ValueError("Could not read any text from this PDF.")
    return text


def _ocr(image_bytes):
    """EasyOCR (CNN-based) first, Tesseract as a lighter fallback."""
    global _ocr_reader
    try:
        import easyocr
        if _ocr_reader is None:
            _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        lines = _ocr_reader.readtext(image_bytes, detail=0, paragraph=True)
        return "\n".join(lines)
    except ImportError:
        pass
    try:
        import io
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(io.BytesIO(image_bytes)))
    except ImportError:
        raise RuntimeError("OCR needs easyocr (pip install easyocr) or pytesseract.")
