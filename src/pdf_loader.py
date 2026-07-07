# pdf_loader.py
import fitz  # PyMuPDF

def load_pdf_text(pdf_path):
    doc = fitz.open(pdf_path)
    pages = [page.get_text("text") for page in doc]
    doc.close()
    return "\n\n".join(pages)