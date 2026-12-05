"""Text extraction used by the issuer and verifier. OCR lives in forensics.py."""
from modules import forensics


def extract_text(path):
    """Digital text from a PDF, with OCR for scanned PDFs and images."""
    return forensics.extract_text(path).strip()


def extract_text_ocr(path):
    return extract_text(path)
