import os

from modules.hashing import calculate_hash
from modules.signatures import verify_signature
from modules.qr_handler import read_qr
from modules.issuer import create_verification_payload
from models import get_document_by_id
from modules.forensics import compare_documents


def verify_document(pdf_path, qr_image_path):
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError("PDF file not found.")

    if not os.path.isfile(qr_image_path):
        raise FileNotFoundError("QR image not found.")

    # 1. Calculate uploaded document hash
    uploaded_hash = calculate_hash(pdf_path)

    # 2. Read QR code
    document_id = read_qr(qr_image_path)

    if not document_id:
        return {
            "status": "INVALID",
            "message": "QR code could not be detected."
        }

    # 3. Retrieve original document record
    original = get_document_by_id(document_id)

    if not original:
        return {
            "status": "INVALID",
            "message": "Document record not found."
        }

    # 4. Reconstruct signed payload
    payload = create_verification_payload(
        original["document_id"],
        original["original_filename"],
        original["file_hash"]
    )

    # 5. Verify digital signature
    signature_valid = verify_signature(
        payload,
        original["digital_signature"]
    )

    if not signature_valid:
        return {
            "status": "INVALID",
            "message": "Digital signature verification failed."
        }

    # 6. Compare file hashes
    hash_matches = uploaded_hash == original["file_hash"]

    if hash_matches:
        return {
            "status": "AUTHENTIC",
            "message": "Document is authentic.",
            "document_id": document_id,
            "signature_valid": True,
            "hash_matches": True
        }

    # 7. OCR the submitted file and compare it with the signed text
    result = compare_documents(original["extracted_text"], pdf_path)

    status, message = {
        "TAMPERED": ("ALTERED", "Substantive document differences were detected."),
        "AUTHENTIC": ("CONTENT_MATCH_FILE_CHANGED",
                      "No meaningful text change was found, but the file itself has changed."),
    }.get(result["status"], ("INCONCLUSIVE",
                             result.get("message", "Could not compare the documents.")))

    changes = [{
        "field": c["field"],
        "original": c["original"],
        "submitted": c["tampered"],
        "severity": c["risk_level"],
        "explanation": c["reason"],
    } for c in result["changes"]]

    summary = message
    if changes:
        summary = "; ".join(
            f'{c["field"]}: "{c["original"]}" became "{c["submitted"]}"' for c in changes)
    method = {"gemini": "Gemini", "rules": "built-in rules"}.get(result["method"], "text matching")
    summary += f' (Text similarity {result["similarity"]}%, checked with {method}.)'

    return {
        "status": status,
        "message": message,
        "document_id": document_id,
        "signature_valid": True,
        "hash_matches": False,
        "suspect_text": result["suspect_text"],
        "semantic_analysis": {"summary": summary, "changes": changes},
    }
