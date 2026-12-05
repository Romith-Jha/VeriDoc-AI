from database import get_db_connection


def save_document(
    document_id,
    original_filename,
    file_hash,
    extracted_text,
    digital_signature,
    signature_algorithm
):
    conn = get_db_connection()
    try:
        conn.execute("""
            INSERT INTO documents (
                document_id, original_filename, file_hash, extracted_text,
                digital_signature, signature_algorithm
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            document_id, original_filename, file_hash, extracted_text,
            digital_signature, signature_algorithm
        ))
        conn.commit()
    finally:
        conn.close()


def get_document_by_id(document_id):
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (document_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def add_verification_history(filename, document_id, status, severity, sha256_actual):
    conn = get_db_connection()
    try:
        conn.execute("""
            INSERT INTO verification_history
                (filename, document_id, status, severity, sha256_actual)
            VALUES (?, ?, ?, ?, ?)
        """, (filename, document_id, status, severity, sha256_actual))
        conn.commit()
    finally:
        conn.close()


def get_verification_history(limit=100):
    conn = get_db_connection()
    try:
        rows = conn.execute("""
            SELECT checked_at, filename, document_id, status, severity
            FROM verification_history
            ORDER BY id DESC
            LIMIT ?
        """, (int(limit),)).fetchall()

        return [
            {
                "ts": row["checked_at"],
                "filename": row["filename"],
                "doc_id": row["document_id"] or "-",
                "status": row["status"],
                "severity": row["severity"],
            }
            for row in rows
        ]
    finally:
        conn.close()
