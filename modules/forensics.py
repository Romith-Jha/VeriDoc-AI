"""
forensics.py  --  Member 2: OCR + LLM Forensic Diff  (VeriDoc AI)

Main function for Member 1 to call from Flask /verify:

    from forensics import compare_documents
    result = compare_documents(original_text, "path/to/suspect.pdf")

Returns a dict:
{
  "status": "AUTHENTIC" | "TAMPERED",
  "similarity": 97.3,
  "overall_risk": "NONE" | "LOW" | "MEDIUM" | "HIGH" | "CRITICAL",
  "changes": [ {field, original, tampered, risk_level, reason}, ... ],
  "method": "gemini" | "rules",
  "suspect_text": "..."   # text read from the suspect file (for the UI)
}
"""
import os
import re
import json
import difflib

# ---------- optional libraries (code still works if some are missing) ----------
try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None
try:
    from rapidfuzz import fuzz
except ImportError:
    fuzz = None

import cv2
import numpy as np
import pytesseract
from PIL import Image

# Windows users: uncomment and fix the path
# Auto-detect the usual Windows install location so no manual edit is needed
_WIN_TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.name == "nt" and os.path.exists(_WIN_TESS):
    pytesseract.pytesseract.tesseract_cmd = _WIN_TESS

RISK_ORDER = ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]


# =============================== 1. TEXT EXTRACTION ===============================
def _fix_rotation(gray):
    """Straighten pages scanned sideways/upside down using Tesseract's orientation detector."""
    try:
        osd = pytesseract.image_to_osd(gray)
        m = re.search(r"Rotate: (\d+)", osd)
        angle = int(m.group(1)) if m else 0
        if angle == 90:
            gray = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif angle == 180:
            gray = cv2.rotate(gray, cv2.ROTATE_180)
        elif angle == 270:
            gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    except Exception:
        pass  # OSD fails on tiny images; just continue
    return gray


def _ocr_variants(img_bgr):
    """OCR the same image several ways (different preprocessing). Returns a list of texts."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 1800:  # small images OCR badly, so enlarge
        scale = 1800 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = _fix_rotation(gray)
    den = cv2.fastNlMeansDenoising(gray, None, 10)
    _, otsu = cv2.threshold(den, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)   # sharpen soft/blurry photos
    variants = [(otsu, "--psm 6"), (gray, "--psm 6"), (adaptive, "--psm 6"), (sharp, "--psm 6"), (otsu, "--psm 4")]
    texts = []
    for im, cfg in variants:
        try:
            texts.append(pytesseract.image_to_string(im, config=cfg))
        except pytesseract.TesseractError:
            pass
    return texts


def _score_vs_reference(text, ref_tokens):
    """Share of the reference words that appear in this OCR text (higher = better reading)."""
    got = {_norm_token(t) for t in text.split()}
    return sum(1 for t in ref_tokens if t in got) / max(1, len(ref_tokens))


def _ocr_array(img_bgr, reference=None):
    texts = _ocr_variants(img_bgr)
    if not texts:
        return ""
    if not reference:
        return texts[0]
    ref_tokens = [_norm_token(t) for t in reference.split()]
    return max(texts, key=lambda t: _score_vs_reference(t, ref_tokens))


def extract_image_text(path, reference=None):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return _ocr_array(img, reference)


def extract_pdf_text(path, reference=None):
    if fitz is None:
        raise RuntimeError("PyMuPDF not installed: pip install pymupdf")
    doc = fitz.open(path)
    text = "".join(page.get_text() for page in doc)
    if len(text.strip()) > 20:          # real digital text found, which is the best case
        doc.close()
        return text
    # scanned PDF: render pages to images, then OCR
    out = ""
    for page in doc:
        pix = page.get_pixmap(dpi=300)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        if pix.n == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        out += _ocr_array(arr, reference) + "\n"
    doc.close()
    return out


def extract_text(path, reference=None):
    """Works for PDF, PNG, JPG, etc. `reference` (the original text) helps pick the best OCR reading."""
    if path.lower().endswith(".pdf"):
        return extract_pdf_text(path, reference)
    return extract_image_text(path, reference)


# =============================== 2. CLEANING ===============================
def clean(text):
    """Canonical form: lowercase, single spaces. Member 1 must use this when saving original text."""
    text = text.lower()
    text = re.sub(r"[\u2018\u2019]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _norm_token(tok):
    return re.sub(r"[^\w.%/-]", "", tok.lower())


# =============================== 3. FUZZY MATCH + DIFF ===============================

def strip_edge_junk(text, reference):
    """
    Photos of screens/paper often add stray marks at line starts and ends ("|", "yy", "Vay").
    Using the original as a guide, drop short unknown tokens at the edges of each OCR line.
    Tokens that contain digits are NEVER dropped, so changed numbers stay visible.
    """
    vocab = {_norm_token(t) for t in reference.split()}

    def is_junk(tok):
        n = _norm_token(tok)
        if any(ch.isdigit() for ch in tok):
            return False
        if n in vocab:
            return False
        return (not re.search(r"[a-z0-9]", tok.lower())) or len(n) <= 4

    out = []
    for line in text.splitlines():
        toks = line.split()
        k = 0
        while toks and k < 3 and is_junk(toks[0]):
            toks.pop(0); k += 1
        k = 0
        while toks and k < 3 and is_junk(toks[-1]):
            toks.pop(); k += 1
        if toks:
            out.append(" ".join(toks))
    return "\n".join(out)


def similarity(a, b):
    if fuzz is not None:
        return fuzz.ratio(a, b)
    return difflib.SequenceMatcher(None, a, b).ratio() * 100


def find_diffs(original, suspect, context=3):
    """
    Word-level diff. Returns list of dicts: original / tampered pieces plus nearby words
    (context) so a human or the LLM can tell WHICH field changed.
    """
    a = original.split()
    b = suspect.split()
    an = [_norm_token(t) for t in a]
    bn = [_norm_token(t) for t in b]
    sm = difflib.SequenceMatcher(None, an, bn, autojunk=False)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        diffs.append({
            "original": " ".join(a[i1:i2]),
            "tampered": " ".join(b[j1:j2]),
            "context_before": " ".join(a[max(0, i1 - context):i1]),
            "context_after": " ".join(a[i2:i2 + context]),
            "kind": tag,  # replace / delete / insert
            "i1": i1, "i2": i2, "n": len(a),
        })
    return diffs



# =============================== 3b. ALIGNMENT (ignores junk around the document) ===============================
def align_to_original(orig, sus, chunk=6):
    """
    Phone photos contain extra junk (desk, menus, borders). Instead of diffing the whole suspect
    text, take the original in small chunks of words and find where each chunk best matches in
    the suspect text. Returns (diffs, aligned_suspect_text, confidence 0..1).
    """
    o, s = orig.split(), sus.split()
    sn = [_norm_token(t) for t in s]
    diffs, scores, matched = [], [], []
    starts = list(range(0, len(o), chunk))
    if len(starts) > 1 and len(o) - starts[-1] < 4:
        starts.pop()          # a tiny last piece cannot be matched reliably, so merge it into the previous one
    for k, i in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(o)
        c = o[i:end]
        cs = " ".join(_norm_token(t) for t in c)
        n = len(c)
        best = (0.0, 0, n)
        for size in {max(1, n - 1), n, n + 1}:
            for st in range(0, max(1, len(s) - size + 1)):
                sm = difflib.SequenceMatcher(None, cs, " ".join(sn[st:st + size]))
                if sm.quick_ratio() <= best[0]:
                    continue
                r = sm.ratio()
                if r > best[0]:
                    best = (r, st, size)
        r, st, size = best
        scores.append(r)
        if r < 0.45:   # this part of the original is not visible at all
            diffs.append({"original": " ".join(c), "tampered": "(not found in suspect)",
                          "context_before": "", "context_after": "", "kind": "missing"})
            continue
        win = s[st:st + size]
        matched.extend(win)
        if r >= 0.999:
            continue
        for d in find_diffs(" ".join(c), " ".join(win)):
            at_edge = d["i1"] == 0 or d["i2"] >= d["n"]
            has_digit = any(ch.isdigit() for ch in d["original"] + d["tampered"])
            if d["kind"] in ("insert", "delete") and at_edge and not has_digit:
                continue   # window boundary effect, not a real edit
            g1, g2 = i + d["i1"], i + d["i2"]   # position in the WHOLE original
            d["context_before"] = " ".join(o[max(0, g1 - 4):g1])
            d["context_after"] = " ".join(o[g2:g2 + 3])
            diffs.append(d)
    conf = sum(scores) / len(scores) if scores else 0.0
    return diffs, " ".join(matched), conf

_CONFUSABLE = str.maketrans({"o": "0", "l": "1", "i": "1", "s": "5", "b": "8", "z": "2", "|": "1"})


def _is_ocr_noise(d):
    """Differences that are most likely scan noise, not fraud."""
    o, t = d["original"].lower(), d["tampered"].lower()
    if t and re.search(r"[^\w\s.:/,'&()-]", t):
        return True   # symbols like ? or the euro sign mean OCR garbage, not a typed edit
    if d["kind"] == "insert" and not any(ch.isdigit() for ch in t):
        if all(len(_norm_token(w)) <= 3 for w in t.split()):
            return True   # a stray 1-3 letter mark, not a meaningful added word
    if d["kind"] == "replace":
        # letters OCR often confuses with digits: S/5, O/0, l/1, B/8 ...  (cs2022045 vs c52022045)
        if o.translate(_CONFUSABLE) == t.translate(_CONFUSABLE):
            return True
        if any(ch.isdigit() for ch in o + t):
            return False  # real number changes are never ignored
        if len(o.split()) == 1 and len(t.split()) == 1 and rule_classify(d)["risk_level"] != "CRITICAL":
            return difflib.SequenceMatcher(None, o, t).ratio() >= 0.88
    return False


# =============================== 4. RULE-BASED CLASSIFIER (no API needed) ===============================
FIELD_HINTS = [
    (r"\b(cgpa|gpa|grade|marks|percentage|score)\b|%", "Grade / Marks", "CRITICAL"),
    (r"\b(roll|reg|registration|id|serial|enrol\w*)\b|\bno\.|\bnumber\b", "ID Number", "CRITICAL"),
    (r"\b(date|issued|dated|issue)\b", "Date", "HIGH"),
    (r"\b(certify|certifies|awarded|presented|mr|ms|mrs|dr|name)\b", "Name", "CRITICAL"),
    (r"\b(rs|inr|amount|salary|stipend)\b|\$|\u20b9", "Amount", "CRITICAL"),
    (r"\b(degree|b\.?tech|m\.?tech|bachelor|master|diploma|ph\.?d)\b", "Degree / Course", "HIGH"),
    (r"\b(jan|feb|mar|apr|may|jun|june|jul|aug|sep|oct|nov|dec)\b|\b\d{4}\b", "Date", "HIGH"),
]


def rule_classify(d):
    """Guess the field from the words BEFORE the changed value (labels come first), then the value itself."""
    field, risk = "Text", "LOW"
    for part in (d["context_before"], d["original"] + " " + d["tampered"], d["context_after"]):
        part = part.lower()
        hits = [(max(m.end() for m in re.finditer(p, part)), -n, f, r)
                for n, (p, f, r) in enumerate(FIELD_HINTS) if re.search(p, part)]
        if hits:
            field, risk = max(hits)[2:]
            break
    if any(ch.isdigit() for ch in d["original"] + d["tampered"]) and risk in ("LOW", "MEDIUM"):
        risk = "HIGH"
    if d.get("kind") == "insert" and len(d["tampered"].split()) >= 3:
        field, risk = "Added text", "HIGH"
    elif d.get("kind") == "delete" and len(d["original"].split()) >= 3:
        field, risk = "Removed text", "HIGH"
    return {
        "field": field,
        "original": d["original"] or "(nothing)",
        "tampered": d["tampered"] or "(removed)",
        "risk_level": risk,
        "reason": f"'{d['original'] or '-'}' was changed to '{d['tampered'] or '-'}' near '{d['context_before']}'",
    }


# =============================== 5. GEMINI LLM DIFF ===============================
PROMPT = """You are a document-forensics expert checking for forged certificates, letters and reports.
Below are the ORIGINAL text (issued and signed by the institution) and the SUSPECT text (extracted by OCR
from an uploaded file). RAW_DIFFS lists the places where they differ.

Rules:
- The SUSPECT text may come from a noisy phone photo. Ignore differences caused only by OCR noise,
  spacing, capitalisation or punctuation. If a difference looks like an OCR misread (1/l/I, 0/O, 5/S,
  8/B) or garbled words, give it risk_level LOW and say 'possible OCR error' in the reason.
- For every REAL change give: field (e.g. 'CGPA', 'Issue Date', 'Student Name', 'Roll No'),
  original, tampered, risk_level, reason (one short sentence).
- risk_level: CRITICAL = grades, names, ID numbers, amounts, degree title;
  HIGH = dates, institution; MEDIUM = job title/duration/other facts; LOW = typo/formatting.
- If nothing meaningful changed, return [].
- Return ONLY a JSON list. No markdown, no extra text.

ORIGINAL:
{orig}

SUSPECT:
{sus}

RAW_DIFFS:
{diffs}
"""

_client = None
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")


def _get_client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def llm_diff(orig, sus, diffs):
    clean_diffs = [{k: d[k] for k in ("original", "tampered", "context_before", "context_after", "kind")} for d in diffs]
    resp = _get_client().models.generate_content(
        model=MODEL_NAME,
        contents=PROMPT.format(orig=orig, sus=sus, diffs=json.dumps(clean_diffs, indent=1)),
        config={"temperature": 0},
    )
    txt = resp.text.strip()
    txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.M).strip()   # strip markdown fences if any
    data = json.loads(txt)
    if not isinstance(data, list):
        raise ValueError("LLM did not return a list")
    clean_items = []
    for it in data:
        risk = str(it.get("risk_level", "MEDIUM")).upper()
        clean_items.append({
            "field": it.get("field", "Unknown"),
            "original": str(it.get("original", "")),
            "tampered": str(it.get("tampered", "")),
            "risk_level": risk if risk in RISK_ORDER else "MEDIUM",
            "reason": it.get("reason", ""),
        })
    return clean_items


# =============================== 6. MAIN ENTRY POINT ===============================
def overall_risk(changes):
    if not changes:
        return "NONE"
    return max((c["risk_level"] for c in changes), key=RISK_ORDER.index)


def compare_texts(original_text, suspect_text, use_llm=True, exact=False):
    """Core logic on plain text (easy to unit-test without files)."""
    orig = clean(original_text)
    sus = clean(suspect_text if exact else strip_edge_junk(suspect_text, orig))
    score = round(similarity(orig, sus), 2)
    base = {"similarity": score, "suspect_text": suspect_text}

    if exact:   # digital text: compare every word, including additions
        diffs, aligned, conf = find_diffs(orig, sus, context=4), sus, score / 100
        conf = 1.0 if score >= 40 else conf
    else:
        diffs, aligned, conf = align_to_original(orig, sus)
    base["confidence"] = round(conf, 2)
    if conf < 0.60:
        return {**base, "status": "INCONCLUSIVE", "overall_risk": "NONE", "changes": [],
                "method": "none",
                "message": "Image too unclear or wrong document. Please upload a clearer scan."}

    if not exact:
        diffs = [d for d in diffs if not _is_ocr_noise(d)]
    if not diffs:
        return {**base, "status": "AUTHENTIC", "overall_risk": "NONE", "changes": [], "method": "fuzzy"}

    changes, method = None, "rules"
    if use_llm and os.environ.get("GEMINI_API_KEY"):
        try:
            changes = llm_diff(orig, aligned, diffs)
            method = "gemini"
        except Exception as e:      # never crash during the demo
            print("[forensics] LLM failed, using rules:", e)
    if changes is None or (exact and not changes):
        changes = [rule_classify(d) for d in diffs]

    status = "TAMPERED" if changes else "AUTHENTIC"
    return {**base, "status": status, "overall_risk": overall_risk(changes),
            "changes": changes, "method": method}


def compare_documents(original_text, suspect_path, use_llm=True):
    """Call this from Flask /verify."""
    suspect_text = extract_text(suspect_path, reference=clean(original_text))
    exact = False
    if fitz is not None and suspect_path.lower().endswith(".pdf"):
        doc = fitz.open(suspect_path)
        exact = len("".join(page.get_text() for page in doc).strip()) > 20
        doc.close()
    return compare_texts(original_text, suspect_text, use_llm=use_llm, exact=exact)


# =============================== 7. FORENSIC REPORT (JSON + PDF) ===============================
def export_report_json(result, doc_name, out_path):
    import datetime
    report = {"document": doc_name,
              "checked_at": datetime.datetime.utcnow().isoformat() + "Z",
              **{k: v for k, v in result.items() if k != "suspect_text"}}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return out_path


def export_report_pdf(result, doc_name, out_path):
    import datetime
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(out_path, pagesize=A4)
    risk_color = {"NONE": colors.green, "LOW": colors.orange, "MEDIUM": colors.orange,
                  "HIGH": colors.red, "CRITICAL": colors.darkred}[result["overall_risk"]]
    story = [
        Paragraph("VeriDoc AI - Forensic Verification Report", styles["Title"]),
        Paragraph(f"Document: {doc_name}", styles["Normal"]),
        Paragraph(f"Checked at: {datetime.datetime.utcnow():%Y-%m-%d %H:%M} UTC", styles["Normal"]),
        Paragraph(f"Text similarity: {result['similarity']}%", styles["Normal"]),
        Spacer(1, 10),
        Paragraph(f"<b>Verdict: {result['status']}</b> &nbsp; "
                  f"<font color='{risk_color.hexval()}'>Overall risk: {result['overall_risk']}</font>",
                  styles["Heading2"]),
        Spacer(1, 10),
    ]
    if result["changes"]:
        rows = [["Field", "Original", "Tampered", "Risk"]]
        for c in result["changes"]:
            rows.append([Paragraph(c["field"], styles["Normal"]),
                         Paragraph(c["original"], styles["Normal"]),
                         Paragraph(c["tampered"], styles["Normal"]),
                         c["risk_level"]])
        t = Table(rows, colWidths=[110, 140, 140, 70])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                               ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(t)
        story.append(Spacer(1, 10))
        for c in result["changes"]:
            story.append(Paragraph(f"- {c['field']}: {c['reason']}", styles["Normal"]))
    else:
        story.append(Paragraph("No meaningful differences found.", styles["Normal"]))
    doc.build(story)
    return out_path