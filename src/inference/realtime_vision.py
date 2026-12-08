import io
import os
import re
import tempfile
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

_RAPIDOCR_INSTANCE = None
_SFACE_URL = (
    "https://huggingface.co/opencv/face_recognition_sface/"
    "resolve/main/face_recognition_sface_2021dec.onnx"
)
_YUNET_URL = (
    "https://huggingface.co/opencv/face_detection_yunet/"
    "resolve/main/face_detection_yunet_2023mar.onnx"
)

_IGNORED_NAME_KEYWORDS = {
    "license", "driver", "licence", "card", "identity", "united", "states",
    "usa", "dob", "sex", "class", "under", "donor", "organ", "state", "of",
    "temporary", "expired", "expiry", "expiration", "issue", "issued", "date",
    "restrict", "endorse", "address", "signature", "official", "government",
    "india", "republic", "unique", "identification", "authority", "enrollment",
    "enrolment", "vtc", "c/o", "s/o", "d/o", "w/o", "h.no", "hno", "pin",
    "mobile", "vid", "aadhaar", "aadhar", "information", "help", "email",
    "income", "tax", "department", "permanent", "account", "father", "mother",
    "husband", "gender", "male", "female", "transgender", "proof", "citizenship",
    "birth", "year", "passport", "election", "commission", "voter", "republic",
    "verification", "portal", "profile", "nptel", "certificate", "details",
    "authentic", "valid", "republic of india", "government of india",
    "unique identification authority", "not of citizenship", "mera aadhaar",
    "meri pehchan", "your aadhaar", "download", "maadhaar", "scanning",
}

_ADDRESS_MARKERS = (
    "c/o", "s/o", "d/o", "w/o", "h.no", "hno", "vtc", "po:", "dist",
    "sub district", "state:", "pin", "mobile", "enclave", "colony", "nagar",
    "road", "street", "sector", "village", "tehsil", "taluka", "block",
)


def get_rapidocr_engine():
    """Lazily initialize and cache the RapidOCR ONNX engine."""
    global _RAPIDOCR_INSTANCE
    if _RAPIDOCR_INSTANCE is None:
        from rapidocr import RapidOCR
        _RAPIDOCR_INSTANCE = RapidOCR()
    return _RAPIDOCR_INSTANCE


def _weights_dir() -> str:
    """Return a writable directory for ONNX weights."""
    bundled = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "models", "weights")
    )
    if os.environ.get("VERCEL"):
        d = os.path.join(tempfile.gettempdir(), "opencv_face")
    else:
        d = bundled if os.access(os.path.dirname(bundled), os.W_OK) else os.path.join(tempfile.gettempdir(), "opencv_face")
    os.makedirs(d, exist_ok=True)
    return d


def ensure_face_models() -> Tuple[Optional[str], Optional[str]]:
    """Locate or download YuNet face detector and SFace recognizer ONNX weights."""
    bundled_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "models", "weights")
    )
    temp_dir = os.path.join(tempfile.gettempdir(), "opencv_face")
    os.makedirs(temp_dir, exist_ok=True)

    yunet_bundled = os.path.join(bundled_dir, "face_detection_yunet_2023mar.onnx")
    yunet_path = yunet_bundled if os.path.exists(yunet_bundled) else os.path.join(temp_dir, "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(yunet_path) or os.path.getsize(yunet_path) < 10000:
        try:
            req = urllib.request.Request(_YUNET_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp, open(yunet_path, "wb") as out:
                out.write(resp.read())
        except Exception as e:
            print(f"[FaceModel] Failed to obtain YuNet model: {e}")
            yunet_path = None

    sface_bundled = os.path.join(bundled_dir, "face_recognition_sface_2021dec.onnx")
    sface_temp = os.path.join(temp_dir, "face_recognition_sface_2021dec.onnx")
    sface_path = sface_bundled if os.path.exists(sface_bundled) else sface_temp
    if not os.path.exists(sface_path) or os.path.getsize(sface_path) < 1_000_000:
        try:
            req = urllib.request.Request(_SFACE_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=45) as resp, open(sface_path, "wb") as out:
                out.write(resp.read())
        except Exception as e:
            print(f"[FaceModel] Failed to obtain SFace model: {e}")
            sface_path = None

    return yunet_path, sface_path


def enhance_document_image(image: Image.Image) -> Image.Image:
    """Apply CLAHE contrast enhancement, upscaling (if small), and sharpening for OCR recovery."""
    img_rgb = ImageOps.exif_transpose(image).convert("RGB")
    if img_rgb.width < 1000:
        scale = min(2.0, 1200.0 / max(1, img_rgb.width))
        img_rgb = img_rgb.resize(
            (int(img_rgb.width * scale), int(img_rgb.height * scale)),
            Image.Resampling.LANCZOS,
        )

    bgr = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(l_chan)
    enhanced_bgr = cv2.cvtColor(cv2.merge((cl, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    pil_out = Image.fromarray(enhanced_rgb)
    return ImageEnhance.Sharpness(pil_out).enhance(1.5)


def run_ocr(image: Image.Image) -> Dict[str, Any]:
    """Run RapidOCR on a PIL Image and return normalized boxes, scores, and raw text."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    w, h = img.size
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    engine = get_rapidocr_engine()
    res = engine(bgr)

    detections: List[Dict[str, Any]] = []
    if res and res.txts:
        boxes = res.boxes if res.boxes is not None else [None] * len(res.txts)
        scores = res.scores if res.scores is not None else [0.9] * len(res.txts)
        for text, box, score in zip(res.txts, boxes, scores):
            clean = str(text).strip()
            if not clean:
                continue
            if box is not None:
                pts = np.array(box, dtype=np.float32)
                xmin = max(0, min(1000, int((pts[:, 0].min() / max(1, w)) * 1000)))
                ymin = max(0, min(1000, int((pts[:, 1].min() / max(1, h)) * 1000)))
                xmax = max(0, min(1000, int((pts[:, 0].max() / max(1, w)) * 1000)))
                ymax = max(0, min(1000, int((pts[:, 1].max() / max(1, h)) * 1000)))
            else:
                ymin, xmin, ymax, xmax = 0, 0, 0, 0
            detections.append(
                {
                    "text": clean,
                    "score": float(score),
                    "box_2d": [ymin, xmin, ymax, xmax],
                    "cx": (xmin + xmax) / 2.0,
                    "cy": (ymin + ymax) / 2.0,
                }
            )

    # Sort top-to-bottom, left-to-right
    detections.sort(key=lambda d: (round(d["cy"] / 15.0), d["cx"]))
    avg_conf = float(np.mean([d["score"] for d in detections])) if detections else 0.0
    raw_text = "\n".join(d["text"] for d in detections)
    return {
        "detections": detections,
        "avg_confidence": avg_conf,
        "raw_text": raw_text,
    }


def _is_clean_person_name(text: str) -> bool:
    """Check whether text looks like a valid English person name (not an address or header)."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not re.match(r"^[A-Za-z][A-Za-z.\s]{2,38}[A-Za-z]$", clean):
        return False
    lower = clean.lower()
    if any(marker in lower for marker in _ADDRESS_MARKERS):
        return False
    words = [w for w in clean.split() if len(w.strip(".")) >= 2]
    if len(words) < 2 or len(words) > 4:
        return False
    if any(kw in lower for kw in _IGNORED_NAME_KEYWORDS):
        return False
    # Reject all-caps noisy OCR gibberish where every word is tiny or vowel-less
    if all(not re.search(r"[aeiouAEIOU]", w) for w in words):
        return False
    return True


def parse_identity_fields(detections: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract Name, DOB, ID Number, Gender, Document Type, and matched bounding boxes."""
    fields: Dict[str, str] = {
        "name": "Not detected",
        "dob": "Not detected",
        "id_number": "Not detected",
        "gender": "Not detected",
        "document_type": "Identity Document",
    }
    field_boxes: List[Dict[str, Any]] = []

    if not detections:
        return {"fields": fields, "field_boxes": field_boxes}

    full_lower = " ".join(d["text"].lower() for d in detections)

    # 1. Detect Document Type
    if any(k in full_lower for k in ("aadhaar", "aadhar", "uidai", "unique identification", "enrolment")):
        fields["document_type"] = "Aadhaar Card"
    elif any(k in full_lower for k in ("income tax", "permanent account")):
        fields["document_type"] = "PAN Card"
    elif "passport" in full_lower or any(d["text"].startswith("P<") for d in detections):
        fields["document_type"] = "Passport"
    elif any(k in full_lower for k in ("driving", "driver", "transport", "licence", "license")):
        fields["document_type"] = "Driver's License"
    elif "election" in full_lower or "elector" in full_lower:
        fields["document_type"] = "Voter ID"

    # 2. Extract Gender
    for d in detections:
        up = d["text"].upper()
        if "TRANSGENDER" in up:
            fields["gender"] = "TRANSGENDER"
            break
        if re.search(r"\bFEMALE\b", up):
            fields["gender"] = "FEMALE"
            break
        if re.search(r"\bMALE\b", up):
            fields["gender"] = "MALE"
            break

    # 3. Extract DOB (prioritize lines explicitly labeled DOB / Birth / YOB)
    date_regex = re.compile(
        r"\b\d{2}[-/.]\d{2}[-/.]\d{4}\b|"
        r"\b\d{4}[-/.]\d{2}[-/.]\d{2}\b|"
        r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b|"
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
        re.IGNORECASE,
    )
    dob_det = None
    for d in detections:
        low = d["text"].lower()
        if any(lbl in low for lbl in ("dob", "d.o.b", "birth", "yob")):
            m = date_regex.search(d["text"])
            if m:
                fields["dob"] = m.group(0)
                dob_det = d
                break
            ym = re.search(r"\b(19\d{2}|20[0-2]\d)\b", d["text"])
            if ym:
                fields["dob"] = ym.group(0)
                dob_det = d
                break

    if dob_det is None:
        for d in detections:
            low = d["text"].lower()
            if any(skip in low for skip in ("issued", "issue", "valid", "expiry", "exp", "details as on", "generated")):
                continue
            m = date_regex.search(d["text"])
            if m:
                fields["dob"] = m.group(0)
                dob_det = d
                break

    if dob_det is not None:
        field_boxes.append({"box_2d": dob_det["box_2d"], "label": "DOB", "confidence": dob_det["score"]})

    # 4. Extract ID Number
    id_det = None
    # 4a. Aadhaar 12-digit number (ignore VID 16-digit, Enrolment No, and Mobile)
    aadhaar_regex = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b|\b\d{12}\b")
    for d in detections:
        low = d["text"].lower()
        if any(skip in low for skip in ("vid", "enrol", "mobile", "phone", "pin")):
            continue
        m = aadhaar_regex.search(d["text"])
        if m:
            fields["id_number"] = m.group(0)
            id_det = d
            break

    # 4b. PAN card number
    if id_det is None:
        pan_regex = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
        for d in detections:
            m = pan_regex.search(d["text"].upper())
            if m:
                fields["id_number"] = m.group(0)
                id_det = d
                break

    # 4c. Passport / Driver's License / General ID
    if id_det is None:
        gen_regex = re.compile(
            r"\b[A-Z0-9]{3,4}-[A-Z0-9]{2,4}-[A-Z0-9]{4}\b|"
            r"\b[A-Z]{1,3}[-]?\d{6,13}\b|"
            r"\b(?=.*\d)[A-Z0-9-]{8,16}\b"
        )
        for d in detections:
            low = d["text"].lower()
            if any(skip in low for skip in ("vid", "enrol", "mobile", "phone", "pin", "http", "www")):
                continue
            if dob_det and d["text"] == dob_det["text"]:
                continue
            if date_regex.search(d["text"]):
                continue
            m = gen_regex.search(d["text"].upper())
            if m:
                fields["id_number"] = m.group(0)
                id_det = d
                break

    if id_det is not None:
        field_boxes.append({"box_2d": id_det["box_2d"], "label": "ID_Number", "confidence": id_det["score"]})
        if fields["document_type"] == "Identity Document" and "government of india" in full_lower and re.match(r"^\d{4}\s\d{4}\s\d{4}$", fields["id_number"]):
            fields["document_type"] = "Aadhaar Card"

    # 5. Extract Name
    name_det = None

    # 5a. Aadhaar / Letter "To" anchor (look spatially below & same column)
    for d in detections:
        if d["text"].lower().strip() == "to":
            nearby = [
                cand for cand in detections
                if 0 < (cand["cy"] - d["cy"]) < 120
                and abs(cand["cx"] - d["cx"]) < 300
                and _is_clean_person_name(cand["text"])
            ]
            if nearby:
                nearby.sort(key=lambda c: c["cy"])
                name_det = nearby[0]
                break

    # 5b. DOB spatial anchor (clean alphabetic line just above DOB)
    if name_det is None and dob_det is not None:
        above_dob = [
            cand for cand in detections
            if 0 < (dob_det["cy"] - cand["cy"]) < 100
            and abs(cand["cx"] - dob_det["cx"]) < 250
            and _is_clean_person_name(cand["text"])
        ]
        if above_dob:
            above_dob.sort(key=lambda c: dob_det["cy"] - c["cy"])
            name_det = above_dob[0]

    # 5c. Explicit "Name:" label
    if name_det is None:
        for d in detections:
            m = re.match(r"^(?:full\s+)?name\s*[:\-]\s*(.+)$", d["text"], re.IGNORECASE)
            if m and _is_clean_person_name(m.group(1)):
                fields["name"] = re.sub(r"\s+", " ", m.group(1)).strip()
                name_det = d
                break
            if re.match(r"^(?:name|surname|given\s+names?)\s*[:\-]?$", d["text"], re.IGNORECASE):
                nearby = [
                    cand for cand in detections
                    if (0 < cand["cy"] - d["cy"] < 80 or (abs(cand["cy"] - d["cy"]) < 20 and cand["cx"] > d["cx"]))
                    and _is_clean_person_name(cand["text"])
                ]
                if nearby:
                    name_det = nearby[0]
                    break

    # 5d. Passport MRZ line: P<INDLAST<<FIRST<MIDDLE
    if name_det is None:
        for d in detections:
            if d["text"].startswith("P<") and "<<" in d["text"]:
                parts = d["text"][5:].split("<<", 1)
                if len(parts) == 2:
                    surname = parts[0].replace("<", " ").strip()
                    given = parts[1].replace("<", " ").strip()
                    full = f"{given} {surname}".strip()
                    if len(full.split()) >= 2:
                        fields["name"] = full.title()
                        name_det = d
                        break

    # 5e. General high-confidence clean person name candidate
    if name_det is None and fields["name"] == "Not detected":
        candidates = [d for d in detections if d["score"] >= 0.70 and _is_clean_person_name(d["text"])]
        if candidates:
            name_det = max(candidates, key=lambda c: c["score"])

    if name_det is not None:
        if fields["name"] == "Not detected":
            fields["name"] = re.sub(r"\s+", " ", name_det["text"]).strip()
        field_boxes.append({"box_2d": name_det["box_2d"], "label": "Name", "confidence": name_det["score"]})

    return {"fields": fields, "field_boxes": field_boxes}


def _detect_faces_yunet(bgr: np.ndarray, detector_path: str, score_thresh: float = 0.45) -> Optional[np.ndarray]:
    """Run YuNet face detection, scaling down huge images if needed and returning boxes in original coords."""
    h, w = bgr.shape[:2]
    max_dim = max(h, w)
    scale = 1.0
    proc = bgr
    if max_dim > 1600:
        scale = 1600.0 / max_dim
        proc = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    ph, pw = proc.shape[:2]
    det = cv2.FaceDetectorYN.create(detector_path, "", (pw, ph), score_thresh, 0.3, 5000)
    _, faces = det.detect(proc)
    if faces is None or len(faces) == 0:
        return None
    if scale != 1.0:
        faces = faces.copy()
        faces[:, :14] /= scale
    return faces


def detect_and_match_faces(id_image: Image.Image, selfie_image: Image.Image) -> Dict[str, Any]:
    """
    Detect faces on both the ID card and live selfie with YuNet, align/crop them,
    and compute real 128-d SFace cosine biometric similarity.
    """
    id_pil = ImageOps.exif_transpose(id_image).convert("RGB")
    selfie_pil = ImageOps.exif_transpose(selfie_image).convert("RGB")
    id_bgr = cv2.cvtColor(np.array(id_pil), cv2.COLOR_RGB2BGR)
    selfie_bgr = cv2.cvtColor(np.array(selfie_pil), cv2.COLOR_RGB2BGR)
    ih, iw = id_bgr.shape[:2]

    yunet_path, sface_path = ensure_face_models()
    out: Dict[str, Any] = {
        "id_face_detected": False,
        "selfie_face_detected": False,
        "profile_box": None,
        "profile_confidence": 0.0,
        "face_match_score": 0.0,
        "sface_used": False,
        "id_face_crop": None,
    }
    if not yunet_path:
        return out

    # Detect ID face (try 0.45, then 0.30, then CLAHE enhanced)
    id_faces = _detect_faces_yunet(id_bgr, yunet_path, 0.45)
    if id_faces is None:
        id_faces = _detect_faces_yunet(id_bgr, yunet_path, 0.30)
    if id_faces is None:
        enh_id = cv2.cvtColor(np.array(enhance_document_image(id_pil)), cv2.COLOR_RGB2BGR)
        id_faces = _detect_faces_yunet(enh_id, yunet_path, 0.30)
        if id_faces is not None:
            # Map coords back to id_bgr dimensions
            eh, ew = enh_id.shape[:2]
            if ew != iw or eh != ih:
                id_faces[:, 0:14:2] *= (iw / max(1, ew))
                id_faces[:, 1:14:2] *= (ih / max(1, eh))

    if id_faces is not None and len(id_faces) > 0:
        # Pick highest confidence face on ID card
        id_faces = sorted(id_faces, key=lambda f: float(f[14]), reverse=True)
        best_id = id_faces[0]
        x, y, fw, fh = [float(v) for v in best_id[:4]]
        ymin = max(0, min(1000, int((y / max(1, ih)) * 1000)))
        xmin = max(0, min(1000, int((x / max(1, iw)) * 1000)))
        ymax = max(0, min(1000, int(((y + fh) / max(1, ih)) * 1000)))
        xmax = max(0, min(1000, int(((x + fw) / max(1, iw)) * 1000)))
        out["id_face_detected"] = True
        out["profile_box"] = [ymin, xmin, ymax, xmax]
        out["profile_confidence"] = float(best_id[14])

        # Save padded RGB crop for explainability visualization
        pad_x, pad_y = int(fw * 0.15), int(fh * 0.15)
        cx1 = max(0, int(x) - pad_x)
        cy1 = max(0, int(y) - pad_y)
        cx2 = min(iw, int(x + fw) + pad_x)
        cy2 = min(ih, int(y + fh) + pad_y)
        if cx2 > cx1 and cy2 > cy1:
            out["id_face_crop"] = id_pil.crop((cx1, cy1, cx2, cy2))
    else:
        best_id = None

    # Detect Selfie face
    selfie_faces = _detect_faces_yunet(selfie_bgr, yunet_path, 0.45)
    if selfie_faces is None:
        selfie_faces = _detect_faces_yunet(selfie_bgr, yunet_path, 0.25)
    if selfie_faces is not None and len(selfie_faces) > 0:
        # Pick largest face in selfie frame
        selfie_faces = sorted(selfie_faces, key=lambda f: float(f[2] * f[3]), reverse=True)
        best_selfie = selfie_faces[0]
        out["selfie_face_detected"] = True
    else:
        best_selfie = None

    # Compute SFace aligned biometric cosine similarity
    if best_id is not None and best_selfie is not None and sface_path:
        try:
            recognizer = cv2.FaceRecognizerSF.create(sface_path, "")
            aligned_id = recognizer.alignCrop(id_bgr, best_id)
            aligned_selfie = recognizer.alignCrop(selfie_bgr, best_selfie)
            feat_id = recognizer.feature(aligned_id)
            feat_selfie = recognizer.feature(aligned_selfie)
            score = float(recognizer.match(feat_id, feat_selfie, cv2.FACE_RECOGNIZER_SF_FR_COSINE))
            out["face_match_score"] = max(-1.0, min(1.0, score))
            out["sface_used"] = True
        except Exception as e:
            print(f"[FaceRecognizer] SFace match failed: {e}")

    return out


def compute_ela_forgery(id_image: Image.Image) -> Dict[str, Any]:
    """
    Real forensic Error Level Analysis (ELA) + metadata software check.
    Detects localized splicing/pasting anomalies via JPEG compression residual variance.
    """
    img = ImageOps.exif_transpose(id_image).convert("RGB")

    # 1. Check EXIF / PNG metadata for image-editing tools
    suspicious_editors = ("photoshop", "gimp", "picsart", "snapseed", "canva", "pixlr")
    software = str(img.info.get("software") or img.info.get("Software") or "").lower()
    editor_flagged = any(ed in software for ed in suspicious_editors)

    # 2. Compute ELA residual across 32x32 grid blocks
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    diff = np.abs(np.array(img, dtype=np.float32) - np.array(recompressed, dtype=np.float32))
    ela_gray = np.mean(diff, axis=2)

    h, w = ela_gray.shape
    block = 32
    bh, bw = max(1, h // block), max(1, w // block)
    block_means = []
    for r in range(bh):
        for c in range(bw):
            patch = ela_gray[r * block:(r + 1) * block, c * block:(c + 1) * block]
            block_means.append(float(np.mean(patch)))

    if block_means:
        median_err = float(np.median(block_means))
        p99_err = float(np.percentile(block_means, 99))
        anomaly_ratio = (p99_err - median_err) / (median_err + 1.5)
    else:
        anomaly_ratio = 0.0

    # High localized spike compared to document baseline indicates potential tampering
    tampered = editor_flagged or anomaly_ratio > 6.5
    return {
        "forgery_detected": bool(tampered),
        "ela_anomaly_ratio": round(anomaly_ratio, 3),
        "editor_metadata_flagged": editor_flagged,
        "details": (
            f"Editing software tag detected ({software})" if editor_flagged
            else f"ELA residual ratio {anomaly_ratio:.2f} (Authentic)" if not tampered
            else f"ELA localized splice anomaly ratio {anomaly_ratio:.2f}"
        ),
    }
