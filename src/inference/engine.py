import os
import re
import tempfile
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps

from src.inference.realtime_vision import (
    compute_ela_forgery,
    detect_and_match_faces,
    enhance_document_image,
    parse_identity_fields,
    run_ocr,
)
from src.inference.uncertainty import UncertaintyEstimator
from src.models.continual_learner import ContinualLearnerManager
from src.models.document_parser import IDDocumentViTDetector
from src.models.face_verifier import SiameseFaceVerifier
from src.models.forgery_detector import SiameseForgeryNet


class MultimodalVerificationEngine:
    """
    Orchestrates the real-time multimodal KYC verification pipeline:
    1. Detects and aligns faces on both ID card and live selfie (YuNet + SFace).
    2. Runs real-time PP-OCR (RapidOCR) with spatial field extraction.
    3. Performs forensic Error Level Analysis (ELA) + EXIF metadata forgery checks.
    4. Triggers real-time contrast/upscale self-healing when OCR confidence is low or fields are missed.
    """

    def __init__(
        self,
        layout_model: IDDocumentViTDetector,
        face_model: SiameseFaceVerifier,
        forgery_model: SiameseForgeryNet,
        config: Dict[str, Any],
    ):
        self.layout_model = layout_model
        self.face_model = face_model
        self.forgery_model = forgery_model
        self.config = config

        self.uncertainty_estimator = UncertaintyEstimator()
        self.continual_manager = ContinualLearnerManager(face_model)

        self.entropy_threshold = 0.60
        self.face_margin = config["face_verifier"]["margin"]
        self._ocr_reader = None

    def _enhance_resolution(self, image: Image.Image, box_2d: List[int]) -> Image.Image:
        """Visual Fallback: Crops text field region, enhances contrast and sharpness."""
        width, height = image.size
        ymin, xmin, ymax, xmax = box_2d
        py_min, px_min = int((ymin / 1000) * height), int((xmin / 1000) * width)
        py_max, px_max = int((ymax / 1000) * height), int((xmax / 1000) * width)

        x1, x2 = min(px_min, px_max), max(px_min, px_max)
        y1, y2 = min(py_min, py_max), max(py_min, py_max)
        if x1 == x2:
            x2 += 1
        if y1 == y2:
            y2 += 1

        crop = image.crop((x1, y1, x2, y2))
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
        return ImageEnhance.Contrast(crop).enhance(1.8)

    def run_agent_cross_validation(self, name_text: str, dob_text: str) -> Dict[str, Any]:
        """Cross-validates extracted DOB & Name schema constraints across date formats."""
        logs = []
        is_valid = True

        if not name_text or name_text == "Not detected":
            is_valid = False
            logs.append("Candidate name could not be extracted cleanly.")

        if dob_text and dob_text != "Not detected":
            year_match = re.search(r"\b(19\d{2}|20\d{2})\b", dob_text)
            if year_match:
                birth_year = int(year_match.group(1))
                age = 2026 - birth_year
                if age < 18 or age > 120:
                    is_valid = False
                    logs.append(f"Age check notice: extracted DOB year {birth_year} translates to age {age}")
            else:
                is_valid = False
                logs.append(f"Unrecognized DOB year format: {dob_text}")
        else:
            is_valid = False
            logs.append("DOB not detected on document.")

        return {
            "valid_format": is_valid,
            "debate_logs": "; ".join(logs) if logs else "All document schema constraints satisfied.",
        }

    def verify_identity(self, id_image: Image.Image, selfie_image: Image.Image) -> Dict[str, Any]:
        """Runs real-time face verification, OCR field extraction, ELA forgery scan, and self-healing."""
        id_img = ImageOps.exif_transpose(id_image).convert("RGB")
        selfie_img = ImageOps.exif_transpose(selfie_image).convert("RGB")

        result: Dict[str, Any] = {
            "layout_boxes": [],
            "extracted_fields": {},
            "forgery_detected": False,
            "forgery_details": "Authentic Template",
            "face_match_score": 0.0,
            "ocr_confidence": 0.0,
            "id_face_detected": False,
            "selfie_face_detected": False,
            "verification_status": "REJECTED",
            "self_healing_applied": False,
            "active_learning_routed": False,
        }

        # 1. Real-Time Biometric Face Detection & SFace Matching
        face_res = detect_and_match_faces(id_img, selfie_img)
        result["id_face_detected"] = face_res["id_face_detected"]
        result["selfie_face_detected"] = face_res["selfie_face_detected"]

        if face_res["profile_box"] is not None:
            result["layout_boxes"].append(
                {
                    "box_2d": face_res["profile_box"],
                    "label": "Profile_Photo",
                    "confidence": face_res["profile_confidence"],
                }
            )

        cosine_sim = float(face_res["face_match_score"])
        result["face_match_score"] = cosine_sim

        # 2. Real-Time Forensic ELA & Metadata Forgery Scan
        ela_res = compute_ela_forgery(id_img)
        result["forgery_detected"] = ela_res["forgery_detected"]
        result["forgery_details"] = ela_res["details"]

        # 3. Verification Status & Active Learning Boundary Check
        if face_res["sface_used"]:
            # OpenCV SFace official cosine threshold is 0.363; allow config override if lower
            effective_threshold = min(self.face_margin, 0.363) if self.face_margin >= 0.5 else self.face_margin
            sim_tensor = torch.tensor([cosine_sim])
            is_boundary = self.continual_manager.select_active_learning_samples(
                sim_tensor, margin=effective_threshold
            )
            if is_boundary.item():
                result["active_learning_routed"] = True

            if cosine_sim >= effective_threshold and not result["forgery_detected"]:
                result["verification_status"] = "VERIFIED"
            else:
                result["verification_status"] = "REJECTED"
        else:
            result["verification_status"] = "REJECTED"

        # 4. Real-Time OCR & Self-Healing Field Extraction
        try:
            ocr_out = run_ocr(id_img)
        except Exception as e:
            print(f"[OCR] Primary RapidOCR pass failed: {e}")
            ocr_out = {"detections": [], "avg_confidence": 0.0, "raw_text": ""}

        parsed = parse_identity_fields(ocr_out["detections"])
        fields = parsed["fields"]
        field_boxes = parsed["field_boxes"]
        avg_conf = ocr_out["avg_confidence"]

        # Count detected core fields (name, dob, id_number)
        def _count_found(f: Dict[str, str]) -> int:
            return sum(1 for k in ("name", "dob", "id_number") if f.get(k, "Not detected") != "Not detected")

        found_count = _count_found(fields)
        healing_notes: List[str] = []

        # Trigger real self-healing if any key field was missed or OCR confidence < 0.85
        if found_count < 3 or (ocr_out["detections"] and avg_conf < 0.85):
            result["self_healing_applied"] = True
            try:
                enhanced_img = enhance_document_image(id_img)
                enh_ocr = run_ocr(enhanced_img)
                enh_parsed = parse_identity_fields(enh_ocr["detections"])
                enh_found = _count_found(enh_parsed["fields"])
                if enh_found > found_count or (
                    enh_found == found_count and enh_ocr["avg_confidence"] > avg_conf
                ):
                    fields = enh_parsed["fields"]
                    field_boxes = enh_parsed["field_boxes"]
                    avg_conf = enh_ocr["avg_confidence"]
                    ocr_out = enh_ocr
                    healing_notes.append(
                        f"CLAHE + upscale self-healing recovered {enh_found}/3 fields (conf {avg_conf*100:.1f}%)."
                    )
                else:
                    healing_notes.append(
                        f"Checked CLAHE + upscale enhancement; primary scan retained (conf {avg_conf*100:.1f}%)."
                    )
            except Exception as e:
                healing_notes.append(f"Self-healing skipped ({e}).")

        # Save raw OCR diagnostic file to writable temp dir safely
        try:
            debug_path = os.path.join(tempfile.gettempdir(), "ocr_raw_output.txt")
            with open(debug_path, "w", encoding="utf-8") as f:
                f.write(ocr_out.get("raw_text", ""))
        except OSError:
            pass

        result["ocr_confidence"] = round(avg_conf, 4)
        result["layout_boxes"].extend(field_boxes)

        # Cross-validate extracted schema and record real diagnostics
        validation_res = self.run_agent_cross_validation(fields["name"], fields["dob"])
        if not face_res["id_face_detected"]:
            healing_notes.append("No face detected on ID card image.")
        elif not face_res["selfie_face_detected"]:
            healing_notes.append("No face detected in webcam/selfie image.")
        elif face_res["sface_used"]:
            healing_notes.append(f"SFace biometric cosine={cosine_sim:.4f}.")

        fields["validation_notes"] = (
            " ".join(healing_notes) if healing_notes else validation_res["debate_logs"]
        )
        result["extracted_fields"] = fields
        return result
