import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from PIL import Image
from src.models.document_parser import IDDocumentViTDetector
from src.models.face_verifier import SiameseFaceVerifier
from src.models.forgery_detector import SiameseForgeryNet
from src.inference.engine import MultimodalVerificationEngine
from src.inference.realtime_vision import compute_ela_forgery, parse_identity_fields

def test_kyc_verification_engine():
    layout_model = IDDocumentViTDetector(num_classes=4, embed_dim=128)
    face_model = SiameseFaceVerifier(embedding_dim=64)
    forgery_model = SiameseForgeryNet(embedding_dim=64)
    
    config = {
        "face_verifier": {"margin": 0.363},
        "forgery_detector": {"tamper_threshold": 0.5}
    }
    
    engine = MultimodalVerificationEngine(layout_model, face_model, forgery_model, config)
    
    id_img = Image.new("RGB", (600, 400), (255, 255, 255))
    selfie_img = Image.new("RGB", (128, 128), (255, 255, 255))
    
    # Run verify on blank image (no face or text -> rejected, no fake Jane Doe fallback)
    res = engine.verify_identity(id_img, selfie_img)
    
    assert "layout_boxes" in res
    assert "extracted_fields" in res
    assert "forgery_detected" in res
    assert "verification_status" in res
    assert "active_learning_routed" in res
    assert res["extracted_fields"]["name"] == "Not detected"


def test_parse_identity_fields_aadhaar_layout():
    detections = [
        {"text": "Government of India", "score": 0.99, "box_2d": [100, 100, 140, 400], "cx": 250.0, "cy": 120.0},
        {"text": "To", "score": 0.90, "box_2d": [200, 140, 220, 170], "cx": 155.0, "cy": 210.0},
        {"text": "Vishesh Tomar", "score": 0.97, "box_2d": [230, 140, 250, 260], "cx": 200.0, "cy": 240.0},
        {"text": "VTC: Jharoda Kalan,", "score": 0.98, "box_2d": [320, 140, 340, 280], "cx": 210.0, "cy": 330.0},
        {"text": "DOB: 05/09/2006", "score": 0.95, "box_2d": [780, 210, 800, 340], "cx": 275.0, "cy": 790.0},
        {"text": "MALE", "score": 0.94, "box_2d": [810, 210, 830, 280], "cx": 245.0, "cy": 820.0},
        {"text": "7185 2388 6602", "score": 0.99, "box_2d": [880, 200, 900, 360], "cx": 280.0, "cy": 890.0},
    ]
    parsed = parse_identity_fields(detections)
    assert parsed["fields"]["name"] == "Vishesh Tomar"
    assert parsed["fields"]["dob"] == "05/09/2006"
    assert parsed["fields"]["id_number"] == "7185 2388 6602"
    assert parsed["fields"]["gender"] == "MALE"
    assert parsed["fields"]["document_type"] == "Aadhaar Card"


def test_ela_forgery_check():
    clean_img = Image.new("RGB", (256, 256), (240, 240, 240))
    res = compute_ela_forgery(clean_img)
    assert res["forgery_detected"] is False
    assert "ela_anomaly_ratio" in res

