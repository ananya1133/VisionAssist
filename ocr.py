"""
ocr.py — Tesseract OCR module with enhanced preprocessing for camera input.
"""

import cv2

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
    import sys
    if sys.platform == "win32":
        pytesseract.pytesseract.tesseract_cmd = (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        )
except ImportError:
    TESSERACT_AVAILABLE = False
    print("[OCR] pytesseract not installed. OCR feature disabled.")


def read_text_from_frame(frame) -> str:
    if not TESSERACT_AVAILABLE:
        return "OCR not available. Install pytesseract and Tesseract-OCR."

    try:
        # Upscale small frames for better OCR accuracy
        h, w = frame.shape[:2]
        if w < 640:
            scale = 640 / w
            frame = cv2.resize(frame, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Denoise
        gray = cv2.bilateralFilter(gray, 9, 75, 75)

        # Adaptive threshold (handles uneven lighting from camera)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 10
        )

        # Slight morphological close to connect broken characters
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        # OCR with multiple page segmentation attempts
        configs = [
            "--psm 6 --oem 3",   # uniform block of text
            "--psm 3 --oem 3",   # fully automatic
        ]

        best_text = ""
        for cfg in configs:
            text = pytesseract.image_to_string(thresh, config=cfg).strip()
            # Filter out junk — keep only lines with 3+ alphanumeric chars
            clean_lines = []
            for line in text.split("\n"):
                alpha_count = sum(1 for c in line if c.isalnum())
                if alpha_count >= 3:
                    clean_lines.append(line.strip())
            result = " ".join(clean_lines)
            if len(result) > len(best_text):
                best_text = result

        return best_text if best_text else "No readable text found."

    except Exception as e:
        return f"OCR failed: {e}"


def get_ocr_status() -> str:
    if TESSERACT_AVAILABLE:
        return "Tesseract OCR ready."
    return "OCR disabled (pytesseract not installed)."
