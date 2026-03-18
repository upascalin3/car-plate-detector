from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from ._deps import require_cv2, require_pytesseract


@dataclass(frozen=True)
class OcrConfig:
    psm: int = 8
    oem: int = 3
    whitelist: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    tesseract_cmd: Optional[str] = None


def preprocess_plate_for_ocr(plate_img):
    cv2 = require_cv2()
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return thresh


def read_plate_text(plate_img, config: OcrConfig = OcrConfig()) -> Tuple[str, object]:
    pytesseract = require_pytesseract()

    if config.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd

    thresh = preprocess_plate_for_ocr(plate_img)
    tesseract_config = (
        f"--psm {config.psm} --oem {config.oem} -c "
        f"tessedit_char_whitelist={config.whitelist}"
    )
    text = pytesseract.image_to_string(thresh, config=tesseract_config)
    cleaned = text.strip().replace("  ", "")
    return cleaned, thresh

