from __future__ import annotations


def require_cv2():
    try:
        import cv2  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependency: cv2 (OpenCV). Install with: pip install opencv-python"
        ) from exc
    return cv2


def require_pytesseract():
    try:
        import pytesseract  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependency: pytesseract. Install with: pip install pytesseract "
            "(and ensure the 'tesseract' binary is installed)."
        ) from exc
    return pytesseract

