from __future__ import annotations

import argparse
import re
from typing import Optional

import numpy as np

from ._deps import require_cv2
from .ocr import OcrConfig, read_plate_text
from .temporal import TemporalConfig, TemporalPlateConfirmer
from .validation import ValidationConfig, extract_valid_plate
from .vision import (
    DetectorConfig,
    WarpConfig,
    choose_largest_rect,
    draw_rect,
    find_plate_candidates,
    warp_plate,
)


def _open_capture(cv2, source: Optional[str], camera_index: int):
    cap = cv2.VideoCapture(source if source is not None else camera_index)
    if not cap.isOpened():
        raise SystemExit("Camera/video source could not be opened.")
    return cap


def _common_detector_args(p: argparse.ArgumentParser):
    p.add_argument("--min-area", type=float, default=600.0)
    p.add_argument("--ar-min", type=float, default=2.0)
    p.add_argument("--ar-max", type=float, default=8.0)
    p.add_argument("--canny1", type=int, default=100)
    p.add_argument("--canny2", type=int, default=200)


def _common_source_args(p: argparse.ArgumentParser):
    p.add_argument("--source", type=str, default=None, help="Video file path (optional).")
    p.add_argument("--camera-index", type=int, default=0, help="Default: 0.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="car-plate", description="Number plate extraction pipeline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("camera", help="Validate camera feed.")
    _common_source_args(p)

    p = sub.add_parser("detect", help="Step 1: plate detection.")
    _common_source_args(p)
    _common_detector_args(p)

    p = sub.add_parser("align", help="Step 2: plate alignment (perspective warp).")
    _common_source_args(p)
    _common_detector_args(p)
    p.add_argument("--width", type=int, default=450)
    p.add_argument("--height", type=int, default=140)

    p = sub.add_parser("ocr", help="Step 3: OCR on the aligned plate.")
    _common_source_args(p)
    _common_detector_args(p)
    p.add_argument("--width", type=int, default=450)
    p.add_argument("--height", type=int, default=140)
    p.add_argument("--tesseract-cmd", type=str, default=None)

    p = sub.add_parser("validate", help="OCR + regex validation.")
    _common_source_args(p)
    _common_detector_args(p)
    p.add_argument("--width", type=int, default=450)
    p.add_argument("--height", type=int, default=140)
    p.add_argument("--tesseract-cmd", type=str, default=None)
    p.add_argument("--pattern", type=str, default=r"[A-Z]{3}[0-9]{3}[A-Z]")

    p = sub.add_parser("temporal", help="Validation + temporal confirmation + CSV logging.")
    _common_source_args(p)
    _common_detector_args(p)
    p.add_argument("--width", type=int, default=450)
    p.add_argument("--height", type=int, default=140)
    p.add_argument("--tesseract-cmd", type=str, default=None)
    p.add_argument("--pattern", type=str, default=r"[A-Z]{3}[0-9]{3}[A-Z]")
    p.add_argument("--buffer-size", type=int, default=5)
    p.add_argument("--cooldown", type=int, default=10)
    p.add_argument("--csv", type=str, default="plates_log.csv")

    return parser


def _detector_config_from_args(args) -> DetectorConfig:
    return DetectorConfig(
        min_area=args.min_area,
        ar_min=args.ar_min,
        ar_max=args.ar_max,
        canny1=args.canny1,
        canny2=args.canny2,
    )


def _warp_config_from_args(args) -> WarpConfig:
    return WarpConfig(width=args.width, height=args.height)


def run_camera(args) -> int:
    cv2 = require_cv2()
    cap = _open_capture(cv2, args.source, args.camera_index)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("Camera Test", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return 0


def run_detect(args) -> int:
    cv2 = require_cv2()
    cap = _open_capture(cv2, args.source, args.camera_index)
    detector_cfg = _detector_config_from_args(args)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vis = frame.copy()
        candidates = find_plate_candidates(frame, detector_cfg)

        msg = "Searching for plate..."
        color = (0, 200, 255)
        if candidates:
            msg = "Plate detected"
            color = (0, 255, 0)
            for rect in candidates:
                draw_rect(vis, rect, color=(0, 255, 0))

        cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(vis, "Press q to quit", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Plate Detection", vis)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


def run_align(args) -> int:
    cv2 = require_cv2()
    cap = _open_capture(cv2, args.source, args.camera_index)
    detector_cfg = _detector_config_from_args(args)
    warp_cfg = _warp_config_from_args(args)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vis = frame.copy()
        candidates = find_plate_candidates(frame, detector_cfg)
        rect = choose_largest_rect(candidates)

        plate_img = None
        msg = "Detecting plate..."
        color = (0, 200, 255)
        if rect is not None:
            box = draw_rect(vis, rect, color=(255, 0, 0))
            for (x, y) in box:
                cv2.circle(vis, (int(x), int(y)), 5, (0, 0, 255), -1)
            plate_img = warp_plate(frame, rect, warp_cfg)
            msg = "Plate aligned"
            color = (0, 255, 0)

        cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(vis, "Press q to quit", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Alignment Test", vis)
        if plate_img is not None:
            cv2.imshow("Aligned Plate", plate_img)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


def run_ocr(args) -> int:
    cv2 = require_cv2()
    cap = _open_capture(cv2, args.source, args.camera_index)
    detector_cfg = _detector_config_from_args(args)
    warp_cfg = _warp_config_from_args(args)
    ocr_cfg = OcrConfig(tesseract_cmd=args.tesseract_cmd)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        vis = frame.copy()
        candidates = find_plate_candidates(frame, detector_cfg)
        rect = choose_largest_rect(candidates)

        msg = "Searching for plate..."
        color = (0, 200, 255)
        plate_img = None
        thresh = None

        if rect is not None:
            box = draw_rect(vis, rect, color=(0, 255, 0))
            plate_img = warp_plate(frame, rect, warp_cfg)
            plate_text, thresh = read_plate_text(plate_img, ocr_cfg)
            msg = "OCR running"
            color = (0, 255, 0)

            if plate_text:
                x = int(np.max(box[:, 0]))
                y = int(np.max(box[:, 1])) + 25
                x = min(x, vis.shape[1] - 200)
                y = min(y, vis.shape[0] - 10)
                cv2.putText(vis, plate_text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(vis, "Press q to quit", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("OCR Test", vis)
        if plate_img is not None:
            cv2.imshow("Aligned Plate", plate_img)
        if thresh is not None:
            cv2.imshow("Thresholded Plate", thresh)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


def run_validate(args) -> int:
    cv2 = require_cv2()
    cap = _open_capture(cv2, args.source, args.camera_index)
    detector_cfg = _detector_config_from_args(args)
    warp_cfg = _warp_config_from_args(args)
    ocr_cfg = OcrConfig(tesseract_cmd=args.tesseract_cmd)
    validation_cfg = ValidationConfig(pattern=re.compile(args.pattern))

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        vis = frame.copy()
        candidates = find_plate_candidates(frame, detector_cfg)
        rect = choose_largest_rect(candidates)

        msg = "Searching for plate..."
        color = (0, 200, 255)
        plate_img = None
        thresh = None

        if rect is not None:
            box = draw_rect(vis, rect, color=(0, 255, 0))
            plate_img = warp_plate(frame, rect, warp_cfg)
            raw_text, thresh = read_plate_text(plate_img, ocr_cfg)
            valid_plate = extract_valid_plate(raw_text, validation_cfg)
            msg = "Validating OCR"
            color = (0, 255, 0)

            x = int(np.max(box[:, 0])) - 300
            y = int(np.max(box[:, 1])) + 25
            x = min(x, vis.shape[1] - 200)
            y = min(y, vis.shape[0] - 10)
            if valid_plate:
                cv2.putText(
                    vis,
                    f"VALID: {valid_plate}",
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            elif raw_text:
                cv2.putText(
                    vis,
                    f"INVALID: {raw_text}",
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 165, 255),
                    2,
                )

        cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(vis, "Press q to quit", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Validation Stage", vis)
        if plate_img is not None:
            cv2.imshow("Aligned Plate", plate_img)
        if thresh is not None:
            cv2.imshow("Thresholded Plate", thresh)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


def run_temporal(args) -> int:
    cv2 = require_cv2()
    cap = _open_capture(cv2, args.source, args.camera_index)
    detector_cfg = _detector_config_from_args(args)
    warp_cfg = _warp_config_from_args(args)
    ocr_cfg = OcrConfig(tesseract_cmd=args.tesseract_cmd)
    validation_cfg = ValidationConfig(pattern=re.compile(args.pattern))

    confirmer = TemporalPlateConfirmer(
        TemporalConfig(
            buffer_size=args.buffer_size,
            cooldown_seconds=args.cooldown,
            csv_path=args.csv,
        )
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        vis = frame.copy()
        candidates = find_plate_candidates(frame, detector_cfg)
        rect = choose_largest_rect(candidates)

        if rect is not None:
            box = draw_rect(vis, rect, color=(0, 255, 0))
            plate_img = warp_plate(frame, rect, warp_cfg)
            raw_text, _ = read_plate_text(plate_img, ocr_cfg)
            valid_plate = extract_valid_plate(raw_text, validation_cfg)

            confirmed, saved = confirmer.update(valid_plate)
            if confirmed:
                x = int(np.max(box[:, 0])) - 300
                y = int(np.max(box[:, 1])) + 25
                cv2.putText(
                    vis,
                    f"CONFIRMED: {confirmed}",
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                if saved:
                    print(f"[SAVED] {confirmed}")

        cv2.imshow("Temporal Validation", vis)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "camera":
        return run_camera(args)
    if args.cmd == "detect":
        return run_detect(args)
    if args.cmd == "align":
        return run_align(args)
    if args.cmd == "ocr":
        return run_ocr(args)
    if args.cmd == "validate":
        return run_validate(args)
    if args.cmd == "temporal":
        return run_temporal(args)

    raise SystemExit(f"Unknown command: {args.cmd}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

