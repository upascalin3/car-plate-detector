# Car Number Plate Extraction (Three Steps)

Implements the pipeline from **“Car Number Plate Extraction in Three Steps”**:

1. Plate detection (contours + aspect ratio filtering)
2. Plate alignment (perspective warp)
3. OCR (Tesseract via `pytesseract`)

Optional post-OCR stages:
- Regex validation
- Temporal confirmation + CSV logging

## Setup

Python dependencies:
- `opencv-python`
- `numpy`
- `pytesseract`

System dependency:
- Tesseract binary (`tesseract` must be installed and on `PATH`)

## Run

Use the CLI:

```bash
python3 -m car_plate.cli camera
python3 -m car_plate.cli detect
python3 -m car_plate.cli align
python3 -m car_plate.cli ocr
python3 -m car_plate.cli validate
python3 -m car_plate.cli temporal --csv plates_log.csv
```

Quit any live window with `q`.

If Tesseract is not on `PATH`, pass:

```bash
python3 -m car_plate.cli ocr --tesseract-cmd /usr/bin/tesseract
```

