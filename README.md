# Aadhaar OCR - DOB filling

Reads Aadhaar card images, gets name / DOB / address using OpenCV + Tesseract,
matches them with the people in `data/people.csv` and fills the missing DOB.

## Setup

```
brew install tesseract
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

1. Put the person data in `data/people.csv` (columns: name, phone, address, dob)
2. Put the Aadhaar images in `data/aadhaar_images/`
3. Run

```
python main.py
```

Result is saved in `output/people_with_dob.csv`.

## Status column

- `matched` - score >= 0.80, DOB filled
- `check manually` - score between 0.60 and 0.80, DOB filled but needs checking
- `not found` - no card matched
