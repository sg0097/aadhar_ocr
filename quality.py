import os
import sys
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

IMAGES_FOLDER = "data/aadhaar_images"
REPORT_CSV = "reports/quality_report.csv"
REPORT_JSON = "reports/quality_report.json"

# starting values, change them after checking our own test photos
MIN_WIDTH = 1000
MIN_HEIGHT = 600
MIN_BLUR = 100          # laplacian variance below this = blurry
MIN_BRIGHTNESS = 60     # mean pixel value below this = too dark
MAX_BRIGHTNESS = 200    # above this = overexposed
MIN_CONTRAST = 40       # std deviation of pixels below this = low contrast


def load_image(path):
    # returns (image, exif_orientation) or (None, None) if file is broken
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception:
        return None, None

    # verify() closes the file so open it again
    img = Image.open(path)
    orientation = img.getexif().get(274, 1)  # 274 is the exif orientation tag
    if orientation not in range(1, 9):
        orientation = 1  # some png files have 0 here, treat it as normal

    # phones save the photo sideways and store the rotation in exif,
    # exif_transpose rotates it the way it was shown on the phone
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")

    # pillow gives RGB, opencv uses BGR
    image = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return image, orientation


def check_resolution(image):
    h, w = image.shape[:2]
    # card can be in portrait too, so compare the long side and short side
    if max(w, h) < MIN_WIDTH or min(w, h) < MIN_HEIGHT:
        return w, h, "Low"
    return w, h, "Good"


def check_blur(gray):
    # laplacian finds edges, sharp image has lots of strong edges so high variance
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def check_brightness(gray):
    return gray.mean()


def check_contrast(gray):
    return gray.std()


def check_orientation(image):
    h, w = image.shape[:2]
    # aadhaar card is wider than it is tall
    if h > w:
        return "Portrait"
    return "Landscape"


def analyze(path):
    image, exif_orientation = load_image(path)

    if image is None:
        return {
            "image": os.path.basename(path),
            "status": "Needs review",
            "problems": "file is corrupt or not an image",
        }

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    w, h, resolution = check_resolution(image)
    blur = check_blur(gray)
    brightness = check_brightness(gray)
    contrast = check_contrast(gray)
    orientation = check_orientation(image)

    problems = []
    if resolution == "Low":
        problems.append("low resolution")
    if blur < MIN_BLUR:
        problems.append("blurry")
    if brightness < MIN_BRIGHTNESS:
        problems.append("too dark")
    if brightness > MAX_BRIGHTNESS:
        problems.append("overexposed")
    if contrast < MIN_CONTRAST:
        problems.append("low contrast")
    if orientation == "Portrait":
        problems.append("wrong orientation")

    if problems:
        status = "Needs review"
    else:
        status = "Acceptable"

    return {
        "image": os.path.basename(path),
        "width": w,
        "height": h,
        "resolution": resolution,
        "blur_score": round(blur, 1),
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "exif_orientation": exif_orientation,
        "orientation": orientation,
        "status": status,
        "problems": ", ".join(problems),
    }


def main():
    # folder can be given on command line, otherwise use the default one
    folder = sys.argv[1] if len(sys.argv) > 1 else IMAGES_FOLDER

    results = []
    for file in sorted(os.listdir(folder)):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        result = analyze(os.path.join(folder, file))
        print(file, "->", result["status"], result["problems"])
        results.append(result)

    report = pd.DataFrame(results)

    os.makedirs("reports", exist_ok=True)
    report.to_csv(REPORT_CSV, index=False)
    report.to_json(REPORT_JSON, orient="records", indent=2)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 10)
    print()
    print(report[["image", "blur_score", "brightness", "contrast", "resolution", "status"]])
    print("\nreport saved in reports/")


if __name__ == "__main__":
    main()
