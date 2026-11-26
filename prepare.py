import os
import sys
import cv2
import numpy as np

from quality import load_image, analyze

IMAGES_FOLDER = "data/aadhaar_images"
OUTPUT_FOLDER = "output/ocr_ready"

# aadhaar card is 85.6mm x 54mm, so width is about 1.585 times the height
CARD_WIDTH = 1600
CARD_HEIGHT = 1010

# card must cover at least this much of the photo, otherwise we
# probably found some small box printed on the card and not the card itself
MIN_CARD_AREA = 0.30

# parts of the card where the text is, as fractions of width and height
# (x1, y1, x2, y2). photo is on the left, name / dob / gender on the right.
# these are rough values, adjust after looking at the crops of real cards
REGIONS = {
    "details": (0.25, 0.15, 1.00, 0.75),
    "bottom": (0.00, 0.70, 1.00, 1.00),
}


# ---------- document detection ----------


def find_card(image, debug_path=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 30, 120)

    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    image_area = image.shape[0] * image.shape[1]

    debug = image.copy()

    print("\nTop candidate contours:")

    for i, c in enumerate(contours[:20]):
        area = cv2.contourArea(c)
        area_ratio = area / image_area

        perimeter = cv2.arcLength(c, True)

        print(
            f"Contour {i}: "
            f"area={area_ratio:.3f}, "
            f"points={len(c)}"
        )

        if area_ratio < MIN_CARD_AREA:
            continue

        approx = cv2.approxPolyDP(
            c,
            0.02 * perimeter,
            True
        )

        cv2.drawContours(debug, [c], -1, (0, 0, 255), 2)

        if len(approx) == 4 and cv2.isContourConvex(approx):
            cv2.drawContours(
                debug,
                [approx],
                -1,
                (0, 255, 0),
                4
            )

            if debug_path:
                cv2.imwrite(debug_path, debug)

            return approx.reshape(4, 2).astype("float32")

    if debug_path:
        cv2.imwrite(debug_path, debug)

    return None


def find_card_by_content(image):
    # used when the card border is not visible, for example a light card
    # on a light table where top and bottom edges are lost.
    # idea: everything printed on the card (text, photo, logo, side edges)
    # is close together, so we join nearby edges into blobs and put
    # one rotated rectangle around all the big blobs.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)

    long_side = max(image.shape[:2])

    # join edges which are closer than 2% of the photo size
    size = long_side // 50
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))

    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # keep only pieces longer than 10% of the photo,
    # small spots and stains on the table are dropped here
    big = []
    for c in contours:
        _, _, w, h = cv2.boundingRect(c)
        if max(w, h) >= 0.10 * long_side:
            big.append(c)

    if not big:
        return None

    rect = cv2.minAreaRect(np.vstack(big))
    w, h = rect[1]  # rect is ((centre x, centre y), (width, height), angle)

    image_area = image.shape[0] * image.shape[1]
    if w * h < MIN_CARD_AREA * image_area:
        return None

    return cv2.boxPoints(rect).astype("float32")


def detect_card(image, debug_path=None):
    # first try the card border, if that fails use the printed content
    corners = find_card(image, debug_path)
    if corners is not None:
        return corners, "border"

    corners = find_card_by_content(image)
    if corners is not None:
        return corners, "content"

    return None, "not found"


def order_corners(pts):
    # order: top-left, top-right, bottom-right, bottom-left
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmin(d)]
    bottom_left = pts[np.argmax(d)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype="float32")


# ---------- document cropping ----------

def crop_card(image, corners):
    # perspective transform makes a tilted card flat and straight
    src = order_corners(corners)

    # card could be in portrait in the photo, then swap width and height
    width = np.linalg.norm(src[0] - src[1])
    height = np.linalg.norm(src[0] - src[3])
    if height > width:
        w, h = CARD_HEIGHT, CARD_WIDTH
    else:
        w, h = CARD_WIDTH, CARD_HEIGHT

    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(src, dst)
    card = cv2.warpPerspective(image, matrix, (w, h))

    if h > w:
        card = cv2.rotate(card, cv2.ROTATE_90_CLOCKWISE)
    return card


# ---------- deskew (fix rotated text) ----------

def find_text_angle(image):
    # try angles from -30 to +30 degrees. when the text lines are
    # straight, every row is either full of text or empty, so the row
    # sums go up and down a lot (high variance). keep the angle where
    # the variance is highest.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # small copy is enough to find the angle and much faster
    scale = 800 / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale)

    # text becomes white on black
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )

    h, w = binary.shape
    best_angle = 0
    best_score = -1

    for angle in np.arange(-30, 30.5, 0.5):
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        rotated = cv2.warpAffine(binary, matrix, (w, h))
        score = np.var(rotated.sum(axis=1))
        if score > best_score:
            best_score = score
            best_angle = angle

    return best_angle


def rotate(image, angle):
    # rotate on a bigger canvas so the corners of the card are not cut
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)

    # move the image to the centre of the new canvas
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2

    return cv2.warpAffine(image, matrix, (new_w, new_h), borderValue=(255, 255, 255))


def deskew(card):
    angle = find_text_angle(card)
    # less than 1 degree does not affect ocr, leave it
    if abs(angle) < 1:
        return card, 0
    return rotate(card, angle), angle


def straighten(image, debug_path=None):
    # detect card -> crop it -> fix rotation of the text
    # returns (card, how it was found, angle) or (None, "not found", 0)
    corners, found = detect_card(image, debug_path)
    if corners is None:
        return None, found, 0

    card = crop_card(image, corners)
    card, angle = deskew(card)
    return card, found, angle


# ---------- image enhancement ----------

def upscale(gray):
    # tesseract works best when text is around 30px high
    h, w = gray.shape
    if w < CARD_WIDTH:
        scale = CARD_WIDTH / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return gray


def denoise(gray):
    return cv2.fastNlMeansDenoising(gray, None, h=10)


def improve_contrast(gray):
    # CLAHE improves contrast in small tiles, so uneven lighting
    # (shadow on one side of card) is handled better than one global change
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def sharpen(gray):
    # unsharp mask: original + (original - blurred)
    blurred = cv2.GaussianBlur(gray, (0, 0), 3)
    return cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)


def enhance(card):
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    gray = upscale(gray)
    gray = denoise(gray)
    gray = improve_contrast(gray)
    gray = sharpen(gray)
    return gray


# ---------- region based zooming ----------

def zoom_region(gray, box, zoom=2):
    h, w = gray.shape
    x1, y1, x2, y2 = box
    part = gray[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
    return cv2.resize(part, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)


# ---------- multiple variants ----------

def make_variants(gray):
    # different images work better for different cards,
    # so we keep a few versions and let ocr try each of them
    variants = {"gray": gray}

    variants["otsu"] = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # adaptive threshold picks a different cut-off for each area,
    # helps when one part of the card is in shadow
    variants["adaptive"] = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )

    for name, box in REGIONS.items():
        variants[name + "_zoom"] = zoom_region(gray, box)

    return variants


# ---------- main ----------

def prepare(path):
    name = os.path.splitext(os.path.basename(path))[0]

    quality = analyze(path)
    if "corrupt" in quality["problems"]:
        print(name, "-> skipped, file is corrupt")
        return

    image, _ = load_image(path)

    debug_path = os.path.join(
    OUTPUT_FOLDER,
    name + "_detection_debug.jpg"
)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    card, found, angle = straighten(image, debug_path)

    if card is None:
        print(name, "-> NEEDS_REVIEW: card not detected")
        return

    gray = enhance(card)
    variants = make_variants(gray)

    folder = os.path.join(OUTPUT_FOLDER, name)
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, "card.png"), card)
    for vname, img in variants.items():
        cv2.imwrite(os.path.join(folder, vname + ".png"), img)

    print(name, "-> quality:", quality["status"], "| card found:", found, "| rotated:", angle)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else IMAGES_FOLDER

    for file in sorted(os.listdir(folder)):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            prepare(os.path.join(folder, file))

    print("\nimages saved in", OUTPUT_FOLDER)


if __name__ == "__main__":
    main()
