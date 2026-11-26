import re
import pytesseract

from prepare import load_image, straighten, enhance, make_variants

DATE_PATTERN = r"(\d{2}[/-]\d{2}[/-]\d{4})"
DOB_LABEL = r"DOB|D0B|Date of Birth|Year of Birth|YOB"


def get_variants(image_path):
    # same steps as prepare.py: find card -> crop -> deskew -> enhance -> variants
    image, _ = load_image(image_path)
    if image is None:
        return {}

    card, _, _ = straighten(image)
    if card is not None:
        image = card

    gray = enhance(image)
    return make_variants(gray)


def find_dob(text):
    # aadhaar can have more than one date (issue date, download date),
    # so first look for the date on the line which says DOB
    for line in text.split("\n"):
        if re.search(DOB_LABEL, line, re.IGNORECASE):
            match = re.search(DATE_PATTERN, line)
            if match:
                return match.group(1).replace("-", "/")

    # some cards have only year of birth
    match = re.search(r"(?:Year of Birth|YOB)\s*[:\-]?\s*(\d{4})", text, re.IGNORECASE)
    if match:
        return match.group(1)

    # last option, take any date found
    match = re.search(DATE_PATTERN, text)
    if match:
        return match.group(1).replace("-", "/")

    return ""


def find_name(text):
    # on the card the name is printed just above the DOB line
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    for i, line in enumerate(lines):
        if re.search(DOB_LABEL, line, re.IGNORECASE):
            if i > 0:
                words = re.sub(r"[^A-Za-z ]", "", lines[i - 1]).split()
                # hindi text often comes out as one stray letter at the end
                while len(words) > 1 and len(words[-1]) == 1:
                    words.pop()
                return " ".join(words)
    return ""


def find_address(text):
    # address is on the back side, it starts after "Address"
    match = re.search(r"Address\s*:?(.*)", text, re.IGNORECASE | re.DOTALL)
    if not match:
        return ""
    address = match.group(1)
    address = re.sub(r"\s+", " ", address)
    return address.strip()


def result_score(name, dob):
    # how good is the result of one variant
    score = 0
    if dob:
        score += 2              # dob is what we actually need
    if len(name.split()) >= 2:
        score += 1              # a proper name has first and last name
    return score


def extract_details(image_path):
    variants = get_variants(image_path)
    if not variants:
        print("could not open", image_path)
        return {"name": "", "dob": "", "address": "", "raw_text": "", "variant": ""}

    best = None
    all_text = []

    # read every variant and keep the one which gives the best result
    for vname, img in variants.items():
        text = pytesseract.image_to_string(img, lang="eng")
        all_text.append(text)

        name = find_name(text)
        dob = find_dob(text)
        score = result_score(name, dob)

        if best is None or score > best["score"]:
            best = {"name": name, "dob": dob, "variant": vname, "score": score}

    # text from all variants together, used for address matching
    raw_text = "\n".join(all_text)

    return {
        "name": best["name"],
        "dob": best["dob"],
        "address": find_address(raw_text),
        "raw_text": raw_text,
        "variant": best["variant"],
    }
