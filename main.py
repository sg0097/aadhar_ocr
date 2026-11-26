import os
import pandas as pd

from ocr import extract_details
from matcher import find_best_match

PEOPLE_FILE = "data/persons.csv"
IMAGES_FOLDER = "data/aadhaar_images"
OUTPUT_FILE = "output/people_with_dob.csv"


MATCH_SCORE = 0.80
REVIEW_SCORE = 0.60


def load_cards():
    cards = []
    for file in sorted(os.listdir(IMAGES_FOLDER)):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        path = os.path.join(IMAGES_FOLDER, file)
        details = extract_details(path)
        details["file"] = file
        print(file, "->", details["name"], "|", details["dob"])
        cards.append(details)
    return cards


def main():
   
    people = pd.read_csv(PEOPLE_FILE, dtype=str)
    cards = load_cards()

    dobs = []
    statuses = []
    matched_files = []
    scores = []

    for _, person in people.iterrows():
        card, score = find_best_match(person, cards)

        if card is None or score < REVIEW_SCORE:
            dobs.append("")
            statuses.append("not found")
            matched_files.append("")
        else:
            dobs.append(card["dob"])
            matched_files.append(card["file"])
            if score >= MATCH_SCORE:
                statuses.append("matched")
            else:
                statuses.append("check manually")

        scores.append(score)

    people["dob"] = dobs
    people["match_score"] = scores
    people["matched_image"] = matched_files
    people["status"] = statuses

    os.makedirs("output", exist_ok=True)
    people.to_csv(OUTPUT_FILE, index=False)

    print()
    print(people[["name", "dob", "match_score", "status"]])
    print("\nsaved to", OUTPUT_FILE)


if __name__ == "__main__":
    main()
