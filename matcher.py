import re
from difflib import SequenceMatcher


def clean(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(text.split())


def name_score(name1, name2):
    return SequenceMatcher(None, clean(name1), clean(name2)).ratio()


def address_score(address, ocr_text):
    # check how many words of our address are present in the card text
    # (city names like hisar, rohtak etc. are usually enough)
    words = clean(address).split()
    if not words:
        return 0
    card_text = clean(ocr_text)
    found = [w for w in words if w in card_text]
    return len(found) / len(words)


def find_best_match(person, cards):
    best_card = None
    best_score = 0

    for card in cards:
        n = name_score(person["name"], card["name"])
        a = address_score(person["address"], card["raw_text"])

        score = n * 0.7 + a * 0.3

        if score > best_score:
            best_score = score
            best_card = card

    return best_card, round(best_score, 2)
