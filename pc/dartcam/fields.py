"""Feld-Beschreibung eines Wurfs (ohne Abhängigkeiten, auch von der Dart-App genutzt)."""


def make_segment(number: int, multiplier: int) -> dict:
    """Erzeugt eine normalisierte Feld-Beschreibung und prüft die Werte.

    number: 0 (Miss), 1-20 oder 25 (Bull); multiplier: 1-3 (Bull: 1 = 25, 2 = 50).
    """
    number = int(number)
    multiplier = int(multiplier)
    if number == 0 or multiplier == 0:
        return {"number": 0, "multiplier": 0, "score": 0, "label": "Miss"}
    if number == 25:
        if multiplier not in (1, 2):
            raise ValueError("Bull kann nur einfach (25) oder doppelt (50) sein.")
        return {
            "number": 25,
            "multiplier": multiplier,
            "score": 25 * multiplier,
            "label": "Bull" if multiplier == 2 else "25",
        }
    if not 1 <= number <= 20 or multiplier not in (1, 2, 3):
        raise ValueError("Ungültiges Feld.")
    prefix = {1: "S", 2: "D", 3: "T"}[multiplier]
    return {
        "number": number,
        "multiplier": multiplier,
        "score": number * multiplier,
        "label": f"{prefix}{number}",
    }
