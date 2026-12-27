"""Rule-based privacy gate. It reduces leaks; it cannot catch everything."""
import math
import re

MAX_CHARS = 6000  # longer pastes are treated as unsure

PATTERNS = {
    "api key or token": r"\b(sk-[\w-]{12,}|AIza[\w-]{20,}|gh[pousr]_\w{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[\w-]{10,}|eyJ[\w-]+\.[\w-]+\.[\w-]+)",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "password or secret": r"\b(passw(or)?d|passcode|pwd|otp|cvv|pin (number|code|is)|secret|api[_ -]?key|access[_ -]?token|credentials?)\b",
    "connection string": r"\b\w+://[^\s/:@]+:[^\s@]+@",
    "email address": r"[\w.+-]+@[\w-]+\.\w+",
    "long number (phone, ID, card, account)": r"(?<![\w.])\+?\d(?:[ -]?\d){7,}(?![\w.])",
    "ID number": r"\b([A-Z]{5}\d{4}[A-Z]|[A-Z]\d{7}|\d{3}-\d{2}-\d{4})\b",
    "ID or account reference": r"\b(aadhaar|aadhar|pan card|passport|driving licen[cs]e|ssn|ifsc|upi|account (number|no)|(credit|debit) card)\b",
    "health": r"\b(diagnos\w*|symptoms?|prescri\w*|medication|therapy|therapist|depress\w*|anxiety|anxious|pregnan\w*|diabet\w*|cancer|hiv|blood (test|pressure|sugar)|doctor|patient|lump|sugar levels?|throwing up|vomit\w*|my (health|period|weight|medicine)|i (have|had) (a |an )?(pain|fever|rash|lump|disease|disorder)|i('m| am) (sick|ill))\b",
    "financial": r"\b(salary|ctc|payslip|bank (statement|balance)|my (income|loan|debts?|savings|bank|taxes|rent|emi|portfolio)|behind on (payments|rent|the emi)|credit score|i owe)\b",
    "confidential": r"\b(confidential|nda|internal (only|use|memo|document)|proprietary|do not (share|distribute|forward)|off the record|keep (this|it) (private|between us)|our (client|customer|company|revenue)s?)\b",
    "sensitive life event": r"\b(arrested|police|court case|gay|lesbian|bisexual|transgender|fir(e|ed|ing) \d+|laid off|layoffs?|suicid\w*|abused?)\b",
    "named person": r"\b(Mr|Mrs|Ms|Dr)\.? [A-Z][a-z]+",
    "personal": r"\b(my (name|address|number|phone|email|dob|date of birth|birthday|family|mom|mum|mother|dad|father|brother|sister|wife|husband|partner|girlfriend|boyfriend|son|daughter|child|friend|boss|manager|landlord|colleague|roommate|marks|grades|cgpa)|i live (at|in)|i('m| am) \d{1,2} years)\b",
}
COMPILED = {k: re.compile(v, 0 if k == "ID number" else re.I) for k, v in PATTERNS.items()}


def _entropy(token: str) -> float:
    return -sum(p * math.log2(p) for p in (token.count(c) / len(token) for c in set(token)))


def private_reason(text: str) -> str | None:
    """Return why the text must stay local, or None if it may leave."""
    try:
        if len(text) > MAX_CHARS:
            return "unsure: very long input"
        for name, pattern in COMPILED.items():
            if pattern.search(text):
                return name
        for token in re.findall(r"[A-Za-z0-9+/_=-]{20,}", text):
            if re.search(r"\d", token) and re.search(r"[A-Za-z]", token) and _entropy(token) > 3.5:
                return "unsure: random-looking string"
        letters = [c for c in text if c.isalpha()]
        if letters and sum(ord(c) > 0x24F for c in letters) / len(letters) > 0.2:
            return "unsure: rules only read Latin script"
        return None
    except Exception:
        return "privacy check failed"


# A short message pointing back at a private turn is private too.
REFERS_BACK = re.compile(r"\b(it|that|this|these|those|them|he|she|they|above|same|again)\b", re.I)


def filter_history(history: list[dict]) -> tuple[list[dict], bool]:
    """Drop private turns with their replies. Returns (safe_history, last_turn_was_private)."""
    turns = []
    for msg in history:
        if msg["role"] == "user" or not turns:
            turns.append([])
        turns[-1].append(msg)
    safe, last_private = [], False
    for turn in turns:
        last_private = (
            turn[0]["role"] != "user"  # orphan reply: its question is unknown
            or any(m.get("private") or private_reason(m["content"]) for m in turn)
        )
        if not last_private:
            safe += [{"role": m["role"], "content": m["content"]} for m in turn]
    return safe, last_private
