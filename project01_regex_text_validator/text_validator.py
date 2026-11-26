"""
Project 1: Text Validator & Extractor using Python's `re` module.

Features
--------
1. Extract emails, phone numbers, URLs, dates, PIN codes, hashtags and IPs from text.
2. Validate single values (email, Indian mobile number, password strength, date).
3. Mask sensitive data (emails / phone numbers) using re.sub().
4. Save a report of everything that was found to a CSV file.

Usage
-----
    python text_validator.py sample_input.txt            # extract + report
    python text_validator.py sample_input.txt --mask     # also print masked text
    python text_validator.py --validate-email abc@gmail.com
    python text_validator.py --check-password "Hello@123"
"""

import argparse
import csv
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Compiled regex patterns (compiling once is faster when reused many times)
# ---------------------------------------------------------------------------
PATTERNS = {
    # user.name+tag@domain.co.in
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    # +91 98765 43210 / 9876543210 / +91-9876543210
    "phone": re.compile(r"(?:\+91[\-\s]?)?\b[6-9]\d{4}[\-\s]?\d{5}\b"),
    # http://, https:// or www. links
    "url": re.compile(r"\b(?:https?://|www\.)[^\s,]+", re.IGNORECASE),
    # 25/12/2024, 25-12-2024, 2024-12-25
    "date": re.compile(r"\b(?:\d{2}[/-]\d{2}[/-]\d{4}|\d{4}-\d{2}-\d{2})\b"),
    # Indian PIN code: 6 digits, first digit not 0. Lookarounds stop it matching inside phone numbers.
    "pincode": re.compile(r"(?<![\d+])[1-9]\d{5}(?!\d)"),
    "hashtag": re.compile(r"(?<!\w)#\w+"),
    # IPv4 address with each octet 0-255
    "ip_address": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
    ),
}

# Full-match validators (anchored with ^ and $)
EMAIL_FULL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PHONE_FULL = re.compile(r"^(?:\+91[\-\s]?)?[6-9]\d{9}$")
# Named groups: lets us read day / month / year by name
DATE_FULL = re.compile(r"^(?P<day>\d{2})/(?P<month>\d{2})/(?P<year>\d{4})$")


# ---------------------------------------------------------------------------
# 2. Extraction
# ---------------------------------------------------------------------------
def extract_all(text: str) -> dict[str, list[str]]:
    """Return every pattern match found in the text, without duplicates (order kept)."""
    results = {}
    for name, pattern in PATTERNS.items():
        matches = pattern.findall(text)
        results[name] = list(dict.fromkeys(m.strip() for m in matches))
    return results


# ---------------------------------------------------------------------------
# 3. Validation
# ---------------------------------------------------------------------------
def is_valid_email(email: str) -> bool:
    return bool(EMAIL_FULL.match(email.strip()))


def is_valid_phone(phone: str) -> bool:
    cleaned = re.sub(r"[\s\-]", "", phone)  # remove spaces and dashes first
    return bool(PHONE_FULL.match(cleaned))


def is_valid_date(date_text: str) -> bool:
    """Validate DD/MM/YYYY and check day/month ranges using named groups."""
    m = DATE_FULL.match(date_text.strip())
    if not m:
        return False
    day, month = int(m.group("day")), int(m.group("month"))
    return 1 <= day <= 31 and 1 <= month <= 12


def check_password(password: str) -> tuple[str, list[str]]:
    """Return (strength, list of missing rules) for a password."""
    rules = {
        "at least 8 characters": r".{8,}",
        "an uppercase letter": r"[A-Z]",
        "a lowercase letter": r"[a-z]",
        "a digit": r"\d",
        "a special character": r"[^A-Za-z0-9]",
    }
    missing = [rule for rule, pat in rules.items() if not re.search(pat, password)]
    passed = len(rules) - len(missing)
    strength = "Strong" if passed == 5 else "Medium" if passed >= 3 else "Weak"
    return strength, missing


# ---------------------------------------------------------------------------
# 4. Masking with re.sub
# ---------------------------------------------------------------------------
def mask_sensitive(text: str) -> str:
    """Hide emails (a****@gmail.com) and phone numbers (******3210)."""

    def mask_email(m: re.Match) -> str:
        user, domain = m.group(0).split("@")
        return user[0] + "*" * (len(user) - 1) + "@" + domain

    def mask_phone(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return "*" * 6 + digits[-4:]

    text = PATTERNS["email"].sub(mask_email, text)
    text = PATTERNS["phone"].sub(mask_phone, text)
    return text


# ---------------------------------------------------------------------------
# 5. Report
# ---------------------------------------------------------------------------
def save_report(results: dict[str, list[str]], out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["type", "value"])
        for kind, values in results.items():
            for v in values:
                writer.writerow([kind, v])


def print_summary(results: dict[str, list[str]]) -> None:
    print("\n=== Extraction Summary ===")
    for kind, values in results.items():
        print(f"{kind:<11}: {len(values):>2} found")
        for v in values:
            print(f"             - {v}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regex based text validator & extractor")
    parser.add_argument("file", nargs="?", help="Text file to scan")
    parser.add_argument("--mask", action="store_true", help="Print text with emails/phones masked")
    parser.add_argument("--validate-email")
    parser.add_argument("--validate-phone")
    parser.add_argument("--validate-date", help="Format DD/MM/YYYY")
    parser.add_argument("--check-password")
    args = parser.parse_args()

    if args.validate_email:
        print(f"Email '{args.validate_email}' valid? {is_valid_email(args.validate_email)}")
    if args.validate_phone:
        print(f"Phone '{args.validate_phone}' valid? {is_valid_phone(args.validate_phone)}")
    if args.validate_date:
        print(f"Date '{args.validate_date}' valid? {is_valid_date(args.validate_date)}")
    if args.check_password:
        strength, missing = check_password(args.check_password)
        print(f"Password strength: {strength}")
        for rule in missing:
            print(f"  missing: {rule}")

    if args.file:
        path = Path(args.file)
        text = path.read_text(encoding="utf-8")
        results = extract_all(text)
        print_summary(results)

        report = path.with_name("extraction_report.csv")
        save_report(results, report)
        print(f"\nReport saved to {report}")

        if args.mask:
            print("\n=== Masked Text ===")
            print(mask_sensitive(text))

    if not any(vars(args).values()):
        parser.print_help()


if __name__ == "__main__":
    main()
