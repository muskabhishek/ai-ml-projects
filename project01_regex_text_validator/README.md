# Project 1: Text Validator & Extractor (Regex)

A command-line tool that uses Python's `re` module to **extract**, **validate** and **mask** data in raw text, such as support tickets, logs or forms.

## Features
| Feature | Regex concepts used |
|---|---|
| Extract emails, phones, URLs, dates, PIN codes, hashtags, IPs | `re.compile`, `findall`, character classes, quantifiers, alternation |
| Validate email / phone / date | `^...$` anchors, `match`, **named groups** `(?P<day>..)` |
| Password strength checker | `re.search` with multiple rules |
| Mask sensitive data | `re.sub` with a **function as replacement** |
| Avoid false matches (PIN inside phone number) | **lookarounds** `(?<!\d)` `(?!\d)` |

## Run
```bash
python text_validator.py sample_input.txt --mask
python text_validator.py --validate-email test@gmail.com --check-password "Hello@123"
pytest -v
```
Output: a summary in the terminal and `extraction_report.csv`.
