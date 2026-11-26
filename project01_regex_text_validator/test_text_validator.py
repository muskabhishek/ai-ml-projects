"""Run with:  pytest -v"""

from text_validator import (
    check_password,
    extract_all,
    is_valid_date,
    is_valid_email,
    is_valid_phone,
    mask_sensitive,
)


def test_extract_emails_and_phones():
    text = "Mail a.b@gmail.com or call +91 98765 43210, bad: abc@"
    result = extract_all(text)
    assert result["email"] == ["a.b@gmail.com"]
    assert result["phone"] == ["+91 98765 43210"]


def test_invalid_ip_not_extracted():
    result = extract_all("good 192.168.1.1 bad 10.0.0.256")
    assert result["ip_address"] == ["192.168.1.1"]


def test_pincode_not_inside_phone():
    result = extract_all("PIN 110001 phone 9876543210")
    assert result["pincode"] == ["110001"]


def test_validators():
    assert is_valid_email("user@site.com")
    assert not is_valid_email("user@site")
    assert is_valid_phone("+91-9876543210")
    assert not is_valid_phone("12345")
    assert is_valid_date("25/12/2024")
    assert not is_valid_date("32/13/2024")


def test_password_strength():
    assert check_password("Hello@123")[0] == "Strong"
    assert check_password("hello")[0] == "Weak"


def test_masking():
    masked = mask_sensitive("rahul@gmail.com 9876543210")
    assert masked == "r****@gmail.com ******3210"
