"""
Apply WTT-specific patterns before general English entity recognition.
"""

from __future__ import annotations

import re

from ..sanitization import PresidioSanitizer, Sanitized, require_sanitized
from ..sanitization.contracts import _attest

ANONYMIZATION_MARKER = "<ANONYMIZED>"
KNOWN_MARKER = re.compile(
    r"<(?:ANONYMIZED|(?:PERSON|EMAIL_ADDRESS|PHONE_NUMBER|CREDIT_CARD|"
    r"IBAN_CODE|UK_NHS|UK_NINO|POSTAL_ADDRESS)_\d+)>",
    re.IGNORECASE,
)

POSTCODE = r"(?i:(?<!REF-)\b(?:[A-Z]{1,2}\d[A-Z\d]?|GIR)[ \t]*\d[A-Z]{2}\b)"
STREET_SUFFIX = (
    r"(?:Street|Road|Avenue|Lane|Drive|Close|Crescent|Terrace|Gardens|Grove|"
    r"Way|Mews|Place|Square|Walk|Rise|Parade|Court|Rd|St|Ave|Ln)\b"
)
HOUSE_NUMBER = r"\b\d{1,5}[A-Za-z]?(?:[-/]\d{1,5})?[ \t]+"
STREET_WORD = r"[A-Z][\w’'-]*[ \t]+"
# Avoid consuming an introductory word in phrases such as "Near Ash Grove".
STREET_PREFIX_EXCLUSIONS = (
    r"(?!(?:The|Our|My|Your|This|That|A|On|In|At|To|By|For|From|Down|Along|"
    r"Near|About|Of|Newly|Local|Mainly|Public|Any|Each|Every|No|All|One|"
    r"Their|His|Her|Its|I)\b)"
)
NAMED_STREET = rf"\b{STREET_PREFIX_EXCLUSIONS}(?:{STREET_WORD}){{1,3}}{STREET_SUFFIX}"
NUMBERED_STREET = rf"{HOUSE_NUMBER}(?i:(?:{STREET_WORD}){{1,4}}{STREET_SUFFIX})"
STREET_ADDRESS = rf"(?:{NUMBERED_STREET}|{NAMED_STREET})(?:,?[ \t]+{POSTCODE})?"

EMAIL_CHARACTER = r"[\w.!#$%&'*+/=?^\x60{|}~-]"
EMAIL = rf"(?i:(?<!{EMAIL_CHARACTER}){EMAIL_CHARACTER}+@[\w-]+(?:\.[\w-]+)+)"
CASE_REFERENCE = r"(?i:\bREF-[A-Z0-9]{4,}\b)"
PHONE = r"(?<!\w)(?:0(?:[ ().-]*\d){10}|\+44(?:[ ().-]*\d){10})(?!\d)"
IDENTIFIER = re.compile(
    "|".join((EMAIL, CASE_REFERENCE, PHONE, STREET_ADDRESS, POSTCODE))
)

CONTACT_ONLY = re.compile(
    r"""
    \s* (?:please\s+)?
    (?:
        contact(?:\s+me)? | email(?:\s+me)?
        | my\s+(?:name|address|email|phone\s+number)\s+is
        | ref(?:erence)? | case\s+reference | address | postcode
    )
    (?:\s+(?:at|on|via))? \s*
    """,
    re.IGNORECASE | re.VERBOSE,
)


def check_subject(visible: str) -> None:
    """
    Reject descriptions containing only contact instructions or private details.
    """
    words = " ".join(re.findall(r"[^\W\d_]+", visible))
    if not words or CONTACT_ONLY.fullmatch(words):
        raise ValueError("No usable subject")


def normalize_markers(text: str) -> str:
    """
    Convert recognised placeholders such as <PERSON_1> to <ANONYMIZED>.

    Granite was trained with a single marker. New masking methods can add their
    placeholders to KNOWN_MARKER without changing what the model sees. Leave
    unrecognised placeholders in place so validation can reject them.
    """
    return KNOWN_MARKER.sub(ANONYMIZATION_MARKER, text)


def mask_references(text: str) -> str:
    """
    Protect reference codes before matching addresses and after entity recognition.
    """
    return re.sub(CASE_REFERENCE, ANONYMIZATION_MARKER, normalize_markers(text))


def sanitize(text: str, sanitizer: PresidioSanitizer) -> Sanitized[str]:
    """
    Mask complete addresses before name recognition can split them. Check for
    contact instructions first because Presidio can label "Email" as a name.
    """
    masked = IDENTIFIER.sub(ANONYMIZATION_MARKER, mask_references(text))
    check_subject(masked.replace(ANONYMIZATION_MARKER, " "))
    observed = sanitizer.sanitize_text(masked)
    return _attest(mask_references(require_sanitized(observed)))
