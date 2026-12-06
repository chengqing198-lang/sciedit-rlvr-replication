"""Portable location checks with optional deployment-specific vocabulary."""
import os
import re

def restricted_pattern(terms=()):
    patterns = [rb"\bcl[i]\b", rb"/content[/]drive", rb"[A-Z]:[\\/]Users[\\/]",
                rb"\bspark-\d{2}\b", rb"chenchen[@]", rb"prose[s]hield"]
    extras = os.environ.get("PAPER8_RESTRICTED_TERMS", "").splitlines()
    for term in [*terms, *(s.encode("utf8") for s in extras if s)]:
        patterns.extend((re.escape(term), re.escape(term.hex().encode())))
    return re.compile(b"|".join(patterns), re.I)

BANNED = restricted_pattern()
