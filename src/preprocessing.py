"""
Preprocessing routines for SKILL.md agent skill files.
Extracts and normalizes metadata front matter and body instructions.
"""

import hashlib
import re
from typing import Dict, Optional, Tuple
import yaml

FRONTMATTER_PATTERN = re.compile(
    r"^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)(.*)$",
    re.DOTALL,
)


def split_frontmatter_and_body(content: str, parse_yaml: bool = True) -> Tuple[Optional[Dict], str]:
    """
    Splits a SKILL.md file into its parsed YAML frontmatter (if valid) and body text.
    Always strips a delimited YAML header even if YAML parsing fails or parse_yaml=False.
    """
    if not content:
        return None, ""

    normalized = content.lstrip("\ufeff").strip()
    match = FRONTMATTER_PATTERN.match(normalized)
    if not match:
        return None, normalized

    yaml_text, body_text = match.groups()
    if not parse_yaml or len(yaml_text) > 8192:
        return None, body_text.strip()
    try:
        metadata = yaml.safe_load(yaml_text)
        if isinstance(metadata, dict):
            return metadata, body_text.strip()
        return None, body_text.strip()
    except Exception:
        return None, body_text.strip()


def clean_instruction_text(text: str) -> str:
    """
    Cleans markdown formatting, code block markers, URLs, and excessive whitespace
    to isolate semantic instruction content for similarity matching.
    """
    if not text:
        return ""

    # Remove code block fences
    text = re.sub(r"```[a-zA-Z0-9_-]*\r?\n", " ", text)
    text = text.replace("```", " ")

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove markdown link syntax [text](url) -> text
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)

    # Remove markdown headers and emphasis
    text = re.sub(r"[#*_~`>-]", " ", text)

    # Standardize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def extract_normalized_body_and_hash(
    content: str,
    parse_yaml: bool = False,
) -> Tuple[Optional[Dict], str, str, str]:
    """
    Strips YAML frontmatter, normalizes the instruction body, and returns:
    (parsed_metadata, raw_body, cleaned_body, cleaned_body_sha1).
    """
    metadata, raw_body = split_frontmatter_and_body(content, parse_yaml=parse_yaml)
    cleaned_body = clean_instruction_text(raw_body)
    body_sha = hashlib.sha1(cleaned_body.encode("utf-8")).hexdigest()
    return metadata, raw_body, cleaned_body, body_sha
