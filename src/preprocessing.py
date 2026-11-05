"""
Preprocessing routines for SKILL.md agent skill files.
Extracts and normalizes metadata front matter and body instructions.
"""

import re
from typing import Dict, Tuple, Optional
import yaml

FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)

def split_frontmatter_and_body(content: str) -> Tuple[Optional[Dict], str]:
    """
    Splits a SKILL.md file into its parsed YAML frontmatter (if valid) and body text.
    """
    if not content:
        return None, ""
        
    match = FRONTMATTER_PATTERN.match(content.strip())
    if not match:
        return None, content.strip()
        
    yaml_text, body_text = match.groups()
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
    text = re.sub(r"```[a-zA-Z0-9_-]*\n", " ", text)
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

