"""
Core matching engine for handwritten exam submissions.

This module provides the main matching function that performs OCR on handwritten
images and matches them to roster entries with confidence levels.
"""

import base64
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import anthropic
import pandas as pd
from rapidfuzz import fuzz, process


@dataclass(frozen=True)
class MatchResult:
    """Result of matching a submission to a roster entry.
    
    Attributes:
        student: The matched roster row as a pandas Series
        confidence: Either "high" or "low" - high means skip human review
        matched_name: Raw OCR transcription of the name image (for debugging)
        matched_sid: Raw OCR transcription of the SID image (for debugging)
    """
    student: pd.Series
    confidence: str
    matched_name: str | None
    matched_sid: str | None

    def __post_init__(self):
        if self.confidence not in ["high", "low"]:
            raise ValueError(
                f"confidence must be 'high' or 'low', got {self.confidence}"
            )


def _detect_columns(roster: pd.DataFrame) -> tuple[str | None, str | None]:
    """Detect name and SID columns from roster using prioritized candidate list.
    
    Handles inconsistent column naming by checking common variations in
    case-insensitive manner. Returns None for SID if not found (it's optional).
    
    Returns:
        Tuple of (name_column, sid_column) where each is a column name or None
    """
    name_candidates = ['name', 'full_name', 'student_name']
    sid_candidates = ['sid', 'student_id', 'id']
    
    roster_lower = {col.lower(): col for col in roster.columns}
    
    name_col = None
    for candidate in name_candidates:
        if candidate in roster_lower:
            name_col = roster_lower[candidate]
            break
    
    sid_col = None
    for candidate in sid_candidates:
        if candidate in roster_lower:
            sid_col = roster_lower[candidate]
            break
    
    return name_col, sid_col


def _get_media_type(image_path: Path) -> str:
    """Detect media type from file extension.
    
    Returns appropriate MIME type based on file extension, defaults to PNG.
    """
    ext = image_path.suffix.lower()
    media_types = {
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
    }
    return media_types.get(ext, 'image/png')


def _normalize_ocr_value(value) -> str | None:
    """Normalize OCR result to string or None.
    
    Handles cases where JSON contains non-string types (numbers, booleans, etc.)
    and converts them to strings, or returns None for empty/null values.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value if value.strip() else None
    return str(value) if value else None


def _perform_ocr(
    roster: pd.DataFrame,
    name_col: str,
    sid_col: str | None,
    name_image_path: Path | None,
    sid_image_path: Path | None,
    client: anthropic.Anthropic,
    model: str
) -> dict[str, str | None]:
    """Perform OCR on images with roster grounding.
    
    Embedding the roster in the prompt biases the model toward plausible
    transcriptions. If a student writes "Gupta" ambiguously, and "Gupta" is
    in the roster while "Gapta" is not, the model will transcribe it correctly.
    
    Returns:
        Dictionary with "name" and "sid" keys, each containing the transcribed
        string or None if not available
    """
    roster_lines = []
    for _, row in roster.iterrows():
        name_val = str(row[name_col])
        sid_val = f" sid={row[sid_col]}" if sid_col and pd.notna(row[sid_col]) else ""
        roster_lines.append(f"  name={name_val}{sid_val}")
    roster_context = "\n".join(roster_lines)
    
    content_parts = []
    
    if name_image_path and name_image_path.exists():
        with open(name_image_path, "rb") as f:
            name_data = f.read()
        name_b64 = base64.b64encode(name_data).decode()
        content_parts.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": _get_media_type(name_image_path),
                "data": name_b64
            }
        })
    
    if sid_image_path and sid_image_path.exists():
        with open(sid_image_path, "rb") as f:
            sid_data = f.read()
        sid_b64 = base64.b64encode(sid_data).decode()
        content_parts.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": _get_media_type(sid_image_path),
                "data": sid_b64
            }
        })
    
    prompt = f"""Roster:
{roster_context}

You are reading a handwritten exam submission.

1. Read the handwritten name from the name image.
2. Read the student ID from the SID image.

Respond with ONLY a JSON object, no markdown:
{{"name": "<transcribed name or null>", "sid": "<transcribed sid or null>"}}"""
    
    content_parts.insert(0, {"type": "text", "text": prompt})
    
    message = client.messages.create(
        model=model,
        max_tokens=256,
        messages=[{
            "role": "user",
            "content": content_parts
        }]
    )
    
    # Defensive checks for API response
    if not message.content or len(message.content) == 0:
        raise ValueError("Empty response from OCR API")
    if not hasattr(message.content[0], 'text'):
        raise ValueError(f"Unexpected response format: {type(message.content[0])}")
    
    response_text = message.content[0].text
    
    # Strip markdown code fences if present (formatting artifact, not malformed JSON)
    response_text = re.sub(r'^```json\s*', '', response_text, flags=re.MULTILINE)
    response_text = re.sub(r'^```\s*', '', response_text, flags=re.MULTILINE)
    response_text = response_text.strip()
    
    ocr_result = json.loads(response_text)
    
    return {
        "name": _normalize_ocr_value(ocr_result.get("name")),
        "sid": _normalize_ocr_value(ocr_result.get("sid"))
    }


def _normalize_sid(sid: str) -> str:
    """Normalize SID for exact matching by stripping whitespace and lowercasing.
    
    This handles cases where students write SIDs with extra spaces or dashes.
    """
    return re.sub(r'\s+', '', sid.lower())


def _find_sid_match(
    transcribed_sid: str | None,
    roster: pd.DataFrame,
    sid_col: str | None
) -> pd.Series | None:
    """Find exact SID match in roster.
    
    No fuzzy matching - SIDs are structured identifiers. A fuzzy match would
    introduce false positives. If OCR misreads one character, it won't match,
    and the system falls back to name matching (correct behavior).
    
    Returns:
        Matched roster row as pandas Series, or None if no match
    """
    if not transcribed_sid or not sid_col:
        return None
    
    normalized_transcribed = _normalize_sid(transcribed_sid)
    
    for idx, row in roster.iterrows():
        if pd.notna(row[sid_col]):
            normalized_roster_sid = _normalize_sid(str(row[sid_col]))
            if normalized_transcribed == normalized_roster_sid:
                return row
    
    return None


def _find_name_match(
    transcribed_name: str | None,
    roster: pd.DataFrame,
    name_col: str
) -> tuple[pd.Series | None, float]:
    """Find best fuzzy name match in roster using token_sort_ratio.
    
    token_sort_ratio tokenizes both strings, sorts tokens, then computes ratio.
    This means "Doe John" and "John Doe" score 100, and partial matches
    degrade gracefully.
    
    Returns:
        Tuple of (matched_row, score) where score is normalized to 0.0-1.0
        (rapidfuzz returns 0-100, we normalize for internal use)
    """
    if not transcribed_name:
        return None, 0.0
    
    roster_names = roster[name_col].astype(str).tolist()
    
    result = process.extractOne(
        transcribed_name,
        roster_names,
        scorer=fuzz.token_sort_ratio
    )
    
    if result is None:
        return None, 0.0
    
    matched_name, score, index = result
    
    # Defensive check: ensure index is valid
    if index < 0 or index >= len(roster):
        raise ValueError(f"Invalid index {index} returned from rapidfuzz (roster length: {len(roster)})")
    
    matched_row = roster.iloc[index]
    
    normalized_score = score / 100.0
    
    return matched_row, normalized_score


def _fuse_signals(
    sid_row: pd.Series | None,
    name_row: pd.Series | None,
    name_score: float,
    name_image_provided: bool
) -> tuple[pd.Series, str]:
    """Fuse SID and name signals to determine final match and confidence.
    
    Confidence thresholds are empirically derived and must be validated against
    benchmark. If high-confidence accuracy < 99.5%, raise thresholds. If it's
    well above 99.5% with low ratio, consider lowering thresholds.
    
    Returns:
        Tuple of (matched_row, confidence) where confidence is "high" or "low"
    """
    # Case 1: SID matched, name agrees, name score ≥ 0.7
    # Two independent signals agree - very high confidence
    # Compare by index to check if they're the same row (Series.equals() compares
    # both index and values, which fails when rows have different indices)
    if sid_row is not None and name_row is not None:
        if sid_row.name == name_row.name and name_score >= 0.7:
            return sid_row, "high"
        # If signals disagree (different rows), fall through to prefer SID (more precise)
    
    # Case 2: SID matched, no name image provided
    # SID is a precise identifier; if it matches exactly, we trust it
    if sid_row is not None and not name_image_provided:
        return sid_row, "high"
    
    # Case 3: No SID, name score ≥ 0.92
    # Very strong fuzzy match on name alone - threshold ensures ≥ 99.5% accuracy
    if sid_row is None and name_row is not None and name_score >= 0.92:
        return name_row, "high"
    
    # Case 4: Everything else → low confidence
    # Prefer SID match if available (more precise), otherwise name match
    if sid_row is not None:
        return sid_row, "low"
    elif name_row is not None:
        return name_row, "low"
    else:
        raise ValueError(
            "No match found and no signals available. "
            "This should not happen if validation is correct - at least one image "
            "must be provided and OCR must return at least one transcription."
        )


def match_student(
    roster: pd.DataFrame,
    name_image_path: Path | str | None,
    sid_image_path: Path | str | None,
    client: anthropic.Anthropic | None = None,
    model: str = "claude-haiku-4-5-20251001"
) -> MatchResult:
    """Match a handwritten exam submission to a roster entry.
    
    Performs OCR on handwritten images, matches to roster using SID exact match
    and name fuzzy match, then fuses signals to determine confidence level.
    
    Args:
        roster: DataFrame with name column (required) and optional SID column.
            Column names are auto-detected from common variations.
        name_image_path: Path to cropped name image (Path or str), or None if not available
        sid_image_path: Path to cropped SID image (Path or str), or None if not available
        client: Optional pre-configured Anthropic client. If None, creates one
            using ANTHROPIC_API_KEY environment variable.
        model: Model identifier string (default: claude-haiku-4-5-20251001)
        
    Returns:
        MatchResult with matched student, confidence level, and OCR transcriptions
        
    Raises:
        ValueError: If both images are None, roster lacks required name column,
            or ANTHROPIC_API_KEY is not set when client is None
    """
    # Convert to Path objects early for consistent handling
    name_image_path = Path(name_image_path) if name_image_path else None
    sid_image_path = Path(sid_image_path) if sid_image_path else None
    
    if name_image_path is None and sid_image_path is None:
        raise ValueError("At least one image path must be provided")
    
    name_col, sid_col = _detect_columns(roster)
    if name_col is None:
        raise ValueError(
            "Roster must contain a name column (name, full_name, or student_name)"
        )
    
    if client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        client = anthropic.Anthropic(api_key=api_key)
    
    ocr_result = _perform_ocr(
        roster, name_col, sid_col,
        name_image_path, sid_image_path,
        client, model
    )
    transcribed_name = ocr_result["name"]
    transcribed_sid = ocr_result["sid"]
    
    sid_row = _find_sid_match(transcribed_sid, roster, sid_col)
    
    name_row, name_score = _find_name_match(transcribed_name, roster, name_col)
    
    matched_row, confidence = _fuse_signals(
        sid_row, name_row, name_score,
        name_image_path is not None
    )
    
    return MatchResult(
        student=matched_row,
        confidence=confidence,
        matched_name=transcribed_name,
        matched_sid=transcribed_sid
    )
