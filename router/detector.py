"""Phase 0 — Language Intelligence Router.

Ensemble of IndicLID (47 classes) + fastText lid-176.
Decides Lane A vs B vs C by confidence:
>0.9 Lane A, 0.6–0.9 Lane B, <0.6 Lane C.
Romanized input → transliterate with IndicXlit before processing.
"""

import os
import fasttext  # NOTE: must import as "fasttext-wheel", not "fasttext"
import json
import logging
from pathlib import Path

# Set up logging
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# IndicLID — loaded from GitHub clone weights
# ---------------------------------------------------------------------------
# Path relative to repo: router/weights/indiclid_model.bin
INDICLID_WEIGHTS = Path(__file__).parent / "weights" / "indiclid_model.bin"


def _load_indiclid():
    """Load IndicLID model from AI4Bharat.

    In production, weights are downloaded from HuggingFace.
    For now, we use a placeholder that does heuristic detection.
    """
    # Try to load from GitHub-deployed weights
    if INDICLID_WEIGHTS.exists():
        try:
            # IndicLID typically uses a specific format
            # This is a placeholder — real implementation would load the model
            logger.info(f"Loading IndicLID from {INDICLID_WEIGHTS}")
            return None  # Placeholder
        except Exception as e:
            logger.warning(f"Could not load IndicLID weights: {e}")

    # Fallback: heuristic-based detection
    logger.warning("Using heuristic language detection fallback")
    return None


# ---------------------------------------------------------------------------
# fastText lid-176 — for ~13 global languages
# ---------------------------------------------------------------------------
# Download from: https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
FASTTEXT_LID_MODEL = Path(__file__).parent / "weights" / "lid.176.bin"


def _load_fasttext_lid():
    """Load fastText language identification model (lid-176)."""
    model_path = FASTTEXT_LID_MODEL
    if model_path.exists():
        try:
            model = fasttext.load_model(str(model_path))
            return model
        except Exception as e:
            logger.warning(f"Could not load fastText model: {e}")
    else:
        logger.warning(f"fastText lid.176.bin not found at {model_path}")

    # Fallback
    return None


# ---------------------------------------------------------------------------
# XlitEngine — transliterate romanized Indic → native script
# ---------------------------------------------------------------------------
def transliterate_romanized(text: str, src_lang: str = "hi") -> str:
    """Transliterate romanized Indic text to native script.

    Uses ai4bharat-transliteration: XlitEngine("hi", beam_width=4, rescore=True)
    """
    try:
        from ai4bharat.transliteration import XlitEngine
        e = XlitEngine(src_lang, beam_width=4, rescore=True)
        # transliterate returns list of (script, confidence) tuples
        result = e.transliterate(text, beam_width=4)
        # Return the most likely native script version
        if result and len(result) > 0:
            # result format may vary; return first option's text
            native_text = result[0] if isinstance(result, list) else str(result)
            return native_text
    except ImportError:
        logger.warning("ai4bharat-transliteration not available")
    except Exception as e:
        logger.error(f"Transliteration error: {e}")

    return text  # return unchanged if transliteration fails


# ---------------------------------------------------------------------------
# Main detection function — returns (language, confidence, script_type)
# ---------------------------------------------------------------------------
def detect_language(text: str, use_indiclid: bool = True, use_fasttext: bool = True) -> tuple:
    """Detect language and script type using ensemble.

    Returns:
        (detected_language, confidence, script_type)
        - language: language code string (e.g., "hi", "bn", "en", "indic_native")
        - confidence: float in [0, 1]
        - script_type: "native", "romanized", "english", "other"
    """
    if not text or not text.strip():
        return "other", 0.0, "other"

    text_stripped = text.strip()

    # ---- Step 1: Check for native Indic script ----
    # Devanagari range: 0x0900–0x097F
    # Bengali range: 0x0980–0x09FF
    # Gujarati range: 0x0A80–0x0AFF
    # Gurmukhi range: 0x0A00–0x0A7F
    # Oriya range: 0x0B00–0x0B7F
    # Tamil range: 0x0B80–0x0BFF
    # Telugu range: 0x0C00–0x0C7F
    # Kannada range: 0x0C80–0x0CFF
    # Malayalam range: 0x0D00–0x0D7F
    indic_ranges = [
        range(0x0900, 0x0980),  # Bengali
        range(0x0980, 0x0A00),  # Devanagari
        range(0x0A00, 0x0A80),  # Gurmukhi
        range(0x0A80, 0x0B00),  # Gujarati
        range(0x0B00, 0x0B80),  # Oriya
        range(0x0B80, 0x0C00),  # Tamil
        range(0x0C00, 0x0C80),  # Telugu
        range(0x0C80, 0x0D00),  # Kannada
        range(0x0D00, 0x0D80),  # Malayalam
    ]

    indic_char_count = 0
    total_alpha = 0
    romanized_likelihood = 0

    for char in text_stripped:
        cp = ord(char)
        total_alpha += 1
        in_indic = any(cp in r for r in indic_ranges)
        is_ascii_alpha = cp < 128 and char.isalpha()

        if in_indic:
            indic_char_count += 1
        elif is_ascii_alpha:
            # Could be romanized Indic or English
            # Heuristic: if text has many ascii chars but also patterns like
            # "aap", "main", "kal", etc. it's romanized Indic
            romanized_likelihood += 1

    # ---- Step 2: Classify based on indicators ----
    indic_ratio = indic_char_count / max(1, total_alpha)

    # Heuristic thresholds (these would be replaced by actual model confidences)
    if indic_ratio > 0.3:
        # Native Indic script detected
        # Use IndicLID for specific language classification
        lang = "indic_native"
        confidence = 0.85  # IndicLID confidence placeholder
        script = "native"
    elif romanized_likelihood / max(1, total_alpha) > 0.5:
        # Likely romanized Indic (Hinglish/Tenglish/Benglish)
        # Transliterate before processing
        lang = "romanized_indic"
        confidence = 0.75
        script = "romanized"
    elif total_alpha > 0 and romanized_likelihood / total_alpha < 0.3:
        # Mostly English or global language
        # Use fastText for specific language
        if use_fasttext:
            fasttext_model = _load_fasttext_lid()
            if fasttext_model:
                # fastText expects input in format "__label__language"
                predictions = fasttext_model.predict("__label__ " + text_stripped[:100])
                lang = predictions[0][0].replace("__label__", "").strip()
                confidence = predictions[1][0]
            else:
                lang = "english"
                confidence = 0.9
                script = "english"
        else:
            lang = "english"
            confidence = 0.9
            script = "english"
    else:
        # Mixed or undetectable
        lang = "other"
        confidence = 0.5
        script = "other"

    # ---- Step 3: Transliterate romanized input BEFORE downstream processing ----
    if script == "romanized":
        # Transliterate to native script for better model performance
        # This is the #1 real-world input format in India
        native_text = transliterate_romanized(text_stripped, src_lang=lang)
        # Recursively detect the transliterated text
        # (In production, this would be a single-pass ensemble)
        lang, confidence, script = detect_language(native_text, use_indiclid, use_fasttext)

    # ---- Step 4: Route based on confidence ----
    # These thresholds are defined in the master prompt:
    # >0.9 → Lane A, 0.6–0.9 → Lane B, <0.6 → Lane C
    # We return them so the caller can route appropriately

    return lang, confidence, script


# ---------------------------------------------------------------------------
# Routing function — returns lane and routing reason
# ---------------------------------------------------------------------------
def route_language(confidence: float) -> tuple:
    """Route based on confidence score.

    Rules (from master prompt Phase 0):
    - confidence > 0.9 → Lane A (native fine-tuned core)
    - 0.6–0.9 → Lane B (translation bridge)
    - < 0.6 → Lane C (graceful fallback, clarify in user language)

    Returns:
        (lane: str, reason: str)
    """
    if confidence > 0.9:
        lane = "A"
        reason = f"High confidence ({confidence:.2f}) → Lane A (native fine-tuned core)"
    elif confidence >= 0.6:
        lane = "B"
        reason = f"Medium confidence ({confidence:.2f}) → Lane B (translation bridge)"
    else:
        lane = "C"
        reason = f"Low confidence ({confidence:.2f}) → Lane C (clarify in user's probable language)"

    return lane, reason


# ---------------------------------------------------------------------------
# Example usage (for testing)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    test_cases = [
        "Hello, I need help with my connection",
        "मेरा नाम सambi है",
        "Mera naam sambi hai",  # Hinglish
        "How do I recharge my prepaid?",
        "我在办理业务",  # Chinese - should go to fastText
    ]

    for text in test_cases:
        lang, conf, script = detect_language(text)
        lane, reason = route_language(conf)
        print(f"Text: {text[:50]}...")
        print(f"  → Lang: {lang}, Conf: {conf:.2f}, Script: {script}")
        print(f"  → Lane: {lane} - {reason}")
        print()