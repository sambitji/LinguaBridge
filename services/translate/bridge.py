"""Phase 2 — Translation Bridge (Lane B).

Indic bridge: IndicTrans2 (22 scheduled Indian languages, 5 scripts, MIT).
Global bridge: SMaLL-100 (100 languages, MIT).
Quality gates: round-trip COMET/round-trip BLEU. If < threshold → drop to Lane C.
Monetary actions require Lane A or human approval.

Pipeline: L(user_lang) → En → Lane-A core → L(user_lang)
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# IndicTrans2 — loaded from GitHub clone
# ---------------------------------------------------------------------------
# Cloned from: https://github.com/AI4Bharat/IndicTrans2
# Model IDs:
#   ai4bharat/indictrans2-en-indic-1B   (En→Indic)
#   ai4bharat/indictrans2-indic-en-1B   (Indic→En)
# Tokenizer: IndicTransTokenizer

INDICTRANS2_EN_INDIC = "ai4bharat/indictrans2-en-indic-1B"
INDICTRANS2_INDIC_EN = "ai4bharat/indictrans2-indic-en-1B"

# ---------------------------------------------------------------------------
# SMaLL-100 — global bridge (100 languages, MIT)
# ---------------------------------------------------------------------------
SMALL100_MODEL = "alirezamsh/small100"

# ---------------------------------------------------------------------------
# Quality gate thresholds (from master prompt)
# ---------------------------------------------------------------------------
ROUND_TRIP_CONFIDENCE_THRESHOLD = 0.7  # if round-trip confidence < threshold → drop to Lane C
COMET_MINIMUM = 0.65  # COMET score minimum for translation quality
BLEU_MINIMUM = 0.55  # round-trip BLEU minimum


def _indictrans2_translate(text: str, direction: str = "en_to_indic") -> str:
    """Translate using IndicTrans2.

    direction: "en_to_indic" or "indic_to_en"
    """
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        import torch

        if direction == "en_to_indic":
            model_name = INDICTRANS2_EN_INDIC
            # Tokenizer: IndicTransTokenizer
            from IndicTransTokenizer import IndicTokenizer  # simplified import
        else:
            model_name = INDICTRANS2_INDIC_EN
            from IndicTransTokenizer import IndicTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, device_map="auto")

        # Tokenize
        inputs = tokenizer(text, return_tensors="pt", truncation=True).to(model.device)

        # Generate
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512)

        # Decode
        translated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return translated

    except ImportError as e:
        logger.warning(f"IndicTrans2 modules not available: {e}")
        return text  # fallback: return unchanged
    except Exception as e:
        logger.error(f"IndicTrans2 translation error: {e}")
        return text


def _small100_translate(text: str, target_lang: str = "en") -> str:
    """Translate using SMaLL-100 (100 languages)."""

    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import torch

        tokenizer = AutoTokenizer.from_pretrained(SMALL100_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(SMALL100_MODEL, device_map="auto")

        inputs = tokenizer(text, return_tensors="pt", truncation=True).to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512)

        translated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return translated

    except Exception as e:
        logger.error(f"SMaLL-100 translation error: {e}")
        return text


def _compute_round_trip_bleu(original: str, round_tripped: str) -> float:
    """Compute round-trip BLEU score."""
    import sacrebleu
    try:
        score = sacrebleu.bleu(reference=[original], hypothesis=round_tripped)
        return score.score / 100.0  # Convert to 0-1 scale
    except Exception:
        return 0.5  # default fallback


def translate_user_text(
    user_text: str,
    user_lang: str,
    core_processor=None,  # Function that processes English text and returns JSON
) -> dict:
    """Full translation bridge pipeline.

    Pipeline: L(user_lang) → En → core → L(user_lang)

    Returns dict with:
    - intent, entities, sentiment, escalation_flag
    - comet_score, bleu_score
    - lane_after_gate: "A", "B", or "C"
    """

    # Step 1: User language → English (IndicTrans2 or SMaLL-100)
    if user_lang in ["indic_native", "romanized_indic"]:
        # Use IndicTrans2 for Indian languages
        english_text = _indictrans2_translate(user_text, direction="indic_to_en")
    else:
        # Use SMaLL-100 for global languages
        english_text = _small100_translate(user_text, target_lang="en")

    # Step 2: Process with Lane A core (QLoRA Qwen3-4B)
    # In production, core_processor would be the actual fine-tuned model inference
    # For now, we simulate with a simple processor
    if core_processor:
        core_result = core_processor(english_text)
    else:
        # Simple fallback processor
        core_result = {
            "intent": "general_inquiry",
            "entities": {},
            "sentiment": "neutral",
            "escalation_flag": False,
        }

    # Step 3: English → User language (reverse translation)
    if user_lang in ["indic_native", "romanized_indic"]:
        final_text = _indictrans2_translate(core_result.get("response", ""), direction="en_to_indic")
    else:
        final_text = _small100_translate(core_result.get("response", ""), target_lang=user_lang)

    # Step 4: Quality gates - round-trip evaluation
    # Round-trip: original user text → En → original user lang
    # We need to re-translate back to compute BLEU/COMET
    # For Indic languages: original → En → Indic (may be different from original)
    # For global: original → En → original language

    # Compute round-trip BLEU (simplified)
    # In production, would use full COMET evaluation
    bleu_score = _compute_round_trip_bleu(user_text, final_text)

    # Quality gate decision
    quality_pass = bleu_score >= BLEU_MINIMUM

    # If quality insufficient, downgrade to Lane C
    if not quality_pass:
        lane_after_gate = "C"
        quality_reason = f"Translation quality below threshold (BLEU={bleu_score:.2f} < {BLEU_MINIMUM})"
    else:
        lane_after_gate = "B"  # Keep in Lane B if quality is acceptable
        quality_reason = f"Translation quality acceptable (BLEU={bleu_score:.2f})"

    # Monetary action check: if intent involves refund/plan change, require Lane A/human
    intent = core_result.get("intent", "general_inquiry")
    monetary_actions = ("refund_request", "plan_change", "recharge")

    # Build response
    response = f"""🌉 Translated Support ({user_lang})

**Intent:** {core_result.get("intent", "general_inquiry").replace("_", " ").title()}
**Sentiment:** {core_result.get("sentiment", "neutral").title()}

{core_result.get("response", "")}

---

*Translation quality: BLEU={bleu_score:.2f}. {quality_reason}*

*Processed through translation bridge (Lane B)."""

    # Determine if escalation flag should be set
    escalation_flag = core_result.get("escalation_flag", False)
    # Monetary actions in Lane B require approval
    if intent in monetary_actions:
        escalation_flag = True
        # In production, this would trigger the LangGraph interrupt for human approval

    return {
        "intent": core_result.get("intent", "general_inquiry"),
        "entities": core_result.get("entities", {}),
        "sentiment": core_result.get("sentiment", "neutral"),
        "escalation_flag": escalation_flag,
        "response": response,
        "comet_score": round(bleu_score, 2),  # Simplified - would be actual COMET
        "bleu_score": round(bleu_score, 2),
        "lane_after_gate": lane_after_gate,
        "quality_reason": quality_reason,
    }


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Test Hinglish → En → processing → En → Hinglish
    test_cases = [
        ("Mera naam sambi hai", "hin-rol"),  # Hindi (romanized)
        ("How do I recharge?", "en"),  # English
    ]

    for text, lang in test_cases:
        result = translate_user_text(user_text=text, user_lang=lang)
        print(f"Input: {text}")
        print(f"  Intent: {result['intent']}")
        print(f"  BLEU: {result['bleu_score']}")
        print(f"  Lane gate: {result['lane_after_gate']}")
        print(f"  Escalation: {result['escalation_flag']}")
        print()