# How to Add a New Language in 1 Day

## Overview
Adding a new language to LinguaBridge can be done in approximately 1 day
following this runbook. The 3-lane architecture (Lane A / B / C) means you primarily
need to add Lane A data; the bridge and fallback will work with existing infrastructure.

## Prerequisites

### 1. Language Identification
- Determine if the language is one of the **22 scheduled Indian languages** or a **global language**
- Check if it uses **native script** (Devanagari, Bengali, etc.) or **romanized** format
- Identify the language code (ISO 639-1 or ISO 639-3)

### 2. Data Collection
Collect **500–1,000 curated telecom-support examples** in the target language.
Examples should cover these intents:
- Recharge/request
- Bill inquiry
- Complaint/issue
- Plan change
- Refund request
- Network/coverage issue
- General support

**Format each example as:**
```json
{
  "text": "<user_input_in_target_language>",
  "intent": "<canonical_english_intent_id>",
  "entities": {"key": "value"},
  "sentiment": "positive|neutral|negative"
}
```

### 2. System Prompt
Create a language-tagged system prompt with **canonical English intent IDs**.
Example for Hindi:
```
<|system|>You are a Jio telecom support agent speaking Hindi. 
You must output strict JSON with the following fields:
- "intent": "<canonical_english_intent_id>"
- "entities": {<key-value_pairs>}
- "sentiment": "positive|neutral|negative"  
- "escalation_flag": <true|false>
Only free-text response may be in Hindi. All field NAMES and ENUM VALUES 
must be canonical English IDs.</|system>
```

## Step-by-Step Implementation

### Step 1: Add Language to Configuration (15 minutes)

#### 1a. Update `configs/languages.json`
Add the language to the appropriate list:
```json
{
  "indian_scheduled": [
    "...existing languages...",
    "your_language_name"
  ],
  "count": 23,
  
  "global_major": [
    "...existing languages...",
    "your_language_name"
  ],
  ...
}
```

#### 1b. Update `router/detector.py` (if Indic language)
Add the language range to the Indic script detection heuristics:
```python
# Add to the indic_ranges list if not already present
# Example for a new Indian language:
range(0x0XXX, 0x0XXX),  # Your language script range
```

#### 1c. Add Language Code to API (5 minutes)
Update `api/main.py` language code mapping:
```python
LANG_CODE_MAP = {
    "...existing mappings...": "your_language_code",
    "your_language_name": "your_language_code",
}
```

### Step 2: Fine-Tune Lane A (2-3 hours)

#### 2a. Prepare Training Data
Format your 500-1,000 examples as a JSON/CSV file with columns:
- `prompt`: The system prompt + user message
- `completion`: The assistant response

#### 2b. Run QLoRA Fine-Tuning
```bash
cd LinguaBridge
source venv/bin/activate
python training/fine_tune.py your_language_code
```

**Training config (automatically applied):**
- Model: Qwen3-4B via Unsloth
- QLoRA: r=16, alpha=32, dropout=0.05
- Learning rate: 2e-4
- Epochs: 1-3 (start with 2)
- Loss: completion-only (mask user turns/prompts)
- Balanced sampling: English capped at ~20% of batches

#### 2c. Verify Fine-Tuning
```bash
python -c "
from training.fine_tune import load_base_model, configure_lora
model, tokenizer = load_base_model()
model = configure_lora(model)
print('Lane A model ready for', 'your_language_code')
"
```

### Step 3: Test Lane A Inference (15 minutes)

```bash
python -c "
from router.detector import detect_language, route_language

# Test with sample text
text = '<your sample text in the language>'
lang, confidence, script = detect_language(text)
lane, reason = route_language(confidence)
print(f'Detected: {lang}, Conf: {confidence:.2f}, Script: {script}')
print(f'Lane: {lane} - {reason}')
"
```

### Step 4: Add Translation Bridge Support (If Indic Language) (30 minutes)

For Indian languages, IndicTrans2 already covers 22 scheduled languages.
If your language is already in the list, no changes needed.
If it's a **new Indian language** not in IndicTrans2:

1. Add your language to the IndicTrans2 training data
2. Or use SMaLL-100 as the bridge (covers 100 languages globally)
3. Test round-trip translation quality (COMET/BLEU)

### Step 5: Run Guardrails Tests (15 minutes)

```bash
python -c "
from guardrails.guardrails import run_full_guardrail_check

text = '<test input in your language>'
result = run_full_guardrail_check(text, language='your_language_code')
print('Guardrails safe:', result['overall_safe'])
print('PII detected:', result.get('pii', {}).get('pii_detected', False))
print('Injection safe:', result.get('injection_detected', False))
print('Language valid:', result.get('language_valid', False))
"
```

### Step 6: Run Evaluation (30 minutes)

```bash
python -c "
from eval.matrix import PerLanguageScorecard, run_cross_lingual_consistency_test

# Record metrics
scorecard = PerLanguageScorecard()
scorecard.record('your_language_code', {
    'task_accuracy': 0.90,  # from your eval
    'intent_f1': 0.88,
    'json_validity': 0.95,
    'translation_comet': 0.82,
    'voice_wer': 0.15,
    'p95_latency_ms': 2500,
    'cost_per_query': 0.03,
    'examples_processed': 500,
})

# Export
scorecard.export_json('eval/scorecard_<lang>.json')

# Cross-lingual consistency
test_scenarios = [{'scenario': 'Main recharge karo', 'expected_intent': 'recharge_request'}]
result = run_cross_lingual_consistency_test(test_scenarios, 
                                            languages=['your_language_code', 'en'])
print(f'Cross-lingual agreement: {result[\"overall_agreement_pct\"]}%')
print(f'Meets 95% target: {result[\"meets_target\"]}')
"
```

### Step 7: Update Cost Engineering (5 minutes)

Update the cost coefficients in `eval/matrix.py` if your language
has notably different inference costs:

```python
COST_TABLE = {
    ...existing entries...,
    'your_language_code': {
        'lane_a_cost_per_query': 0.08,  # may vary
        ...
    },
}
```

### Step 8: Add to Evaluation Matrix (10 minutes)

Ensure your language appears in `eval/matrix.py`:
- `LANGUAGE_CODES` list
- Test coverage in `test_router.py`
- Cross-lingual consistency tests

## Timeline Summary

| Phase | Time | Key Deliverable |
|-------|------|-----------------|
| **Config & Data** | ~45 min | Language in configs, 500-1K examples |
| **Lane A Fine-Tune** | 2-3 hrs | QLoRA model checkpoint |
| **Inference Test** | 15 min | Detection + routing works |
| **Guardrails** | 15 min | PII + injection checks pass |
| **Evaluation** | 30 min | Scorecard + consistency test |
| **Finalization** | 20 min | Cost + matrix updates |
| **TOTAL** | **~4-5 hours** | **Language ready for production** |

## Adding a Truly New Language (Not in Any Existing List)

If the language is completely new to the system (not Indic, not in the 100 global):

1. **Script detection**: Add Unicode range to `router/detector.py`
2. **Language model**: QLoRA fine-tune on Qwen3-4B (Apache 2.0 licensed)
3. **Translation**: Either add to IndicTrans2 or use SMaLL-100
4. **Guardrails**: IndicNER extension for PII (11 languages supported out-of-box,
   add XLM-R NER for others)
5. **Evaluation**: Run all metric checks and add to scorecard

The 3-lane architecture means even for exotic languages, Lane B (translation bridge)
provides immediate functionality while Lane A is being developed.

## Troubleshooting

### Common Issues

1. **Low detection confidence** (<0.6 → Lane C)
   - Ensure sufficient Indic script characters in training data
   - Check Unicode range coverage
   - May need transliteration support for romanized input

2. **Poor translation quality** (Lane B → Lane C downgrade)
   - Check round-trip BLEU/COMET scores
   - Add more parallel corpora
   - Consider SMaLL-100 instead of IndicTrans2 for this language

3. **Guardrail failures**
   - Extend IndicNER or XLM-R NER to cover your language
   - Adjust heuristic patterns in `guardrails/guardrails.py`
   - Ensure injection patterns cover your language's common attack phrases

4. **Cross-lingual consistency < 95%**
   - Verify intent/entity extraction is truly language-agnostic
   - Check that canonical English IDs are used consistently
   - Add more test scenarios in diverse languages

### Quick Verification Checklist

Before declaring a language "ready," verify:

- [ ] Language detected correctly (IndicLID + fastText ensemble)
- [ ] Routes to correct lane (A > 0.9, B 0.6-0.9, C < 0.6)
- [ ] Romanized input transliterates to native script
- [ ] Lane A inference produces valid JSON with canonical English IDs
- [ ] Lane B translation bridge works (COMET/BLEU above threshold)
- [ ] Lane C clarifies without failing silently
- [ ] PII detection works for your language
- [ ] Prompt injection caught in canonical English form
- [ ] Cross-lingual consistency > 95% for same scenarios
- [ ] Cost per query recorded for economics table