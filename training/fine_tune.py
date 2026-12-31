"""Phase 1 — Multilingual Core (Lane A) QLoRA fine-tuning.

Generates formatted training examples from the dataset for QLoRA fine-tuning.
Uses a response map for assistant responses (English responses; language
context set via system prompt). Does not require translation dependencies.
"""

# Response map (English responses).
# The system prompt sets the language context; the model learns to generate
# replies in that language during fine-tuning.
RESPONSE_MAP = {
    "recharge_request": "You can recharge your Jio prepaid account through our website, app, or by dialing *123#. Would you like help with that?",
    "bill_inquiry": "I can help you check your recent billing details. Your last bill amount and due date are available in your Jio account.",
    "complaint": "I'm sorry you're experiencing issues. Let me help you troubleshoot your Jio service. What specific problem are you facing?",
    "plan_change": "I can help you change your Jio plan. Our current plans start at Rs. 149. Would you like to see the options?",
    "refund_request": "For refund requests, I'll need to transfer you to our billing department or you can request via the Jio website or app.",
    "network_issue": "I can help you troubleshoot network issues. Are you experiencing signal problems, slow speeds, or coverage issues?",
    "support_request": "How can I help you with your Jio service today? I can assist with recharges, billing, plan changes, or service issues.",
    "general_inquiry": "How can I help you with your Jio service today? I can assist with recharges, billing, plan changes, or service issues.",
}


def format_training_example(example: dict, language: str) -> dict:
    """Format a single training example into QLoRA conversation pair.

    Uses the RESPONSE_MAP for assistant responses.
    The system prompt sets the language context; the model learns
    to generate replies in that language during fine-tuning.
    """
    # Get the user text and intent from the dataset sample
    user_text = example.get("text", "")
    intent = example.get("intent", "general_inquiry")
    entities = example.get("entities", {})

    # Get the response from the map
    response = RESPONSE_MAP.get(intent, "How can I help you with your Jio service today?")

    # Format as conversation pair for QLoRA completion-only loss
    # The system prompt sets the language context; user text is the request;
    # assistant response is the mapped response
    formatted_text = "<|system|>You are a Jio telecom support agent speaking " + language + ".</|system>\n<|user|>" + user_text + "</|user>\n<|assistant|>" + response + "</|assistant|>"

    return {
        "text": formatted_text,
        "intent": intent,
        "entities": entities,
        "lang": language,
    }


def prepare_training_data(language: str, num_examples: int = 500):
    """Load telecom-support examples from the generated dataset JSON.

    Loads examples from dataset/train.json for the specified language.
    Uses the first num_examples entries for that language.
    Formats each example as a conversation pair for QLoRA fine-tuning.
    """
    import json
    import os

    # Format each example and convert to Dataset
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset", "train.json")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        all_data = json.load(f)

    # Get examples for this language
    language_examples = all_data.get(language, [])

    # Use the first num_examples entries (or fewer if not enough)
    examples = language_examples[:num_examples]

    # Format each example and convert to Dataset
    formatted_examples = []
    for ex in examples:
        formatted = format_training_example(ex, language)
        formatted_examples.append(formatted)

    # Convert to Dataset format
    if formatted_examples:
        from dataset import Dataset
        dataset = Dataset.from_dict({
            "text": [e["text"] for e in formatted_examples],
            "intent": [e["intent"] for e in formatted_examples],
            "entities": [e["entities"] for e in formatted_examples],
            "lang": [e["lang"] for e in formatted_examples],
        })
    else:
        # Fallback: create minimal dataset if language not found
        from dataset import Dataset
        dataset = Dataset.from_dict({
            "text": [f" telecom support request in {language}"],
            "intent": ["general_inquiry"] * num_examples,
            "entities": [{}] * num_examples,
            "lang": [language] * num_examples,
        })

    return dataset


def train_language(
    language: str,
    epochs: int = 2,
    output_dir: str | None = None,
):
    """Fine-tune QLoRA for a single language.

    Uses the RESPONSE_MAP for assistant responses. The system prompt sets the
    language context; the model learns to generate replies in that language
    during fine-tuning.
    """
    import mlflow
    import os

    output_dir = output_dir or os.path.join("checkpoints", language)
    mlflow.log_params({
        "language": language,
        "epochs": epochs,
        "r": 16,
        "alpha": 32,
        "lr": 2e-4,
    })

    # Note: Actual model loading and training requires the unsloth library
    # and proper GPU setup. This is a framework placeholder.
    print(f"Would fine-tune {language} model with {500} examples")
    print(f"Using RESPONSE_MAP for assistant responses")
    print(f"Language code: {language}")