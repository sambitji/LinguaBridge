#!/bin/bash
set -e

echo "=== LinguaBridge Setup Script ==="

# 1. Create Python 3.10 venv
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "Venv created."
else
    echo "Venv already exists."
fi

# Activate venv
source venv/bin/activate

# 2. Upgrade pip
pip install --upgrade pip setuptools wheel

# 3. Install core requirements
echo "Installing core requirements..."
pip install -r requirements-core.txt

# 4. Install training requirements
echo "Installing training requirements..."
pip install -r requirements-training.txt

# 5. Install translate requirements
echo "Installing translate requirements..."
pip install -r requirements-translate.txt

# 6. Install voice requirements
echo "Installing voice requirements..."
pip install -r requirements-voice.txt

# 7. Install eval requirements
echo "Installing eval requirements..."
pip install -r requirements-eval.txt

# 8. Install API requirements
echo "Installing API requirements..."
pip install -r requirements-api.txt

# 9. [GITHUB] Clone IndicLID
echo "Cloning IndicLID..."
if [ ! -d "IndicLID" ]; then
    git clone https://github.com/AI4Bharat/IndicLID.git
fi
cd IndicLID
# Download weights
python3 -c "
from huggingface_hub import hf_hub_download
import os
os.makedirs('weights', exist_ok=True)
hf_hub_download(
    repo_id='ai4bharat/IndicLID-FTN',
    filename='model_baseline_native.bin',
    local_dir='weights/'
)
print('IndicLID weights downloaded.')
"
cd ..

# 10. [GITHUB] Clone IndicTrans2
echo "Cloning IndicTrans2..."
if [ ! -d "IndicTrans2" ]; then
    git clone https://github.com/AI4Bharat/IndicTrans2.git
fi
cd IndicTrans2/huggingface_interface
# Installs IndicTransToolkit, used to translate assistant training targets.
bash install.sh
cd ../..

# 11. [GITHUB] Clone IndicConformer
echo "Cloning IndicConformer..."
if [ ! -d "IndicConformer" ]; then
    git clone https://github.com/AI4Bharat/IndicConformer.git
fi
cd IndicConformer
# Weights are at ai4bharat/indic-conformer-600m-multilingual
python3 -c "
from huggingface_hub import hf_hub_download
import os
os.makedirs('weights', exist_ok=True)
hf_hub_download(
    repo_id='ai4bharat/indic-conformer-600m-multilingual',
    filename='pytorch_model.bin',
    local_dir='weights/'
)
print('IndicConformer weights downloaded.')
"
cd ..

# 12. Install additional Python packages
echo "Installing additional packages..."
pip install ai4bharat-transliteration unbabel-comet sacrebleu rank-bm25 pymupdf jsonschema tenacity presidio-analyzer presidio-anonymizer spacy

# 13. Download spacy model
python3 -m spacy download en_core_web_sm

# 14. Post-install verification
echo ""
echo "=== Verification ==="
pip list | grep -E "torch|unsloth|langgraph|fastapi|transformers|peft|trl|bitsandbytes|accelerate|sentencepiece|indic-trans|SMaLL|parler|conformer|ragas|unbabel|sacrebleu|sentence-transformers|rank-bm25|presidio|spacy|langsmith"

echo ""
echo "=== LinguaBridge Sarvabhasha Setup Complete ==="
echo "Activate venv: source venv/bin/activate"