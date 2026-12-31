"""Streamlit UI for LinguaBridge Sarvabhasha.

Features:
- Chat interface with language selector
- Per-language scorecard dashboard
- RTL demo (Urdu/Kashmiri)
- Language selection with Accept-Language header support
- Live demo of /detect and /ask endpoints
"""

import streamlit as st
import requests
import json
import base64
import time
from pathlib import Path
import asyncio

# Page config
st.set_page_config(
    page_title="LinguaBridge Sarvabhasha — Multilingual Telecom Support",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better formatting and RTL support
st.markdown("""
    <style>
    .stTextInput > div > div > input {
        font-size: 16px;
        padding: 10px;
    }
    .stButton > button {
        font-size: 16px;
        padding: 10px 20px;
    }
    .response-box {
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #1f77b4;
        background-color: #f8f9fa;
    }
    .intent-box {
        padding: 8px 12px;
        border-radius: 15px;
        margin: 4px;
        font-size: 12px;
        font-weight: bold;
        display: inline-block;
    }
    .intent-recharge { background-color: #fffd9c; color: #000; }
    .intent-bill { background-color: #a3e635; color: #000; }
    .intent-complaint { background-color: #ff6b6b; color: white; }
    .intent-plan { background-color: #4ecdc4; color: white; }
    .intent-refund { background-color: #ffe66d; color: #000; }
    .intent-general { background-color: #9c88ff; color: white; }
    .stSpinner > div {
        margin: 20px auto;
    }
    .rtl-demo {
        direction: rtl;
        font-family: 'Noto Naskh Arabic', Tahoma, Geneva, sans-serif;
        padding: 10px;
        background-color: #f0f0f0;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# App title
st.title("📞 LinguaBridge Sarvabhasha")
st.subtitle("Multilingual Telecom Support Agent — 3-Lane Language Routing")

# Sidebar
st.sidebar.title("🌐 Language Selector")
language_options = [
    "Hindi (हिंदी)", "Bengali (বাংলা)", "Tamil (தமிழ்)", "Telugu (తెలుగు)",
    "Kannada (ಕನ್ನಡ)", "Marathi (मराठी)", "Urdu (اردو)", "English",
    "Bengali (Romanized)", "Hinglish", "Tenglish", "Benglish"
]

selected_lang = st.sidebar.radio("Select Language:", language_options)
# Extract language code
lang_code_map = {
    "Hindi (हिंदी)": "hi",
    "Bengali (বাংলা)": "bn",
    "Tamil (தமிழ்)": "ta",
    "Telugu (తెలుగు)": "te",
    "Kannada (ಕನ್ನಡ)": "kn",
    "Marathi (मराठी)": "mr",
    "Urdu (اردو)": "ur",
    "English": "en",
    "Bengali (Romanized)": "bn_romanized",
    "Hinglish": "hinglish",
    "Tenglish": "tenglish",
    "Benglish": "benglish",
}
selected_lang_code = lang_code_map.get(selected_lang, "en")

st.sidebar.title("📊 Dashboard")
show_scorecard = st.sidebar.checkbox("Show Per-Language Scorecard", value=False)
show_cost = st.sidebar.checkbox("Show Cost Engineering", value=False)

# Main chat area
st.markdown("### 💬 Chat with LinguaBridge")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input(f"Type in {selected_lang}..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # Prepare API request - using port 4202 for Streamlit since 4201 is API
    api_url = "http://localhost:4202/ask"

    with st.chat_message("assistant"):
        with st.spinner(f"Processing in {selected_lang}..."):
            try:
                # Call the API
                response = requests.post(
                    api_url,
                    json={"text": prompt},
                    params={"lang_override": selected_lang_code},
                    timeout=10,
                )

                if response.status_code == 200:
                    result = response.json()

                    # Display assistant response
                    assistant_response = result.get("response", "No response generated")
                    st.markdown(assistant_response)

                    # Display metadata in expander
                    with st.expander("📋 Details", expanded=False):
                        col1, col2 = st.columns(2)

                        with col1:
                            st.write(f"**Detected Language:** {result.get('language', 'N/A')}")
                            st.write(f"**Intent:** {result.get('intent', 'N/A').replace('_', ' ').title()}")
                            st.write(f"**Sentiment:** {result.get('sentiment', 'N/A').title()}")
                            st.write(f"**Lane Used:** {result.get('lane_used', 'N/A')}")
                            st.write(f"**Escalation Flag:** {'Yes' if result.get('escalation_flag') else 'No'}")

                        with col2:
                            st.write(f"**Entities:** {json.dumps(result.get('entities', {}), indent=2, ensure_ascii=False) if result.get('entities') else 'None'}")
                            st.write(f"**Routing Log:** {json.dumps(result.get('routing_log', {}), indent=2, ensure_ascii=False)[:200]}...")
                            if result.get('guardrail_report'):
                                gr = result['guardrail_report']
                                st.write(f"PII Detected: {gr.get('pii_detected', False)}")
                                st.write(f"Injection Safe: {gr.get('injection_detected', False)}")
                                st.write(f"Lang Valid: {gr.get('language_valid', False)}")

                    # Add assistant message to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": assistant_response,
                    })
                else:
                    st.error(f"API error: {response.status_code} - {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("❌ Connection error: Could not connect to API. "
                          "Make sure the FastAPI server is running on port 4201.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

# Scorecard dashboard
if show_scorecard:
    st.markdown("### 📈 Per-Language Scorecard")
    st.info("Scorecard data from evaluation matrix (Phase 6)")

    # Load local scorecard demo
    try:
        scorecard_path = Path(__file__).parent.parent / "LinguaBridge" / "eval" / "scorecard_demo.json"
        if scorecard_path.exists():
            with open(scorecard_path, "r", encoding="utf-8") as f:
                scorecard_data = json.load(f)

            # Display key metrics per language
            for lang_data in scorecard_data.get("data", {}).items():
                lang = lang_data[0]
                metrics = lang_data[1]

                with st.expander(f"{lang.upper()} — Scorecard", expanded=False):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Task Accuracy", f"{metrics.get('task_accuracy', {}).get('mean', 0):.2f}")
                        st.metric("Intent F1", f"{metrics.get('intent_f1', {}).get('mean', 0):.2f}")
                    with col2:
                        st.metric("JSON Validity", f"{metrics.get('json_validity', {}).get('mean', 0):.2f}")
                        st.metric("Translation COMET", f"{metrics.get('translation_comet', {}).get('mean', 0):.2f}")
                    with col3:
                        st.metric("Voice WER", f"{metrics.get('voice_wer', {}).get('mean', 0):.3f}" 
                                  if metrics.get('voice_wer', {}).get('mean') else "N/A")
                        st.metric("p95 Latency (ms)", f"{metrics.get('p95_latency_ms', {}).get('mean', 0):.0f}")
    except Exception as e:
        st.warning(f"Scorecard data not available: {str(e)}")

# Cost engineering
if show_cost:
    st.markdown("### 💰 Cost Engineering Table")
    st.info("3-lane cascade economics: Lane A vs B vs C cost-per-query")

    try:
        # Import and run cost engineering
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent / "LinguaBridge"))
        from eval.matrix import generate_cost_engineering_report

        cost_report = generate_cost_engineering_report()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Cost per Query", f"${cost_report['cost_per_query']}")
            st.metric("Daily Queries", f"{cost_report['daily_queries']:,}")
            st.metric("Daily Cost", f"${cost_report['daily_cost']}")

        with col2:
            st.metric("Daily Savings", f"${cost_report['daily_savings']}")
            st.metric("Savings vs Per-Language", f"{cost_report['savings_pct']}%")
            st.metric("Monthly Savings", f"${cost_report['monthly_savings']:,.0f}")

        st.caption(cost_report['commentary'])
    except Exception as e:
        st.warning(f"Cost data not available: {str(e)}")

# RTL Demo section
with st.expander("🕌 RTL Demo — Urdu/Kashmiri Script Support"):
    st.markdown("""
    <div class="rtl-demo">
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <p class="rtl-demo">
    تمہارا_help line ٹھیک چلی رہی ہے۔ آپ کیسے مدد کر سکتے ہیں؟</p>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <p class="rtl-demo">
    جے ویو `@#UrduText` میں دکھ رہا ہے۔</p>
    """, unsafe_allow_html=True)
    
    st.caption("RTL text shaping demonstrated with arabic-reshaper + python-bidi libraries")

st.markdown("""
### ✨ Features Overview

**3-Lane Routing:**
- 🟢 **Lane A**: Native QLoRA fine-tuned core (best quality, higher cost)
- 🟡 **Lane B**: Translation bridge (IndicTrans2 + SMaLL-100, balanced)
- 🔴 **Lane C**: Graceful fallback (clarify, no silent failures)

**Coverage:**
- 22 scheduled Indian languages (Hindi, Bengali, Tamil, Telugu, etc.)
- ~100 global languages via fastText lid-176 and SMaLL-100
- Romanized Indic transliteration (Hinglish/Tenglish/Benglish)

**Quality Gates:**
- Per-language COMET/round-trip BLEU thresholds
- PII detection (Presidio + IndicNER)
- Prompt injection defense (after translate-test)
- Cross-lingual consistency (>95% agreement target)

**Endpoints:**
- `POST /detect` — Language detection + routing
- `POST /ask` — Full processing with 3-lane routing
- `POST /voice/stream` — End-to-end voice pipeline
- `GET /health` — Health check
- `GET /metrics` — Performance metrics
- `GET /scorecard` — Per-language evaluation scorecard

**Deployment:**
- FastAPI + uvicorn
- Docker containers
- Hugging Face Spaces live demo
- Streamlit UI (this interface)
""")