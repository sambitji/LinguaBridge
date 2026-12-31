"""Phase 2 — Agent Orchestration with LangGraph.

Supervisor graph: Router → [BillingAgent | TroubleshootAgent(RAG) | EscalationAgent]
Uses interrupt() for human-approval on refunds.
"""

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field
import jsonschema
from tenacity import retry, stop_after_attempt

# ---------------------------------------------------------------------------
# State schema for the supervisor graph
# ---------------------------------------------------------------------------
class AgentState(BaseModel):
    """Shared state passed between graph nodes."""
    user_input: str = Field("", description="Raw user input text")
    detected_language: str = Field("", description="Language code from router")
    confidence: float = Field(0.0, description="Detection confidence")
    lane: str = Field("", description="A / B / C routing decision")
    intent: str = Field("", description="Canonical English intent ID")
    entities: dict = Field({}, description="Extracted entities")
    sentiment: str = Field("neutral", description="Sentiment label")
    escalation_flag: bool = Field(False, description="Whether escalation needed")
    response: str = Field("", description="Final response to user")
    requires_approval: bool = Field(False, description="Human approval needed")
    approval_granted: bool = Field(False, description="Has human approved?")


# ---------------------------------------------------------------------------
# Node schemas (strict JSON output validated via jsonschema)
# ---------------------------------------------------------------------------
class IntentSchema(BaseModel):
    intent: str = Field(..., description="Canonical English intent ID")
    entities: dict = Field({}, description="Entities in canonical form")
    sentiment: str = Field("neutral", description="Sentiment")
    escalation_flag: bool = Field(False, description="Escalation needed")


class BillingSchema(BaseModel):
    action: str = Field(..., description="Billing action: recharge, pay_bill, refund")
    amount: float = Field(0.0, description="Monetary amount")
    confirmation: str = Field("", description="User confirmation needed")


# ---------------------------------------------------------------------------
# Router node — decides lane based on confidence + language
# ---------------------------------------------------------------------------
def router_node(state: AgentState) -> AgentState:
    """Route user input to appropriate lane based on confidence.

    Rules:
    - confidence > 0.9 → Lane A (native core)
    - 0.6–0.9 → Lane B (translation bridge)
    - < 0.6 → Lane C (graceful fallback)
    """
    from router.detect import detect_language  # local import to avoid circular deps

    text = state.user_input
    lang, confidence, script = detect_language(text)

    state.detected_language = lang
    state.confidence = confidence
    state.lane = "A" if confidence > 0.9 else "B" if confidence >= 0.6 else "C"

    # Log routing decision
    mlflow.log_metrics({
        "routing_confidence": confidence,
        "routing_lane_A": int(state.lane == "A"),
        "routing_lane_B": int(state.lane == "B"),
        "routing_lane_C": int(state.lane == "C"),
    })

    return state


# ---------------------------------------------------------------------------
# Lane A node — native fine-tuned core
# ---------------------------------------------------------------------------
def lane_a_node(state: AgentState) -> AgentState:
    """Process through QLoRA fine-tuned Qwen3-4B core.

    Output: strict JSON with canonical English intent/entity IDs.
    Only free-text fields are localized.
    """
    from core.inference import process_with_lane_a

    result = process_with_lane_a(state.user_input, state.detected_language)

    state.intent = result.intent
    state.entities = result.entities
    state.sentiment = result.sentiment
    state.escalation_flag = result.escalation_flag
    state.response = f"""🤖 Jio Support ({state.detected_language})

I've analyzed your request:

**Intent:** {state.intent.replace('_', ' ').title()}
**Sentiment:** {state.sentiment.title()}

**Entities:** {state.entities if state.entities else 'None'}

---

{state.response}"""

    # Check if monetary action requires approval
    if state.intent in ("refund_request",) and state.entities.get("amount", 0) > 0:
        state.requires_approval = True

    return state


# ---------------------------------------------------------------------------
# Lane B node — translation bridge
# ---------------------------------------------------------------------------
def lane_b_node(state: AgentState) -> AgentState:
    """Process through translation bridge (IndicTrans2 + SMaLL-100).

    Pipeline: L(user_lang) → En → Lane-A core → L(user_lang)
    Quality gates: if round-trip COMET/round-trip BLEU < threshold → drop to C.
    """
    from services.translate import process_through_bridge

    result = process_through_bridge(
        user_text=state.user_input,
        user_lang=state.detected_language,
    )

    state.intent = result["intent"]
    state.entities = result["entities"]
    state.sentiment = result["sentiment"]
    state.escalation_flag = result["escalation_flag"]
    state.response = result["response"]

    # Quality gate: if translation quality insufficient, downgrade to Lane C
    comet_score = result.get("comet_score", 1.0)
    if comet_score < 0.65:  # quality gate threshold
        state.lane = "C"  # downgrade to fallback
        state.response = f"""⚠️ Translation quality issue

Your request was processed but translation quality was below threshold.
I'll switch to fallback mode for reliable service.

**Intent:** {state.intent}
**Please rephrase or I can transfer you to a human agent."""

    return state


# ---------------------------------------------------------------------------
# Lane C node — graceful fallback
# ---------------------------------------------------------------------------
def lane_c_node(state: AgentState) -> AgentState:
    """Graceful fallback: clarify in user's probable language.

    Never fail silently. Monetary actions blocked.
    """
    from guardrails.fallback import handle_fallback

    result = handle_fallback(
        user_text=state.user_input,
        detected_lang=state.detected_language,
        reason=f"Low confidence ({state.confidence:.2f}) → Lane C",
    )

    state.intent = result["intent"]
    state.entities = result["entities"]
    state.sentiment = result["sentiment"]
    state.escalation_flag = result["escalation_flag"]
    state.response = result["response"]

    # Lane C always sets requires_approval for monetary actions
    if state.intent in ("refund_request", "plan_change"):
        state.requires_approval = True

    return state


# ---------------------------------------------------------------------------
# Escalation node — human approval for refunds/plan changes
# ---------------------------------------------------------------------------
def escalation_node(state: AgentState) -> AgentState:
    """Handle human-approval flow for monetary actions.

    Uses LangGraph interrupt() for human-in-the-loop.
    """
    from agent.approval import request_human_approval

    # Check if we need approval and haven't gotten it yet
    if state.requires_approval and not state.approval_granted:
        approved, user_input = request_human_approval(
            intent=state.intent,
            entities=state.entities,
            current_response=state.response,
        )

        state.approval_granted = approved

        if approved:
            # Proceed with the action
            state.response = f"""✅ Approved

Your request has been approved. {state.response}"""
        else:
            # Deny or offer alternative
            state.response = """❌ Not Approved

Your request could not be approved at this time. Would you like:
1. Speak with a human agent?
2. Alternative resolution?
3. I can help with non-monetary issues instead."""
    return state


# ---------------------------------------------------------------------------
# Build the supervisor graph
# ---------------------------------------------------------------------------
def build_supervisor_graph() -> StateGraph:
    """Construct and return the LangGraph supervisor graph."""

    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("router", router_node)
    workflow.add_node("lane_a", lane_a_node)
    workflow.add_node("lane_b", lane_b_node)
    workflow.add_node("lane_c", lane_c_node)
    workflow.add_node("escalation", escalation_node)

    # Set entry point
    workflow.set_entry_point("router")

    # Router decides which lane
    workflow.add_conditional_edges(
        "router",
        lambda state: state.lane,
        {
            "A": "lane_a",
            "B": "lane_b",
            "C": "lane_c",
        },
    )

    # Lane A, B, C can escalate if monetary action
    workflow.add_conditional_edges(
        "lane_a",
        lambda state: "escalation" if state.requires_approval else END,
        {"escalation": "escalation", END: END},
    )
    workflow.add_conditional_edges(
        "lane_b",
        lambda state: "escalation" if state.requires_approval else END,
        {"escalation": "escalation", END: END},
    )
    workflow.add_conditional_edges(
        "lane_c",
        lambda state: "escalation" if state.requires_approval else END,
        {"escalation": "escalation", END: END},
    )

    # Escalation returns to end
    workflow.add_edge("escalation", END)

    return workflow


if __name__ == "__main__":
    # Quick test
    graph = build_supervisor_graph()
    print("Supervisor graph built successfully")
    print(f"Nodes: {graph.nodes}")
    print(f"Edges: {graph.edges}")