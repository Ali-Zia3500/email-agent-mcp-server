import os
import pickle
from typing import TypedDict, Literal

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command, RetryPolicy
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from googleapiclient.discovery import build
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
import base64
from email.mime.text import MIMEText


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

load_dotenv(dotenv_path=r"C:\Users\HP\OneDrive\Desktop\LangGraph\.env")

assert os.getenv("GEMINI_API_KEY") is not None, (
    "GEMINI_API_KEY not found — check your .env file"
)

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class EmailClassification(TypedDict):
    intent: Literal["spam", "important", "promotional", "social", "updates"]
    urgency: Literal["high", "medium", "low"]
    topic: str
    summary: str


class EmailAgentState(TypedDict):
    email_content: str
    sender_email: str
    email_id: str

    classification: EmailClassification | None

    search_results: list[str] | None
    customer_history: list[str] | None

    draft_response: str | None

    messages: list[dict] | None


# ---------------------------------------------------------------------------
# Gmail connection
# ---------------------------------------------------------------------------

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
]

BASE_DIR = r"C:\Users\HP\OneDrive\Desktop\LangGraph"

def get_gmail_service():
    creds = None
    token_path = os.path.join(BASE_DIR, "token.pickle")
    creds_path = os.path.join(BASE_DIR, "credentials.json")

    if os.path.exists(token_path):
        with open(token_path, "rb") as f:
            creds = pickle.load(f)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(creds_path, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(token_path, "wb") as f:
            pickle.dump(creds, f)
    return build("gmail", "v1", credentials=creds)


def build_email_state(msg: dict) -> EmailAgentState:
    """Convert a raw Gmail message into EmailAgentState shape, using the full body."""
    headers = msg["payload"]["headers"]
    sender = next(h["value"] for h in headers if h["name"] == "From")
    body = get_email_body(msg["payload"])

    if not body.strip():
        body = msg.get("snippet", "")

    return {
        "email_content": body,
        "sender_email": sender,
        "email_id": msg["id"],
        "classification": None,
        "search_results": None,
        "customer_history": None,
        "draft_response": None,
    }


def fetch_unread_emails(service, max_results: int = 5) -> list[EmailAgentState]:
    """Fetch up to max_results unread emails, returning them in EmailAgentState shape."""
    results = service.users().messages().list(
        userId="me", labelIds=["INBOX", "UNREAD"], maxResults=max_results
    ).execute()
    messages = results.get("messages", [])

    email_states = []
    for m in messages:
        msg = service.users().messages().get(userId="me", id=m["id"]).execute()
        email_states.append(build_email_state(msg))

    return email_states


import base64


def get_email_body(payload: dict) -> str:
    """Extract the plain-text body from a Gmail message payload, handling multipart messages."""

    def decode_part(data: str) -> str:
        return base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")

    if payload.get("body", {}).get("data"):
        return decode_part(payload["body"]["data"])

    parts = payload.get("parts", [])
    for part in parts:
        if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
            return decode_part(part["body"]["data"])

    for part in parts:
        if part.get("parts"):
            nested = get_email_body(part)
            if nested:
                return nested

    return ""


import re

def extract_sender_name(sender_email: str) -> str:
    """Extract a display name from a 'Name <email>' formatted header, falling back to the email itself."""
    match = re.match(r'^"?([^"<]+)"?\s*<', sender_email)
    if match:
        return match.group(1).strip()
    return sender_email.split("@")[0]


def strip_subject_line(text: str) -> str:
    """Remove a leading 'Subject: ...' line if the LLM includes one despite instructions."""
    lines = text.strip().split("\n")
    if lines and lines[0].lower().startswith("subject:"):
        return "\n".join(lines[1:]).strip()
    return text

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def read_email(state: EmailAgentState) -> EmailAgentState:
    """Extract and parse the email content — first node, always runs."""
    return {
        "email_content": state["email_content"],
        "sender_email": state["sender_email"],
        "email_id": state["email_id"],
    }


def classify_intent(state: EmailAgentState) -> Command[Literal["draft_response", "__end__"]]:
    """Use the LLM to classify the email, then route based on the result."""

    structured_llm = llm.with_structured_output(EmailClassification)

    classification_prompt = f"""
    Analyze this email and classify it:

    Email: {state['email_content']}
    From: {state['sender_email']}

    Provide classification including intent, urgency, topic, and summary.
    """

    classification = structured_llm.invoke(classification_prompt)

    # Only "important" emails go on to get a drafted reply
    goto = "draft_response" if classification["intent"] == "important" else "__end__"

    return Command(
        update={"classification": classification},
        goto=goto,
    )


COMPANY_NAME = "ALI's Group of Companies"

def draft_response(state: EmailAgentState) -> dict:
    """Generate a reply for an important email."""

    classification = state.get("classification", {})
    customer_name = extract_sender_name(state["sender_email"])

    context_sections = []

    if state.get("search_results"):
        formatted_docs = "\n".join(f"- {doc}" for doc in state["search_results"])
        context_sections.append(f"Relevant documentation:\n{formatted_docs}")

    if state.get("customer_history"):
        context_sections.append(f"Customer info: {state['customer_history']}")

    draft_prompt = f"""
    Draft a reply to this email:
    {state['email_content']}

    Customer name: {customer_name}
    Company name: {COMPANY_NAME}
    Topic: {classification.get('topic', 'unknown')}
    Urgency: {classification.get('urgency', 'medium')}
    Summary: {classification.get('summary', '')}

    {chr(10).join(context_sections)}

    Guidelines:
    - Address the customer by their real name ({customer_name}), not a placeholder
    - Sign off using the company name ({COMPANY_NAME}), not a placeholder
    - Do NOT include a subject line — start directly with the greeting (e.g. "Dear ...")
    - Be professional and helpful
    - Address the sender's specific concern directly
    - Keep it concise
    """

    response = llm.invoke(draft_prompt)

    return {"draft_response": strip_subject_line(response.content)}



def human_review(state: EmailAgentState) -> Command[Literal["send_reply", "human_review", "__end__"]]:
    """Conversational review — accept feedback, revise, or approve/reject."""

    human_input = interrupt({
        "draft_response": state.get("draft_response", ""),
        "action": "Reply 'approve', 'reject', or give feedback to revise the draft.",
    })

    feedback = human_input.get("feedback", "").strip().lower()

    if feedback == "approve":
        return Command(update={}, goto="send_reply")
    elif feedback == "reject":
        return Command(update={}, goto="__end__")
    else:
        # Treat anything else as revision instructions
        revise_prompt = f"""
        Current draft:
        {state['draft_response']}

        The reviewer asked for this change: {feedback}

        Rewrite the draft accordingly. Keep it professional.
        """
        revised = llm.invoke(revise_prompt)
        return Command(
            update={"draft_response": revised.content},
            goto="human_review",  # loop back for another round of review
        )


def send_reply(state: EmailAgentState) -> dict:
    """Send the drafted reply as an actual email via Gmail API."""
    service = get_gmail_service()

    message = MIMEText(state["draft_response"])
    message["to"] = state["sender_email"]
    message["subject"] = f"Re: {state.get('classification', {}).get('topic', 'Your message')}"

    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

    sent = service.users().messages().send(
        userId="me",
        body={"raw": raw, "threadId": state.get("email_id")},
    ).execute()

    print(f"[SENT] Message ID: {sent['id']} to {state['sender_email']}")
    return {}

# ---------------------------------------------------------------------------
# Build and compile the graph
# ---------------------------------------------------------------------------

def build_graph():
    workflow = StateGraph(EmailAgentState)

    workflow.add_node("read_email", read_email)
    workflow.add_node("classify_intent", classify_intent,retry_policy=RetryPolicy(max_attempts=2,initial_interval=1.0))
    workflow.add_node("draft_response", draft_response,retry_policy=RetryPolicy(max_attempts=2,initial_interval=1.0))
    workflow.add_node("human_review", human_review)
    workflow.add_node("send_reply", send_reply,retry_policy=RetryPolicy(max_attempts=2,initial_interval=1.0))

    workflow.add_edge(START, "read_email")
    workflow.add_edge("read_email", "classify_intent")
    workflow.add_edge("draft_response", "human_review")
    workflow.add_edge("send_reply", END)

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


app = build_graph()


# ---------------------------------------------------------------------------
# Run: fetch a real unread email and process it through the agent
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    service = get_gmail_service()
    email_states = fetch_unread_emails(service, max_results=5)

    if not email_states:
        print("No unread emails found.")
    else:
        print(f"Found {len(email_states)} unread email(s).\n")

        for email_state in email_states:
            print("=" * 50)
            print("Processing:", email_state["sender_email"])

            config = {"configurable": {"thread_id": email_state["email_id"]}}
            result = app.invoke(email_state, config)

            if "__interrupt__" in result:
                print("\n--- Email needs review ---")
                interrupt_data = result["__interrupt__"][0].value
                print("Classification:", interrupt_data.get("classification"))
                print("---------------------------\n")

                while "__interrupt__" in result:
                    interrupt_data = result["__interrupt__"][0].value
                    print("Current draft:\n")
                    print(interrupt_data["draft_response"])
                    print()

                    feedback = input(
                        "Type 'approve' to send, 'reject' to discard, "
                        "or describe a change to revise, or 'skip' to move to next email: "
                    ).strip()

                    if feedback.lower() == "skip":
                        break

                    result = app.invoke(Command(resume={"feedback": feedback}), config)

                print("\nOutcome for this email:")
                print("Classification:", result.get("classification"))
            else:
                print("Classification:", result.get("classification"))
                print("Draft Response:", result.get("draft_response"))

            print()

        print("=" * 50)
        print("All unread emails processed.")