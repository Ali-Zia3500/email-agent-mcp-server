"""MCP server exposing the email agent to Claude Desktop, Cursor, or any MCP client."""

from fastmcp import FastMCP
from langgraph.types import Command

from email_agent import (
    app,
    config_for,
    fetch_unread_emails,
    get_gmail_service,
    is_tracked,
    mark_as_read,
    pending_review,
)

mcp = FastMCP("email-agent")


def _finished(email_id: str, result: dict) -> dict:
    """Mark a finished email as read so it is not picked up again."""
    mark_as_read(get_gmail_service(), email_id)
    return {
        "email_id": email_id,
        "status": "done",
        "outcome": result.get("outcome"),
        "classification": result.get("classification"),
        "final_draft": result.get("draft_response"),
    }


@mcp.tool()
def check_unread_emails(max_results: int = 5) -> list[dict]:
    """Fetch unread emails, classify them, and draft replies for important ones.
    Each result is either done (no reply needed) or pending_review with a draft."""
    max_results = max(1, min(int(max_results), 20))
    service = get_gmail_service()

    outcomes = []
    for email_state in fetch_unread_emails(service, max_results=max_results):
        email_id = email_state["email_id"]
        config = config_for(email_id)

        if is_tracked(email_id):
            # Already started earlier: report its current draft instead of drafting again.
            snapshot = app.get_state(config)
            outcomes.append({
                "email_id": email_id,
                "sender": email_state["sender_email"],
                "subject": email_state["subject"],
                "status": "pending_review" if snapshot.next else "done",
                "classification": snapshot.values.get("classification"),
                "draft_response": snapshot.values.get("draft_response"),
            })
            continue

        result = app.invoke(email_state, config)
        review = pending_review(result)
        if review:
            outcomes.append({
                "email_id": email_id,
                "sender": email_state["sender_email"],
                "subject": email_state["subject"],
                "status": "pending_review",
                "classification": review["classification"],
                "draft_response": review["draft_response"],
            })
        else:
            outcomes.append({**_finished(email_id, result),
                             "sender": email_state["sender_email"],
                             "subject": email_state["subject"]})
    return outcomes


@mcp.tool()
def submit_review_feedback(email_id: str, feedback: str) -> dict:
    """Answer a pending review: 'approve' sends the reply, 'reject' discards it,
    anything else is treated as instructions to revise the draft."""
    config = config_for(email_id)
    if not app.get_state(config).next:
        return {
            "email_id": email_id,
            "status": "error",
            "message": "No review is waiting for this email. Run check_unread_emails first "
                       "(paused reviews are lost when the server restarts).",
        }

    result = app.invoke(Command(resume={"feedback": feedback}), config)
    review = pending_review(result)
    if review:
        return {"email_id": email_id, "status": "pending_review", "draft_response": review["draft_response"]}
    return _finished(email_id, result)


if __name__ == "__main__":
    mcp.run()
