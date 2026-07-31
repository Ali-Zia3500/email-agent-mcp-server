from fastmcp import FastMCP
from langgraph.types import Command

from email_agent import app, get_gmail_service, fetch_unread_emails

mcp = FastMCP("email-agent")


@mcp.tool()
def check_unread_emails(max_results: int = 5) -> list[dict]:
    """Fetch unread emails and run them through classification + drafting.
    Returns a list of results — each either a final outcome (spam/promo/etc.,
    no draft) or a pending review (draft awaiting approval)."""

    service = get_gmail_service()
    email_states = fetch_unread_emails(service, max_results=max_results)

    outcomes = []
    for email_state in email_states:
        config = {"configurable": {"thread_id": email_state["email_id"]}}
        result = app.invoke(email_state, config)

        if "__interrupt__" in result:
            interrupt_data = result["__interrupt__"][0].value
            outcomes.append({
                "email_id": email_state["email_id"],
                "sender": email_state["sender_email"],
                "status": "pending_review",
                "classification": interrupt_data.get("classification"),
                "draft_response": interrupt_data.get("draft_response"),
            })
        else:
            outcomes.append({
                "email_id": email_state["email_id"],
                "sender": email_state["sender_email"],
                "status": "no_action_needed",
                "classification": result.get("classification"),
            })

    return outcomes


@mcp.tool()
def submit_review_feedback(email_id: str, feedback: str) -> dict:
    """Resume a paused email review. feedback should be 'approve', 'reject',
    or free-text instructions to revise the draft."""

    config = {"configurable": {"thread_id": email_id}}
    result = app.invoke(Command(resume={"feedback": feedback}), config)

    if "__interrupt__" in result:
        interrupt_data = result["__interrupt__"][0].value
        return {
            "status": "pending_review",
            "draft_response": interrupt_data.get("draft_response"),
        }
    else:
        return {
            "status": "done",
            "final_draft": result.get("draft_response"),
        }


if __name__ == "__main__":
    mcp.run()