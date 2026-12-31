"""Run the real agent end to end on a sample inbox, with no Gmail account needed.

    python demo.py                 # offline: a simple rule-based model, no API key
    python demo.py --live-ai       # use Gemini (needs GEMINI_API_KEY in .env)
    python demo.py --auto approve  # no prompts: answer every review with "approve"

Everything except Gmail is the real code: the same graph, parsing, review loop,
threaded reply and mark-as-read. Replies are printed instead of sent.
"""

import argparse
import base64
import email
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import email_agent as ea

INBOX = Path(__file__).resolve().parent / "demo" / "sample_inbox.json"


class FakeGmail:
    """Just enough of the Gmail API client: list, get, send and modify."""

    def __init__(self, emails: list[dict]):
        self.unread = {e["id"]: e for e in emails}
        self.sent = []

    def users(self):
        return self

    def messages(self):
        return self

    def list(self, userId, labelIds, maxResults):
        ids = list(self.unread)[:maxResults]
        return SimpleNamespace(execute=lambda: {"messages": [{"id": i} for i in ids]})

    def get(self, userId, id, format="full"):
        e = self.unread[id]
        body = base64.urlsafe_b64encode(e["body"].encode()).decode()
        msg = {
            "id": e["id"],
            "threadId": e["thread_id"],
            "snippet": e["body"][:100],
            "payload": {
                "mimeType": "text/plain",
                "headers": [
                    {"name": "From", "value": e["from"]},
                    {"name": "Subject", "value": e["subject"]},
                    {"name": "Message-ID", "value": f"<{e['id']}@mail.example.com>"},
                ],
                "body": {"data": body},
            },
        }
        return SimpleNamespace(execute=lambda: msg)

    def send(self, userId, body):
        self.sent.append(body)
        mime = email.message_from_bytes(base64.urlsafe_b64decode(body["raw"]))
        print("\n  >>> REPLY (printed, not sent)")
        print(f"      To:          {mime['To']}")
        print(f"      Subject:     {mime['Subject']}")
        print(f"      In-Reply-To: {mime['In-Reply-To']}   Thread: {body['threadId']}")
        return SimpleNamespace(execute=lambda: {"id": f"sent-{len(self.sent)}"})

    def modify(self, userId, id, body):
        self.unread.pop(id, None)
        return SimpleNamespace(execute=lambda: {})


class OfflineModel:
    """A tiny rule-based stand-in for Gemini, so the demo runs with no API key."""

    RULES = [
        ("spam", "low", ["won", "prize", "bank details", "lottery"]),
        ("promotional", "low", ["% off", "sale", "discount", "coupon", "unsubscribe"]),
        ("updates", "low", ["summary", "newsletter", "noreply", "notification"]),
    ]

    def with_structured_output(self, _schema):
        return SimpleNamespace(invoke=self._classify)

    def _classify(self, prompt: str) -> dict:
        email_text = prompt.split("<email>", 1)[-1].split("</email>", 1)[0]  # ignore the instructions
        text = email_text.lower()
        subject = next((l.split(":", 1)[1].strip() for l in prompt.splitlines() if l.startswith("Subject:")), "")
        for intent, urgency, words in self.RULES:
            if any(w in text for w in words):
                return {"intent": intent, "urgency": urgency, "topic": subject, "summary": f"Looks like {intent}."}
        urgent = any(w in text for w in ["refund", "charged twice", "urgent", "asap", "before"])
        return {"intent": "important", "urgency": "high" if urgent else "medium",
                "topic": subject, "summary": "A customer needs a reply."}

    def invoke(self, prompt: str):
        if "reviewer asked for this change:" in prompt:
            change = prompt.split("reviewer asked for this change:", 1)[1].split("\n", 1)[0].strip()
            draft = prompt.split("Current draft:", 1)[1].split("The reviewer asked", 1)[0].strip()
            if "short" in change.lower():
                parts = draft.split("\n\n")  # greeting, body, sign-off
                if len(parts) >= 3:
                    parts[1] = parts[1].split(". ")[0].rstrip(".") + "."
                draft = "\n\n".join(parts)
            return SimpleNamespace(content=draft + f"\n\n(revised: {change})")
        name = prompt.split("Recipient name:", 1)[1].split("\n", 1)[0].strip()
        return SimpleNamespace(content=(
            f"Dear {name},\n\n"
            "Thank you for letting us know. We are looking into this now and will update you "
            "as soon as we have checked the details.\n\n"
            f"Best regards,\n{ea.COMPANY_NAME}"
        ))


def run(auto: str | None, live_ai: bool) -> FakeGmail:
    logging.getLogger("email_agent").setLevel(logging.WARNING)  # keep the demo output clean
    gmail = FakeGmail(json.loads(INBOX.read_text(encoding="utf-8")))
    ea.set_gmail_service(gmail)
    if not live_ai:
        ea.set_llm(OfflineModel())
    graph = ea.build_graph(MemorySaver())

    print(f"Model: {'Gemini (' + ea.GEMINI_MODEL + ')' if live_ai else 'offline rules (no API key)'}")
    emails = ea.fetch_unread_emails(gmail, max_results=10)
    print(f"Unread emails: {len(emails)}\n")

    for state in emails:
        config = ea.config_for(state["email_id"])
        print("=" * 64)
        print(f"From:    {state['sender_email']}\nSubject: {state['subject']}")

        result = graph.invoke(state, config)
        review = ea.pending_review(result)
        c = (review or result)["classification"]
        print(f"Class:   {c['intent']} | urgency {c['urgency']}")

        while review:
            print("\n  Draft for review:\n" + "\n".join("  | " + l for l in review["draft_response"].splitlines()))
            answer = auto or input("\n  approve / reject / describe a change: ").strip()
            if auto:
                print(f"\n  Reviewer: {answer}")
            result = graph.invoke(Command(resume={"feedback": answer}), config)
            review = ea.pending_review(result)

        ea.mark_as_read(gmail, state["email_id"])
        print(f"Outcome: {result.get('outcome')}  (marked as read)\n")

    print("=" * 64)
    print(f"Done. Replies sent: {len(gmail.sent)}. Unread left: {len(gmail.unread)}.")
    return gmail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--auto", choices=["approve", "reject"], help="answer every review automatically")
    parser.add_argument("--live-ai", action="store_true", help="use Gemini instead of the offline model")
    args = parser.parse_args()
    run(args.auto, args.live_ai)
