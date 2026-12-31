"""Offline tests: a fake model and a fake Gmail client, so nothing is sent for real."""

import base64
import email
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import email_agent as ea


class FakeLLM:
    def __init__(self, intent="important"):
        self.intent = intent
        self.prompts = []

    def with_structured_output(self, _schema):
        return SimpleNamespace(invoke=lambda prompt: {
            "intent": self.intent, "urgency": "high", "topic": "Invoice", "summary": "Asks about an invoice.",
        })

    def invoke(self, prompt):
        self.prompts.append(prompt)
        draft = "Subject: Re: Invoice\nDear Jane,\nThanks for writing.\nOur Team"
        if "reviewer asked" in prompt:
            draft = "Dear Jane,\nShorter reply.\nOur Team"
        return SimpleNamespace(content=draft)


class FakeGmail:
    def __init__(self):
        self.sent, self.marked_read = [], []

    def users(self):
        return self

    def messages(self):
        return self

    def send(self, userId, body):
        self.sent.append(body)
        return SimpleNamespace(execute=lambda: {"id": "sent-1"})

    def modify(self, userId, id, body):
        self.marked_read.append(id)
        return SimpleNamespace(execute=lambda: {})


def b64(text):
    return base64.urlsafe_b64encode(text.encode()).decode()


RAW = {
    "id": "msg-2",
    "threadId": "thread-1",
    "snippet": "snippet text",
    "payload": {
        "mimeType": "multipart/alternative",
        "headers": [
            {"name": "From", "value": '"Jane Doe" <jane@example.com>'},
            {"name": "Subject", "value": "Invoice question"},
            {"name": "Message-ID", "value": "<abc@mail.example.com>"},
        ],
        "parts": [{"mimeType": "text/html", "body": {"data": b64("<p>Hello <b>there</b></p><script>x</script>")}}],
    },
}


@pytest.fixture
def agent(monkeypatch):
    llm, gmail = FakeLLM(), FakeGmail()
    monkeypatch.setattr(ea, "_llm", llm)
    monkeypatch.setattr(ea, "get_gmail_service", lambda: gmail)
    graph = ea.build_graph(MemorySaver())
    return SimpleNamespace(llm=llm, gmail=gmail, graph=graph, config={"configurable": {"thread_id": "msg-2"}})


def test_build_email_state_reads_headers_and_html_body():
    state = ea.build_email_state(RAW)
    assert state["thread_id"] == "thread-1"
    assert state["message_id_header"] == "<abc@mail.example.com>"
    assert state["subject"] == "Invoice question"
    assert state["email_content"] == "Hello there"


def test_reply_is_threaded_with_original_subject():
    state = {**ea.build_email_state(RAW), "draft_response": "Hi"}
    body = ea.build_reply(state)
    msg = email.message_from_bytes(base64.urlsafe_b64decode(body["raw"]))
    assert body["threadId"] == "thread-1"
    assert msg["Subject"] == "Re: Invoice question"
    assert msg["In-Reply-To"] == "<abc@mail.example.com>"


def test_sender_name():
    assert ea.extract_sender_name('"Jane Doe" <jane@example.com>') == "Jane Doe"
    assert ea.extract_sender_name("jane@example.com") == "jane"


def test_review_shows_classification_and_clean_draft(agent):
    result = agent.graph.invoke(ea.build_email_state(RAW), agent.config)
    review = ea.pending_review(result)
    assert review["classification"]["intent"] == "important"
    assert not review["draft_response"].startswith("Subject:")


def test_revision_keeps_reviewer_wording_then_approve_sends_once(agent):
    agent.graph.invoke(ea.build_email_state(RAW), agent.config)
    result = agent.graph.invoke(Command(resume={"feedback": "Make it SHORTER"}), agent.config)
    assert "Make it SHORTER" in agent.llm.prompts[-1]
    assert ea.pending_review(result)["draft_response"].startswith("Dear Jane")

    result = agent.graph.invoke(Command(resume={"feedback": "Approve"}), agent.config)
    assert result["outcome"] == "sent"
    assert len(agent.gmail.sent) == 1


def test_reject_sends_nothing(agent):
    agent.graph.invoke(ea.build_email_state(RAW), agent.config)
    result = agent.graph.invoke(Command(resume={"feedback": "reject"}), agent.config)
    assert result["outcome"] == "rejected"
    assert agent.gmail.sent == []


def test_unimportant_email_ends_without_draft(agent, monkeypatch):
    monkeypatch.setattr(ea, "_llm", FakeLLM(intent="promotional"))
    result = agent.graph.invoke(ea.build_email_state(RAW), agent.config)
    assert ea.pending_review(result) is None
    assert result["outcome"] == "no_action"
    assert result["draft_response"] is None


def test_mcp_tools_mark_finished_emails_read_and_skip_duplicates(agent, monkeypatch):
    import mcp_server

    monkeypatch.setattr(mcp_server, "app", agent.graph)
    monkeypatch.setattr(mcp_server, "is_tracked", lambda eid: bool(agent.graph.get_state(ea.config_for(eid)).values))
    monkeypatch.setattr(mcp_server, "get_gmail_service", lambda: agent.gmail)
    monkeypatch.setattr(mcp_server, "fetch_unread_emails", lambda service, max_results: [ea.build_email_state(RAW)])
    check = getattr(mcp_server.check_unread_emails, "fn", mcp_server.check_unread_emails)
    submit = getattr(mcp_server.submit_review_feedback, "fn", mcp_server.submit_review_feedback)

    first = check()
    second = check()  # same unread email again: must not draft a second time
    assert first[0]["status"] == second[0]["status"] == "pending_review"
    assert len(agent.llm.prompts) == 1

    done = submit("msg-2", "approve")
    assert done["outcome"] == "sent" and agent.gmail.marked_read == ["msg-2"]
    assert submit("msg-2", "approve")["status"] == "error"


def test_review_survives_restart_with_sqlite(tmp_path, monkeypatch):
    """A draft waiting for review is still there after the process 'restarts'."""
    llm, gmail = FakeLLM(), FakeGmail()
    monkeypatch.setattr(ea, "_llm", llm)
    monkeypatch.setattr(ea, "get_gmail_service", lambda: gmail)
    monkeypatch.setattr(ea, "CHECKPOINT_DB", str(tmp_path / "checkpoints.sqlite"))
    config = {"configurable": {"thread_id": "msg-2"}}

    before = ea.build_graph(ea.make_checkpointer())
    before.invoke(ea.build_email_state(RAW), config)

    after = ea.build_graph(ea.make_checkpointer())  # new graph, new connection, same file
    assert after.get_state(config).next == ("human_review",)
    result = after.invoke(Command(resume={"feedback": "approve"}), config)
    assert result["outcome"] == "sent" and len(gmail.sent) == 1


def test_demo_runs_end_to_end_offline(capsys):
    import demo

    gmail = demo.run(auto="approve", live_ai=False)
    ea.set_gmail_service(None)
    ea.set_llm(None)
    out = capsys.readouterr().out
    assert len(gmail.sent) == 1                     # only the customer email gets a reply
    assert gmail.unread == {}                       # everything was marked as read
    assert "Re: Invoice #4821 charged twice" in out
    assert "Class:   spam" in out and "Class:   promotional" in out and "Class:   updates" in out
