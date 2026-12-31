# Email Triage Agent: LangGraph + Gmail + MCP

[![tests](https://github.com/Ali-Zia3500/email-agent-mcp-server/actions/workflows/tests.yml/badge.svg)](https://github.com/Ali-Zia3500/email-agent-mcp-server/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-purple)
![MCP](https://img.shields.io/badge/MCP-server-black)

An AI agent that reads unread Gmail, classifies each email, drafts replies for the important ones, and **sends nothing until a person approves it**. Use it in the terminal, or as an **MCP server** so you can review emails by chatting with Claude Desktop, Cursor or any MCP client.

**Try it in one command, with no Gmail account or API key:**
```bash
uv run python demo.py
```

## Why build this instead of using a chat connector?
Built-in AI connectors let a person chat with their inbox. This agent runs a **fixed, testable business process**:

- **Every email is classified with the same fields** (intent, urgency, topic, summary), using structured output.
- **Approval is enforced by the graph, not by a prompt.** The workflow stops at the review step, and there is no path to sending without `approve`.
- **The process is in code**, so it can be tested, logged, scheduled, and connected to a CRM or other tools.
- **MCP makes it portable:** the same tools work in any MCP client, so it isn't locked to one chatbot.

## How it works

```mermaid
flowchart LR
    A[Unread Gmail] --> B[read_email]
    B --> C{classify_intent<br/>Gemini, structured output}
    C -- spam / promo / social / updates --> Z[END<br/>mark as read]
    C -- important --> D[draft_response]
    D --> E{{human_review<br/>interrupt}}
    E -- describe a change --> E
    E -- reject --> Z
    E -- approve --> F[send_reply<br/>same thread]
    F --> Z
```

1. **Read:** unread emails are parsed into state: plain text, or HTML with tags removed, plus subject, thread ID and Message-ID.
2. **Classify:** Gemini returns a fixed schema. Only `important` emails continue.
3. **Draft:** a reply using the sender's real name and your company name.
4. **Review:** LangGraph `interrupt()` pauses the run. The reviewer can approve, reject, or ask for changes as many times as needed.
5. **Send:** the approved reply goes into the **original thread** (`Re:` subject, `In-Reply-To` and `References` headers).
6. **Finish:** the email is marked as read, so it is never handled twice.

## Engineering decisions

| Problem | Solution |
|---|---|
| A timeout after Gmail accepts a message could send a reply twice | The model steps retry with exponential backoff, but **sending never retries** |
| A paused review was lost when the server restarted | Graph state is saved to **SQLite**, so a waiting draft survives a restart |
| Checking the inbox again created a second draft | Emails already in progress are detected and reported, not drafted again |
| Text inside an email could try to instruct the model | Email content is wrapped in `<email>` tags and treated as data |
| Logs on stdout break MCP's stdio connection | All logs go to stderr |
| Expired or revoked Google tokens crashed the agent | It detects them and signs in again |

## Demo output
`uv run python demo.py --auto approve` runs the **real graph** on four sample emails (output shortened). Only Gmail is replaced with a fake inbox, and the model with simple offline rules.

```text
Model: offline rules (no API key)
Unread emails: 4

From:    Sara Khan <sara.khan@example.com>
Subject: Invoice #4821 charged twice
Class:   important | urgency high

  Draft for review:
  | Dear Sara Khan,
  |
  | Thank you for letting us know. We are looking into this now and will update
  | you as soon as we have checked the details.
  |
  | Best regards,
  | Our Team

  Reviewer: approve

  >>> REPLY (printed, not sent)
      To:          Sara Khan <sara.khan@example.com>
      Subject:     Re: Invoice #4821 charged twice
      In-Reply-To: <demo-001@mail.example.com>   Thread: thread-001
Outcome: sent  (marked as read)

From:    Mega Deals <offers@example.net>         Class: promotional  Outcome: no_action
From:    Prize Center <winner@example.org>       Class: spam         Outcome: no_action
From:    GitHub <noreply@example.com>            Class: updates      Outcome: no_action

Done. Replies sent: 1. Unread left: 0.
```

- **Revise interactively:** run `uv run python demo.py` and type a change, such as `make it shorter`.
- **Use real Gemini:** add `--live-ai`, with a key in `.env`.

## Use it with your Gmail

### 1. Install
```bash
uv sync
```

### 2. Gmail access
1. In [Google Cloud Console](https://console.cloud.google.com), create a project and enable the **Gmail API**.
2. Create an **OAuth client ID** of type *Desktop app*, and save it as `credentials.json` in this folder.
3. Under **Audience**, add your Google account as a test user.

The agent asks to read, send and modify (mark as read) your email.

### 3. Settings
Copy `.env.example` to `.env` and add a key from [Google AI Studio](https://aistudio.google.com/apikey):
```
GEMINI_API_KEY=your_key_here
COMPANY_NAME=Your Company
```

### 4. Run
```bash
uv run python email_agent.py     # review in the terminal
uv run python mcp_server.py      # or serve the MCP tools
```
The first run opens a browser for Google sign-in, and the token is saved as `token.json`.

> **Test with a spare Gmail account first.** Approved replies are sent for real.

### MCP tools
| Tool | What it does |
|---|---|
| `check_unread_emails(max_results)` | Classifies unread emails and returns drafts waiting for review |
| `submit_review_feedback(email_id, feedback)` | `approve`, `reject`, or instructions to revise |

**Claude Desktop:** add this to `claude_desktop_config.json` under `mcpServers`, then restart it and ask *"Check my unread emails"*:
```json
"email-agent": {
  "command": "C:/path/to/email-agent-mcp-server/.venv/Scripts/python.exe",
  "args": ["C:/path/to/email-agent-mcp-server/mcp_server.py"]
}
```

## Tests
```bash
uv run pytest
```
There are 10 offline tests with a fake model and a fake Gmail client. They cover parsing, threading, the approve, reject and revise paths, sending exactly once, no duplicate drafts, saved state across a restart, and the full demo. GitHub Actions runs them, and the demo, on every push.

## Project structure
```
email_agent.py        graph, nodes, Gmail helpers, terminal mode
mcp_server.py         MCP tools (FastMCP)
demo.py               end-to-end demo with a fake inbox and offline model
demo/sample_inbox.json
tests/                offline tests
email_agent.ipynb     original exploration notebook (older version of the code)
```

## Limitations
- One reply per email, and attachments are ignored.
- The offline demo model uses simple keyword rules. Real classification quality depends on Gemini.
- It doesn't connect to a CRM yet. That would be the next step for a sales inbox.

## Tech stack
LangGraph · Gemini (`langchain-google-genai`) · Gmail API (OAuth 2.0) · FastMCP · SQLite checkpoints · pytest · GitHub Actions · uv

## License
MIT
