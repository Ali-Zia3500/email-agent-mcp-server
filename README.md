# Email Triage Agent (LangGraph + Gmail + MCP)

An AI agent that reads your unread Gmail, classifies each email, drafts a reply for the important ones, and sends nothing until a person approves it. It runs in the terminal, or as an MCP server so you can review emails by chatting with Claude Desktop, Cursor or any MCP client.

## What it does

1. **Reads unread emails** from Gmail, using the plain-text body (or HTML with tags removed).
2. **Classifies** each one as `spam`, `important`, `promotional`, `social` or `updates`, with urgency, topic and a one-line summary.
3. **Drafts a reply** for important emails, using the sender's real name and your company name.
4. **Waits for review**: approve, reject, or describe a change and get a revised draft, as many times as needed.
5. **Sends the approved reply in the same Gmail thread**, with `Re:` on the original subject.
6. **Marks handled emails as read**, so they are not processed twice.

## Architecture

```
Gmail → read_email → classify_intent ──(important)──→ draft_response → human_review ⇄ revise
                            │                                              │
                            └──(anything else)──→ END            approve → send_reply → END
                                                                 reject  → END
```

- **LangGraph** runs the steps and keeps each email's state. `interrupt()` pauses at the review step, and `Command(resume=...)` continues it.
- **Gemini** classifies with structured output, so the result always has the same fields.
- **The model calls retry** with exponential backoff. Sending does **not** retry, so a timeout can never send the same reply twice.
- **Email text is passed to the model as data**, with instructions not to follow anything written inside it.

## Setup

### 1. Install
```bash
uv sync            # or: pip install -e .
```

### 2. Gmail access
1. In [Google Cloud Console](https://console.cloud.google.com), create a project and enable the **Gmail API**.
2. Create an **OAuth client ID** of type *Desktop app*, download it, and save it as `credentials.json` in this folder.
3. Under **Audience**, add your Google account as a test user.

The agent asks for permission to read, send and modify (mark as read) your email.

### 3. Settings
Copy `.env.example` to `.env` and add your Gemini key from [Google AI Studio](https://aistudio.google.com/apikey):
```
GEMINI_API_KEY=your_key_here
COMPANY_NAME=Your Company
```

### 4. First run
```bash
python email_agent.py
```
A browser window opens for a one-time Google sign-in. The token is saved as `token.json`. If it later expires or is revoked, the agent asks you to sign in again.

> **Test with a spare Gmail account first.** Approved replies are sent for real.

## Running it

### Terminal
```bash
python email_agent.py
```
For each email, type `approve`, `reject`, a change such as `make it shorter`, or `skip`.

### MCP server
```bash
python mcp_server.py
```
Tools:
- `check_unread_emails(max_results)`: classifies unread emails and returns drafts waiting for review.
- `submit_review_feedback(email_id, feedback)`: `approve`, `reject`, or revision instructions.

**Claude Desktop:** add this to `claude_desktop_config.json` under `mcpServers`, then restart Claude Desktop:
```json
"email-agent": {
  "command": "C:/path/to/.venv/Scripts/python.exe",
  "args": ["C:/path/to/email-agent-mcp-server/mcp_server.py"]
}
```
Then ask: *"Check my unread emails."* The `.env`, `credentials.json` and `token.json` files are found next to the script, wherever Claude Desktop starts it from.

## Tests
```bash
uv run pytest
```
The tests use a fake model and a fake Gmail client, so they need no API key and send no email. They cover email parsing, threading, the approve, reject and revise paths, sending only once, and not drafting the same email twice.

## Limitations
- Paused reviews are kept in memory (`MemorySaver`). If the server restarts, a waiting email is drafted again on the next check. A database checkpointer such as SQLite would fix this.
- One reply per email. Attachments are ignored.

## License
MIT
