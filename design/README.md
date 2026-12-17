# UDA-Hub Architecture

UDA-Hub is a LangGraph multi-agent system that resolves customer support tickets for the
accounts it serves (currently **CultPass**). It reads tickets in natural language, together with optional
metadata. It routes each one to a specialised agent, which resolves it with RAG and account tools or
escalates it to a human. Throughout, it uses short- and long-term memory.

![UDA-Hub agent workflow](architecture.svg)

Each node is coloured by its agent type, the module in `agentic/agents` it comes from: gray `memory_agent`
(`load_context`, `finalize`, `write_memory`), teal `classifier`, purple `supervisor` (`supervisor`,
`request_info`), blue `knowledge_agent`, brown `account_agent`, orange `quality_gate` (`quality_gate`, `approve`)
and red `escalation_agent`. A red **LLM** badge marks every node that calls the model; it is not a colour. Green is
the customer, yellow is tools and data, and dashed arrows are conditional routes.

Files in this folder:

| File | Contents |
|---|---|
| `high_level_architecture.svg` | One-page overview of the whole system: callers, the six FastAPI services and their databases, the model APIs, Amazon SES for one-time codes, and the platform (security, observability, build and test) |
| `architecture.svg` | The agent workflow above: every node by its name in the code, the decision paths, tools, data stores and memory |
| `deployment.svg` | Where that workflow runs as microservices (see [Deployment](#deployment)): API gateway, services including auth, Postgres, migrations, Prometheus and Grafana, Langfuse, and the model providers |
| `mcp_workflow.svg` | **Proposed, not built:** the account and knowledge tools offered as an MCP server, with the agent service as MCP host (see [MCP (proposed)](#mcp-proposed-the-tools-as-an-mcp-server)) |
| `workflow_graph.mmd` | The same diagram as `architecture.svg` in Mermaid, so GitHub and IDEs can render it: the same layout, node descriptions, route labels, tools panel and colours, with a red `LLM` badge on the nodes that call the model; the text is black. In labels, write colours as `rgb(...)`: Mermaid reads `#xxxxxx;` as a character code and breaks the style. It is hand-written; when the graph changes, check its nodes and edges against `orchestrator.get_graph().draw_mermaid()`. |
| `../README.md` | This design document |

## Architecture pattern: Supervisor

UDA-Hub follows the **Supervisor** pattern. One central node, the `supervisor`, decides which specialist worker
handles each ticket. The workers never hand off to each other directly: every path returns through a shared
review and finalisation step.

| Pattern element | In UDA-Hub |
|---|---|
| Supervisor | `supervisor`: routes every ticket using the classifier's analysis and the customer's context |
| Specialist workers | `knowledge_agent` (RAG), `account_agent` (tools), `escalation_agent` (human handoff), `request_info` |
| Shared context | `UdaHubState`, the single state object that every node reads and updates |
| Support stages | `load_context` and `classifier` run before the supervisor; `quality_gate`, `finalize` and `write_memory` run after the workers |

Why Supervisor rather than the alternatives:

- **Not Network.** In a network, agents hand tickets to each other freely. Support needs one accountable decision
  point, so that policies like "blocked accounts go to Trust & Safety" are applied in one place, every time.
- **Not Hierarchical.** Hierarchical setups have several layers of supervisors. With one product (CultPass) and four
  workers there is nothing for a second layer to manage. Adding a platform would mean adding workers and routes,
  not another supervisor.
- **The supervisor's routing is code, not an LLM.** The LLM classifies the ticket, and `route_ticket()` turns that
  classification into a route with explicit rules. This makes every routing decision predictable, testable and
  explained in the trace. It is also why the project uses a custom `StateGraph` rather than `langgraph-supervisor`,
  whose supervisor is an LLM that chooses the handoff itself.
- **A quality gate reviews the workers' output.** A worker's draft is never sent directly. The `quality_gate` checks
  it, and can still send the ticket to escalation.

## Agents

| Node | Type | Responsibility |
|---|---|---|
| `load_context` | deterministic | Resolves the ticket from `thread_id`, creating it in `udahub.db` if it doesn't exist yet. It identifies the customer from metadata (`external_user_id` or `email`), stores the inbound message, and recalls long-term memory. It also resets the per-turn fields. |
| `classifier` | LLM, structured output | Produces a `TicketClassification` with issue type (11 categories), urgency, sentiment, whether account action is needed, whether a human was requested, any email mentioned, language and confidence. Recommendations and availability questions count as account work, because they need the real catalog. |
| `supervisor` | deterministic | When a guest types an email, sends a 6-digit code to it and links the ticket to that customer only once the right code comes back (`agentic/verification.py`). It then applies the routing rules below. The LLM classifies, but the routing itself stays auditable and testable code. |
| `knowledge_agent` | RAG | Retrieves the top 3 KB articles for the account. With no relevant article above the score threshold, it produces no draft and the ticket escalates. Otherwise it answers grounded in those articles, in the customer's language. |
| `account_agent` | ReAct agent (`create_agent`) | Uses CultPass tools **bound to the current customer**: account, reservations, experience search, booking, cancellation, subscription changes, refund requests and KB search. Booking and cancellation only accept ids that a lookup returned in the same turn. It recommends with `recommend_experiences`, which returns only bookable experiences that fit the customer's stored preferences, and asks a clarifying question when the request is ambiguous. Ids in its draft are checked against the ids the tools returned. |
| `quality_gate` | LLM, structured output, plus rules | Scores the draft against the evidence (the customer's account and stored preferences, articles, tool results) for confidence, grounding and whether the evidence answers the question. It reports whether policy requires a human and whether the customer says the steps already failed; code combines those into `needs_human`. A draft with no question mark can't be waiting on the customer. `should_escalate` then decides deterministically. |
| `approve` | deterministic | Runs when the quality gate passes the draft, and makes the draft the reply. |
| `escalation_agent` | LLM, structured output | Picks the team and priority, writes a handoff note (stored as a `system` ticket message) and an empathetic reply. It never reveals block reasons and never promises refunds. |
| `request_info` | deterministic | Asks the customer to identify themselves (their email, then the code sent to it) and keeps the ticket open (`awaiting_customer`). |
| `finalize` | deterministic | Appends the reply to the conversation, persists it, and updates the ticket's status, issue type and tags. |
| `write_memory` | LLM, structured output, plus filters | Extracts durable preferences, personal facts and reported issues as third-person summaries. Code then drops reservation state and one-off requests and skips duplicates. Secrets and payment data are never stored. |

## Information flow

One graph run handles one customer message. Each node reads the shared state and writes only its own fields:

| Step | Node | Reads | Writes |
|---|---|---|---|
| 1 | `load_context` | `messages`, `metadata`, `thread_id` | `ticket_id`, `customer`, `memories`, `prior_tickets`, `ticket_history`, `ticket_status`, `ticket_issue_type`. It also resets the per-turn fields and saves the customer's message to `udahub.db`. |
| 2 | `classifier` | conversation, customer context | `classification`: issue type, urgency, sentiment, language, whether account action or a human is needed, any email, confidence |
| 3 | `supervisor` | `classification`, `customer`, `prior_tickets`, `ticket_status`, `metadata.urgency` | `route`, `route_reason`, `pending_verification`. A guest who typed an email is sent a code, and linked to their account once they type it back. |
| 4a | `knowledge_agent` | `classification`, conversation, customer context | `knowledge` (retrieved articles), `draft_response` |
| 4b | `account_agent` | conversation, customer context | `actions_taken` (every tool call and result), `draft_response` |
| 4c | `request_info` | `classification` | `final_response` (asks for the customer's email, in their language) |
| 5 | `quality_gate` | `draft_response`, `knowledge`, `actions_taken`, `prior_tickets` | `assessment`. Then `should_escalate()` picks `approve` or `escalation_agent`. |
| 6 | `approve` or `escalation_agent` | the draft, or everything above | `final_response`. Escalation also writes `escalation` (team, priority, summary, steps taken) and saves a handoff note to the ticket. |
| 7 | `finalize` | `final_response`, `route`, `escalation`, `assessment` | `messages` (the reply), `ticket_status`. It also saves the reply and the ticket's status, issue type and tags. |
| 8 | `write_memory` | the customer's messages only | New rows in `customer_memory`, after the filters |

Every node also appends one line to `trace`, so each decision can be audited after the fact.

## Routing rules (`supervisor.route_ticket`)

The rules are evaluated in order:

1. Ticket already `escalated` → **escalation** (follow-ups are forwarded to the human team)
2. Customer asked for a human → **escalation**
3. `legal_or_safety` issue, or `critical` urgency → **escalation**. Urgency is the more severe of the classifier's and
   the one reported in the ticket metadata, so the LLM can raise a ticket's urgency but never lower what the source
   system reported (`effective_urgency`).
4. Classifier confidence < `0.5` → **escalation**
5. Blocked customer whose issue involves their account: login, reservations, subscription, billing, a complaint, or any account action → **escalation** (Trust & Safety policy)
6. Identified customer reports a blocked account → **escalation**
7. Repeat problem: the customer reported the same issue type in a previous ticket, or this ticket was already
   resolved for it and they wrote again. Applies to login, technical, billing/refund, privacy and complaint issues
   → **escalation** (the documented fix didn't work). Reservations and subscription changes are routine and
   expected to repeat, so they're excluded.
8. Account data or action needed, customer unknown → **request_info**. A guest's question about how reservations,
   the subscription or billing work, with no account action needed, goes to **knowledge_agent** instead, and so
   does a guest's request that no account tool could act on (a forgotten password, a QR code that won't scan,
   deleting an account), even when the classifier marks it as an account action.
9. Account data or action needed (`reservation`, `subscription`, `billing_refund`, or `requires_account_action`) → **account_agent**. This includes recommendations.
10. Otherwise → **knowledge_agent**

A blocked customer can still get answers to general questions, such as what a subscription includes.

## Resolve vs. escalate (`quality_gate.should_escalate`)

Any of these triggers an escalation:

- a policy-gated tool succeeded (`request_refund`: refunds require support-lead approval)
- a human must take over now: policy requires one (refund approval, a blocked account, a legal or data-protection
  issue, identity verification), or the customer says the documented steps already failed. The gate reports
  these two facts and code combines them. Offering more help if the steps don't work doesn't count.
- the draft is not grounded in the evidence: any fact, step or suggestion that no article or tool result supports
- the evidence doesn't answer the question. For example, articles on a related topic were retrieved, but none
  answers what was asked. A necessary clarifying question is exempt.
- the gate's confidence is below `0.7`
- `knowledge_agent` or `account_agent` produced no draft: no article scored above the 0.30 relevance threshold ("no relevant knowledge base
  article found"), or the agent hit its step limit

Thresholds are set in `agentic/config.py` and can be overridden with env vars.

## Memory

| Kind | Where | What |
|---|---|---|
| **State** | `UdaHubState` (LangGraph) | Classification, route, retrieved articles, tool actions, assessment and trace for the current step of the execution. |
| **Short-term** | Checkpointer keyed by `thread_id` = ticket id: `MemorySaver` (in memory) in the notebooks and tests, `PostgresSaver` in the agent service ([`../service`](../service/README.md)) | The session's conversation, customer and metadata, so follow-ups ("cancel *that one*") work within a session. With `PostgresSaver` the conversation also survives restarts, and any agent replica can continue any ticket. |
| **Long-term** | `udahub.db`: `customer_memory` table, plus `tickets` and `ticket_messages` | Customer preferences, personal facts and reported issues, previous tickets (issue, status, last reply) and the full message log. These are recalled at the start of every new ticket for that customer. Only facts the customer stated are stored. State the system can look up live, such as reservations, is never stored, so it can't go stale. |
| **Inspection by `thread_id`** | The checkpointer | `orchestrator.get_state(config)` returns a ticket's messages, tool usage (`actions_taken`) and decision `trace`; `get_state_history(config)` returns every checkpoint, which shows the order the nodes ran in. |
| **Recovery after a restart** | `ticket_messages` in `udahub.db` | With `MemorySaver`, the checkpointer is lost on restart. When a new session starts on an existing ticket, `load_context` reloads the ticket's saved messages as `ticket_history`, so the conversation continues. |

## Tools (`agentic/tools`)

- `cultpass_tools.py`: plain functions over `cultpass.db` that enforce the business rules: blocked accounts, active
  subscription, premium tier, slots, monthly quota and ownership checks. `build_account_tools(user_id, ticket_id)`
  wraps them as LangChain tools with the customer id bound in, so the LLM can't act on another account. The
  wrappers also refuse reservation and experience ids that no lookup returned in the same turn.
- `knowledge_tools.py`: `KnowledgeRetriever` builds an `InMemoryVectorStore` over the account's `knowledge`
  table with the configured embedding model (OpenAI `text-embedding-3-small` by default, Amazon Bedrock Titan, or
  a SageMaker endpoint), and keeps articles scoring at least 0.30. If embeddings are unavailable, it falls back
  to IDF keyword scoring. As microservices, the knowledge service keeps the embeddings in Postgres with pgvector
  instead, so only new or changed articles are embedded and every replica shares one index.
- `ticket_tools.py`: ticket creation and linking, message log, metadata updates, prior tickets, and long-term memory,
  with a duplicate check that ignores case and punctuation.

The tool tables are in [`../solution/agentic/tools/README.md`](../solution/agentic/tools/README.md).

## MCP (proposed): the tools as an MCP server

**Not built yet.** The tools above are LangChain tools that only this agent can use. The
[Model Context Protocol](https://modelcontextprotocol.io) (MCP) is an open standard for offering tools to any AI
application: a tool is written once, in an MCP server, and any MCP host can discover and call it. This is how
UDA-Hub's tools could be offered that way:

![UDA-Hub tools as an MCP server (proposed)](mcp_workflow.svg)

| Part | In UDA-Hub |
|---|---|
| **MCP host** | The agent service: the LangGraph agent, which decides with the model which tool to use |
| **MCP client** | Inside the host, for example `langchain-mcp-adapters`, which turns the server's tools into LangChain tools |
| **MCP server** | A CultPass server (for example with FastMCP) offering **tools** (the account tools and `search_knowledge_base`), **resources** (help articles, the experience catalogue) and **prompts** (ticket summary, escalation handoff) |
| **Transport** | JSON-RPC over HTTP between the agent service and the server |

The workflow, numbered as in the diagram:

1. **Connect:** the client and the server agree on what each supports (`initialize`).
2. **Discover:** `tools/list` returns each tool's name, description and JSON schema for its arguments.
3. **Offer:** the agent gives those tool definitions to the model.
4. **Choose:** the model asks for a tool, for example `book_experience(experience_id)`. It only asks; it runs nothing.
5. **Call:** the client sends `tools/call` to the server.
6. **Check:** the server's code checks the customer, the id and the business rules, then calls the CultPass service.
7. **Return:** the result, or a clear error, comes back as JSON.
8. **Answer:** the model writes the reply, and `quality_gate` checks it before it is sent.

Steps 1 and 2 happen once when the agent starts; steps 3 to 8 each time the model uses a tool.

The [safeguards](#safeguards-the-llm-proposes-code-decides) would move into the server unchanged, with one
difference: the customer's id can no longer be bound into each tool when the agent builds it, so the server must
take it from the caller's authenticated session (the auth token), never from a tool argument. Otherwise the model
could act on another customer's account. Tool results that contain text should be treated as data, not as
instructions, so a tool's output can't steer the model (prompt injection).

`fastmcp` and `langchain-mcp-adapters` are already listed in `requirements.txt`, but no code uses them yet.

## Safeguards: the LLM proposes, code decides

Each decision with real consequences is enforced in code rather than left to a prompt:

| Risk | Safeguard | Where |
|---|---|---|
| Acting on another customer's account | Tools have the customer id bound in, and ownership is checked | `build_account_tools`, `cancel_reservation` |
| Someone typing another customer's email in the chat | The email alone identifies nobody: a 6-digit code goes to it, and only the right code links the ticket. The reply is the same whether or not the email has an account. Codes expire after 10 minutes, five wrong guesses burn one, and after three codes on a ticket a human verifies identity | `supervise`, `agentic/verification.py` |
| Acting on a guessed id | Booking and cancellation refuse ids that no lookup returned in the same turn | `build_account_tools` |
| Breaking business rules | Blocked accounts, subscription status, tier, slots, quota and double booking are checked before every change | `reserve_experience`, `manage_subscription` |
| A tool failure crashing the run | Unexpected tool errors are caught and returned to the agent as a structured error | `_safe` in `cultpass_tools.py` |
| Promising a refund | Using `request_refund` always escalates, whatever the draft says | `should_escalate`, `ESCALATING_TOOLS` |
| Losing a booking while changing its date | The new booking and the cancellation happen in one transaction; if the new one can't be booked, the old one is kept | `change_reservation` |
| An account reply made without checking | If the account agent's reply used no tool and asks the customer nothing, it runs once more with an internal note to check with its tools (it had announced lookups instead of making them, or answered from earlier messages the gate couldn't see) | `resolve_with_account_tools` |
| An escalated reply hiding what was done | Bookings, cancellations and changes that succeeded in the turn are listed to the escalation agent, and code adds any the reply leaves out | `completed_actions`, `escalate` |
| Answering a blocked account, legal issue or human request | Routing rules send these to `escalation_agent` before `knowledge_agent` or `account_agent` runs | `route_ticket` |
| Repeating a fix that already failed | A problem the customer reported before goes straight to a human | `route_ticket`, `repeat_issue_types` |
| Sending a wrong or unsupported answer | The draft is escalated when it isn't backed by the evidence, the evidence doesn't answer the question, no relevant article was found, or confidence is below 0.7 | `should_escalate`, `KnowledgeRetriever.search` |
| Storing stale, invented or personal memories | The memory writer sees only the customer's messages. Filters drop reservation state, named experiences, one-off requests and contact details, and duplicates are skipped | `customer_messages_text`, `drop_reason`, `save_memory` |

These rules are covered by the offline tests in `tests/`. The demo results in the [root README](../README.md#demo-results)
show them working against the real model, and the [evaluation suite](../solution/evals/README.md) measures them over
repeated runs: routing, outcomes, escalation teams, tool calls, and whether replies are supported by the evidence.

## Deployment

The same graph runs in two ways, with the same nodes, prompts, tools and rules:

- **In process** (notebooks, tests, evaluation): the tools read and write the SQLite files in `data/`, and the
  checkpointer is `MemorySaver`.
- **As microservices** ([`../service`](../service/README.md), diagram below): an API gateway, the agent service, and CultPass,
  ticket, knowledge and auth services, each with its own Postgres database. Channels call the gateway with an
  API key; customers can sign up and log in, and their JWT access token, not the message metadata, says who
  they are. The agent's tools call the other services
  over HTTP (`agentic/remote`), the checkpointer is `PostgresSaver`, schema changes are Alembic migrations, and
  Prometheus and Grafana show traffic and support outcomes, and Langfuse (optional) traces every model and
  tool call.

![UDA-Hub deployment as microservices](deployment.svg)

It uses the same colours as the workflow diagram, plus magenta for the containers and dark slate for the external
model APIs. The agent service box shows the same nodes in the order they run.

## Logging

Every decision is recorded twice:
- in the ticket's `trace`, a list of readable lines shown in the notebook;
- in a structured event log, `logs/events.jsonl`, with one JSON object per line. The path can be changed with `UDAHUB_EVENT_LOG`, and the file is git-ignored.

Each event has the same base fields: `ts`, `ticket_id`, `agent`, `event` and `message`. Each kind of event adds its own:

| `event` | Logged by | Extra fields |
|---|---|---|
| `load_context` | memory | `customer`, `identified`, `ticket_status`, `memories`, `prior_tickets` |
| `classify` | classifier | `issue_type`, `urgency`, `sentiment`, `requires_account_action`, `human_requested`, `language`, `confidence` |
| `identify`, `route` | supervisor | `customer`; `route`, `reason` |
| `retrieve` | knowledge_agent | `articles`: title and score |
| `tools` | account_agent | `tools`: tool, args, success |
| `assess`, `approve` | quality_gate | `confidence`, `grounded`, `answered_by_evidence`, `needs_human`, `awaiting_customer`, `reason` |
| `escalate` | escalation_agent | `team`, `priority`, `reason` |
| `request_info` | request_info | `asked`, `language` |
| `finalize` | finalize | `status`, `issue_type`, `resolver` |
| `memory_write` | memory | `stored`, `dropped` |
| `error` | workflow | `error_type`, `error`, `traceback` |

`agentic.event_log.search_events()` filters by any field. List fields match on any item, so
`search_events(tools="request_refund")` finds every refund request. `text` searches the message and `since`
limits the time range. The log also works with `jq` or `grep`, and loads straight into a dataframe.

## Inputs and outputs

### Input

Each call carries one customer message, plus optional ticket metadata:

```python
from agentic.workflow import orchestrator, process_ticket

state = process_ticket(
    "I was charged twice this month",
    ticket_id="T-123",                         # = thread_id
    metadata={"email": "bob.stone@granite.com", "channel": "email", "urgency": "high"},
)
```

| Field | Required | Meaning |
|---|---|---|
| message text | Yes | The customer's message, in any language |
| `ticket_id` | Yes | Identifies the ticket. It is also the LangGraph `thread_id`, so follow-ups continue the same conversation. |
| `metadata.external_user_id` or `metadata.email` | No | Identifies the customer on the platform |
| `metadata.user_name` | No | Name for a newly created user |
| `metadata.account_id` | No | The platform; defaults to `cultpass` |
| `metadata.channel` | No | `chat`, `email`, and so on; defaults to `chat` |
| `metadata.urgency` | No | The urgency reported by the source system: `low`, `medium`, `high` or `critical`. The classifier sees it, and routing uses the more severe of it and the classifier's urgency, so a ticket reported as `critical` always reaches a human. |
| `metadata.tags` | No | Initial ticket tags |

`orchestrator` also works with the course-provided `utils.chat_interface(orchestrator, ticket_id)`, which sends
messages only.

### How each kind of input is handled

| Input | Handling |
|---|---|
| Known customer (id or email in metadata) | The account, subscription, preferences and past tickets are loaded before classification |
| Unknown customer, how-to or policy question | Answered from the knowledge base; nothing is stored about them |
| Unknown customer who needs an account action | `request_info` asks for their email, and the ticket waits (`awaiting_customer`) |
| Customer who writes their email in the message | A 6-digit code is sent to that email (`request_info` says so, without revealing whether the email has an account). The customer types the code, the ticket is linked to their account, and their request continues |
| Wrong, expired or too many codes | A wrong code asks again; five wrong guesses or an expired code ask for the email again; a third code on the same ticket goes to a human for identity verification |
| Follow-up on the same ticket | The checkpointer supplies the earlier conversation, so "cancel *that one*" works |
| Ticket that already exists in `udahub.db` | Its earlier messages are loaded as history |
| Problem the customer reported before | Escalated straight away as a repeat issue |
| Ticket already escalated | New messages are forwarded to the human team |
| Request for a human, legal or safety issue, critical urgency (classified or reported in metadata) | Escalated straight away |
| Blocked account with an account issue | Escalated to Trust & Safety, without revealing the reason for the block |
| Ambiguous or off-topic message (classifier confidence < 0.5) | Escalated rather than guessed at |
| Empty message | The customer is asked what they need, with no LLM call and no escalation |
| Unknown account in the metadata, or the LLM unreachable | `process_ticket` catches the failure, logs it, flags the ticket for a human (`system_error`), and sends a fallback reply instead of crashing |
| Message in another language | Classified with its language, and answered in that language. Even `request_info`'s fixed request for an email is translated; English speakers get the fixed text with no extra LLM call. |

### Output

`process_ticket()` returns the final state for the turn:

| Field | Contents |
|---|---|
| `final_response` | The reply sent to the customer |
| `ticket_status` | `resolved`, `awaiting_customer` or `escalated` |
| `route`, `route_reason` | Which worker handled the ticket, and why |
| `classification` | The classifier's analysis |
| `knowledge`, `actions_taken` | The articles used and the tool calls made, with their results |
| `assessment` | The quality gate's confidence, grounding and needs-a-human verdict |
| `escalation` | For escalated tickets: team, priority, summary, steps taken and recommended next step |
| `trace` | One line per decision, in order |

The run also writes to the databases:
- the customer's message and the reply, logged in `ticket_messages`;
- the ticket's status, issue type and tags, in `ticket_metadata`;
- for escalations, a handoff note, and for refund requests, a reference number;
- new long-term memories, in `customer_memory`;
- any bookings, cancellations or subscription changes, in `cultpass.db`.
