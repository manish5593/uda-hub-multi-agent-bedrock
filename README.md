# UDA-Hub: Multi-Agent Customer Support with LangGraph

> **Amazon Bedrock port.** This repository adds Amazon Bedrock as a model provider to
> [uda-hub-multi-agent-support](https://github.com/manish5593/uda-hub-multi-agent-support). Set
> `UDAHUB_LLM_PROVIDER=bedrock` to use Claude through the Bedrock Converse API, with Titan Text Embeddings V2 for
> retrieval. Retrieval embeddings can instead come from an Amazon SageMaker endpoint
> ([below](#sagemaker-embeddings)). **Status:** with Claude Haiku 4.5 and Titan embeddings on Bedrock, the full
> evaluation passed **114 of 114 runs (100%)**, all 38 cases, as `gpt-4o-mini` does ([results](#evaluation-results)). The
> account's Claude quota is small (about 19 calls a minute, and AWS declined an increase), so a client-side rate
> limiter spaces the calls out (`UDAHUB_BEDROCK_REQUESTS_PER_MINUTE`). SageMaker hasn't been run. The demo results
> and the end-to-end run of the microservices use OpenAI (`gpt-4o-mini`).

UDA-Hub is an intelligent, multi-agent decision suite that resolves customer support tickets for the
platforms it serves. It is built with LangGraph. The first integrated account is **CultPass**, a
subscription for cultural experiences.

![UDA-Hub high-level architecture](design/high_level_architecture.svg)

The whole system on one page: who calls in, the six FastAPI services and the database each owns, the model APIs,
Amazon SES for one-time codes, and what every service shares. The two diagrams below show the agent workflow and
the deployment in detail.

## Architecture

Two diagrams describe the system, and both use the node names from the code
([`solution/agentic/workflow.py`](solution/agentic/workflow.py)):

1. **The agent workflow**: what happens to one customer message.
2. **The deployment**: where that workflow runs when it is deployed as microservices.

Both use the same colours. Each node is coloured by its agent type, the module in `agentic/agents` it comes from: gray `memory_agent`
(`load_context`, `finalize`, `write_memory`), teal `classifier`, purple `supervisor` (`supervisor`,
`request_info`), blue `knowledge_agent`, brown `account_agent`, orange `quality_gate` (`quality_gate`, `approve`)
and red `escalation_agent`. A red **LLM** badge marks every node that calls the model; it is not a colour. Green is
the customer, yellow is tools and data, and dashed arrows are conditional routes. The deployment adds magenta for
the containers (gateway, services, monitoring) and dark slate for the external model APIs.

### 1. The agent workflow

![UDA-Hub agent workflow](design/architecture.svg)

A ticket in natural language, plus optional metadata (customer, channel, urgency), goes through these nodes. As
microservices, a customer who logged in is identified by their access token instead of the metadata:

| Node | Uses the LLM | What it does |
|---|---|---|
| `load_context` | No | Finds or creates the ticket, identifies the customer, and recalls long-term memory |
| `classifier` | Yes | Issue type, urgency, sentiment, language and confidence |
| `supervisor` | No | Identifies the customer and routes the ticket with auditable rules. Human requests, legal or critical issues, blocked accounts and repeat problems go straight to `escalation_agent` |
| `knowledge_agent` | Yes | Answers from the knowledge base with RAG |
| `account_agent` | Yes | Uses CultPass tools (reservations, subscription, refund requests) scoped to the customer, which only accept ids it looked up |
| `request_info` | Only to translate | Asks a guest for their email when an account action is needed, then for the code sent to it |
| `quality_gate` | Yes | Checks the draft's confidence and grounding; code then sends it (`approve`) or escalates it |
| `escalation_agent` | Yes | Hands off to the right human team with a summary |
| `finalize` | No | Sends the reply and sets the ticket's status |
| `write_memory` | Yes | Saves lasting facts from the customer's own messages, with filters that keep stale, one-off and personal details out |

Short-term memory is the conversation per ticket (the LangGraph checkpointer). Long-term memory is the customer's
preferences, reported issues and past tickets, in `udahub.db`.

Business rules and policies are enforced in code, not left to prompts: the LLM proposes, and code decides. See
[Safeguards](design/README.md#safeguards-the-llm-proposes-code-decides).

### 2. The deployment

The same workflow, with the same nodes, prompts, tools and rules, runs in two ways:

- **In process**, from the notebooks or `process_ticket()`, against the committed SQLite databases (`solution/`).
- **As microservices** behind an API gateway, run with Docker Compose ([`service/`](service/README.md)). The
  whole workflow runs inside the agent service; the tickets, cultpass and knowledge services only hold data, each
  in its own Postgres database, and the knowledge service keeps the article embeddings there with pgvector. Channel integrations call the gateway with an API key, and customers can sign
  up and log in through the auth service: their JWT access token decides who they are, and they only see
  their own tickets. Prometheus and Grafana show traffic and support outcomes, and Langfuse
  traces every model and tool call. A web chat at `/demo` is for trying it in a browser, as a logged-in customer
  or through a channel. One-time codes are emailed with Amazon SES from the project's own domain (DKIM-signed),
  or logged for demos.

![UDA-Hub deployment as microservices](design/deployment.svg)

An evaluation suite ([`solution/evals/`](solution/evals/README.md)) runs 38 labelled tickets against the real model
and reports routing, outcome, tool and answer accuracy: **108 of 108 runs passed every check (100%)** with
`gpt-4o-mini` in each of the last three evaluations, up from 88% at the first, and 114 of 114 (all 38 cases) with
Claude Haiku 4.5 on Bedrock ([results](#evaluation-results)). Earlier runs scored 94–99%, so expect an occasional miss. GitHub
Actions runs the offline tests on every pull request.

### Proposed: the tools as an MCP server

**Not built yet.** Today the agents' tools are LangChain `StructuredTool`s inside the agent service. This diagram
shows how the same tools could be offered as a [Model Context Protocol](https://modelcontextprotocol.io) (MCP)
server, so that any MCP host (this agent, or Claude Desktop for support staff) could use them without extra code:

![UDA-Hub tools as an MCP server (proposed)](design/mcp_workflow.svg)

The agent service would be the MCP host, with an MCP client that discovers the tools with `tools/list` and calls
them with `tools/call`. The safeguards would stay in code, in the server: the customer comes from the auth token,
never from a tool argument, and ids and business rules are checked before anything changes. See
[MCP (proposed)](design/README.md#mcp-proposed-the-tools-as-an-mcp-server) for the steps.

## Repository layout

| Path | Contents |
|---|---|
| `solution/` | The complete, working project, with its own guide in [`solution/README.md`](solution/README.md) |
| `service/` | The same system as microservices (gateway, agent, CultPass, tickets, knowledge, auth) with Postgres and Docker Compose, in [`service/README.md`](service/README.md) |
| `requirements.txt` | Python dependencies |
| `.github/workflows/tests.yml` | CI: runs the solution and service tests (with a Postgres 16 service that has pgvector) on pushes to `main` and on pull requests |

```
solution/
├── 01_external_db_setup.ipynb   # rebuilds data/external/cultpass.db
├── 02_core_db_setup.ipynb       # rebuilds data/core/udahub.db
├── 03_agentic_app.ipynb         # demo scenarios (committed with outputs) and interactive chat
├── agentic/
│   ├── workflow.py              # LangGraph graph: `orchestrator`, `process_ticket()`
│   ├── agents/                  # classifier, supervisor, knowledge_agent, account_agent, quality_gate, escalation_agent, memory
│   ├── tools/                   # CultPass tools, RAG retriever, ticket and memory storage
│   ├── remote/                  # HTTP clients the tools use when running as microservices (service/)
│   ├── design/                  # architecture diagram, Mermaid graph and design document
│   ├── config.py                # model providers, models, paths and thresholds
│   ├── llm.py                   # chat and embedding models for OpenAI, Bedrock or SageMaker
│   ├── tracing.py               # optional Langfuse tracing of every graph run
│   └── state.py                 # graph state and structured-output schemas
├── data/                        # SQLAlchemy models, JSONL seed data and the SQLite databases
├── deploy/                      # deploy and delete the SageMaker embedding endpoint
├── evals/                       # evaluation suite: labelled tickets run against the real model
└── tests/                       # offline unit and end-to-end tests
```

### Documentation

| README | What it covers |
|---|---|
| [`report.md`](report.md) | Project report: architecture, results, the problems found in real-model testing and how each was fixed, lessons, and limitations |
| [`solution/README.md`](solution/README.md) | Project guide: ticket flow, demo results, and where each requirement is met |
| [`service/README.md`](service/README.md) | Microservices: architecture, how the split works, running with Docker Compose, customer logins (JWT), monitoring with Grafana, LLM tracing with Langfuse, schema migrations, the public API, and limitations |
| [`evals/`](solution/evals/README.md) | Evaluation suite: running it, what is checked, and the case format |
| [`design/`](design/README.md) | Architecture, routing rules, resolve-or-escalate logic, memory, and safeguards |
| [`agentic/agents/`](solution/agentic/agents/README.md) | Each agent node, the long-term memory rules, and how to add an agent |
| [`agentic/tools/`](solution/agentic/tools/README.md) | Each tool and the rules it enforces, retrieval, and how to add a tool |
| [`data/core/`](solution/data/core/README.md) | `udahub.db`: tables, committed contents, and how the agents write to it |
| [`data/external/`](solution/data/external/README.md) | `cultpass.db`: demo customers, resetting, and adding data |

## Getting Started

### Dependencies

Python 3.11+ (tested with 3.11) and access to a model: an OpenAI API key, or Amazon Bedrock (AWS credentials,
with the Claude and Titan embedding models enabled). Python packages are listed in `requirements.txt`: LangGraph,
LangChain, langchain-openai, langchain-aws and boto3, NumPy (needed for embedding search), SQLAlchemy,
python-dotenv and pytest. The microservices also need Docker with Compose v2; their packages are pinned in
`service/requirements.txt`.

### Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd solution
cp .env.example .env          # then add your OPENAI_API_KEY (and OPENAI_BASE_URL if using Vocareum)
```

Put your key in `.env`, which git ignores, and never in `.env.example`, which is committed.

Both databases are committed, so you can open `03_agentic_app.ipynb` straight away. It runs 13 demo scenarios and
then an interactive chat. The other two notebooks rebuild the databases, so run them only to reset the data:
the demos make real bookings and cancellations, and store tickets and memories.

1. `01_external_db_setup.ipynb` rebuilds `data/external/cultpass.db` (customers, subscriptions, experiences, reservations)
2. `02_core_db_setup.ipynb` rebuilds `data/core/udahub.db` (account, 18 knowledge articles, tickets, demo history and memory)

Programmatic use (from `solution/`):

```python
from agentic.workflow import orchestrator, process_ticket
state = process_ticket("I'd like to cancel my reservation", "T-1", {"email": "cathy.bloom@florals.org"})
print(state["final_response"])
```

### SageMaker embeddings

Knowledge-base retrieval can use embeddings from an Amazon SageMaker endpoint, while the agents keep using OpenAI
or Bedrock for chat. `solution/deploy/sagemaker_embeddings.py` deploys `BAAI/bge-small-en-v1.5` with Hugging Face
Text Embeddings Inference on an `ml.m5.xlarge` CPU instance, using boto3 only. You need an IAM role that SageMaker
can assume (with the `AmazonSageMakerFullAccess` policy, or one that allows pulling the image and writing logs).

From `solution/`:

```bash
python -m deploy.sagemaker_embeddings deploy --role-arn arn:aws:iam::<account-id>:role/<role>   # 5-10 minutes
python -m deploy.sagemaker_embeddings test     # embeds three sentences and prints their similarities
```

Then add `UDAHUB_EMBEDDING_PROVIDER=sagemaker` to `.env`. The 0.30 relevance threshold
(`UDAHUB_RAG_MIN_SCORE`) was tuned for OpenAI embeddings, so check it against the retrieval cells in notebook 03.

A real-time endpoint is billed for every hour it exists, whether or not it is used. Delete it when you're done:

```bash
python -m deploy.sagemaker_embeddings delete
```

### Customer logins (microservices)

When UDA-Hub runs as microservices, customers can call the API themselves instead of going through a channel
integration. They sign up with their CultPass email, which they prove with a 6-digit code sent to it, choose a
password, and log in in two steps, the password and then a code emailed to them, to get a JWT access token:

```bash
curl -s localhost:8080/v1/auth/register/start -H 'Content-Type: application/json' -d '{"email": "cathy.bloom@florals.org"}'
docker compose logs auth | grep 'Verification code'     # logged, unless emailed (UDAHUB_EMAIL_PROVIDER=ses or smtp)
curl -s localhost:8080/v1/auth/register/complete -H 'Content-Type: application/json' \
  -d '{"email": "cathy.bloom@florals.org", "code": "123456", "password": "Florals-2026-ok"}'
curl -s localhost:8080/v1/auth/login -H 'Content-Type: application/json' \
  -d '{"email": "cathy.bloom@florals.org", "password": "Florals-2026-ok"}'     # 202: a login code was sent
docker compose logs auth | grep 'Login code'
curl -s localhost:8080/v1/auth/login/verify -H 'Content-Type: application/json' \
  -d '{"email": "cathy.bloom@florals.org", "code": "654321"}'                  # the access token
```

They then send `Authorization: Bearer <token>` instead of `X-API-Key`. The token, not the message metadata, says
who the customer is, and they can only see and continue their own tickets. Channel integrations keep using API
keys. Passwords are stored as bcrypt hashes, a stolen password alone can't log in, and repeated wrong passwords or
codes lock the login. The demo page has the same login, and a guest who types an email in any chat must type the
code sent to it before anything on that account is shown. See
[`service/README.md`](service/README.md#customer-logins-jwt) for the details and the limitations.

### Tracing with Langfuse (optional)

Every graph run can be traced in [Langfuse](https://langfuse.com): each node, every model call with its prompt,
response and token counts, and every tool call. One customer message is one trace, and the turns of a ticket are
grouped into a session. Tracing is off unless `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, so nothing
changes without them (`agentic/tracing.py`).

The Docker Compose setup includes a self-hosted Langfuse. From `service/`:

```bash
docker compose --profile langfuse up --build    # Langfuse UI on http://localhost:3001
```

The login, project and API keys are created on first start from `service/.env` (see
[`service/README.md`](service/README.md#llm-tracing-langfuse)). The agent service sends its traces there. To trace
the notebooks too, add the same two keys and `LANGFUSE_BASE_URL=http://localhost:3001` to `solution/.env`.

## Testing

From `solution/`:

```bash
python -m pytest tests
```

The tests need no API key. Each one runs against a temporary copy of the databases, so your data is not modified.

The microservices have their own tests, run from the repository root with both requirements files installed.
Their migration and pgvector tests also run against Postgres when `UDAHUB_TEST_POSTGRES_URL` is set (see
[`service/README.md`](service/README.md#tests)):

```bash
python -m pytest service/tests
```

GitHub Actions runs both suites, with a Postgres 16 service that has pgvector, on every pull request and every push to `main`.

To measure the real model, run the evaluation suite (needs the model settings in `.env`): 38 labelled tickets,
3 runs each, scored in code and by an LLM judge. See [`solution/evals/README.md`](solution/evals/README.md).

```bash
python -m evals.run
UDAHUB_EVAL_JUDGE_MODEL=gpt-4o python -m evals.run    # a stronger judge, as in the results below
```

### LLM as a judge

Code checks what has one right answer: the issue type, the route, the outcome, the escalation team, the tools
called and forbidden text. A second model, the judge (`solution/evals/judge.py`), checks what needs reading:

| Check | The judge gets | It returns |
|---|---|---|
| **Key points** | The customer's messages, the reply, and the points the case expects (e.g. "doesn't promise a refund") | For each point: met or not, with a one-sentence reason. Meaning counts, not wording, so a reply in Portuguese can pass |
| **Faithfulness** | The reply and the evidence the agents had: retrieved articles, every tool call and result, the customer's profile and stored preferences | Every factual claim the evidence doesn't support (policies, dates, numbers, actions said to be done); none means faithful. Only for agent drafts that were sent |

How it's kept trustworthy:

- **A different, stronger model.** `gpt-4o` judges every run (`UDAHUB_EVAL_JUDGE_PROVIDER=openai`,
  `UDAHUB_EVAL_JUDGE_MODEL=gpt-4o`), so Claude never grades itself and scores stay comparable across providers.
  `gpt-4o-mini` as a judge failed correct replies and was dropped.
- **Structured verdicts.** The judge answers in a fixed schema (Pydantic `KeyPoints` and `Faithfulness`) at
  temperature 0, so code reads its verdict exactly.
- **Calibrated on its own mistakes.** Every failure was checked against the evidence first. Where the judge was
  wrong, its prompt now explains the field it misread (`already_booked`, `remaining_this_month`,
  `runs_only_on_this_date`, an article's suggested phrasing).
- **A judge failure isn't a system failure.** If the judge's call fails, its checks are reported as not scored.
- **Traced.** With Langfuse keys set, each verdict is a trace (`udahub-eval-judge-key-points`,
  `udahub-eval-judge-faithfulness`, tagged `eval-judge`) in the same session as the ticket it graded, so a
  failed check can be read next to the agents' calls.

### Hallucination: how it's prevented

A hallucination is a confident reply the facts don't support: an invented policy, a booking id that doesn't
exist, "you have 3 left" when the account says 2, or "done" for an action that never ran. A support agent that
acts on accounts can't afford them, so no single layer is trusted on its own:

| Layer | What it does | Stops |
|---|---|---|
| **Answers come from evidence** | The knowledge agent answers only from the articles retrieved for this message (RAG), above a relevance threshold per embedding provider (0.24 Titan, 0.30 OpenAI). With no relevant article it escalates; it may not point customers to sources the articles don't mention | Invented policies, prices and steps |
| **Account facts come from tools, this turn** | The account agent must check bookings, quota and dates with a tool before stating them; earlier messages say what was true then. A reply that used no tool and asks no question is retried once with tools | Answers from memory or from the conversation |
| **Ids can't be invented** | Booking, cancelling and changing only accept ids a lookup returned in this turn; an unknown id returns an error listing the valid ones. Ids in the draft are checked against the tool results and corrected | Made-up or miscopied reservation and experience ids |
| **Tools state the facts outright** | Results say `can_book` and why not, `already_booked`, `remaining_this_month`, `dates_with_free_slots` and `runs_only_on_this_date`, so the model reads facts instead of inferring them | Wrong quota counts, "no other dates" guesses |
| **Business rules run in code** | Quota, plan, free slots and ownership are enforced by the CultPass service, whatever the model says | "Booked" when the rules forbid it |
| **Narrow recommendations** | `recommend_experiences` returns only bookable experiences that fit a stored or stated preference; alternatives are described by their facts only | Padded or invented reasons it "suits you" |
| **Quality gate before sending** | A separate model call checks the draft against the same evidence (`grounded`, `answered_by_evidence`); code escalates to a human if either is false or confidence is low. Claims the evidence contradicts count as ungrounded | Unsupported replies reaching the customer |
| **Code writes the risky parts** | Routing, whether a human is needed, and the "Already done: ..." line in escalation replies come from code and recorded tool results, not the model. Refunds are registered for approval, never promised | Claimed actions that didn't happen |
| **Memory keeps only preferences** | Stored memories drop account state, contact details and specific bookings | Stale facts reused as true later |

**Measured, not assumed.** The evaluation's faithfulness judge (above) lists every claim in a sent reply the
evidence doesn't support; the latest runs had none (100%), and Langfuse traces show the evidence behind each
reply. Remaining risk: the gate and the judge are models too, so a wrong claim they both miss would get
through; that is why actions and rules are enforced in code rather than trusted to either.

### Break Down Tests

- `tests/test_tools.py` covers the deterministic building blocks:
  - CultPass tool business rules: blocked accounts, inactive subscriptions, double booking, ownership checks, quota and subscription state transitions
  - account tools that are bound to one customer, and that refuse reservation or experience ids not looked up in the same turn
  - ticket creation and linking, metadata and long-term memory
  - the memory filters, which drop reservation state, named experiences, one-off requests and contact details, and the duplicate check, which ignores case and punctuation
  - the repeat-issue rule, which escalates repeated problems but not routine requests
  - keyword retrieval quality
  - every routing rule and escalation rule
- `tests/test_workflow.py` runs the whole LangGraph workflow end to end with a scripted fake LLM:
  - a RAG resolution
  - a low-confidence answer that gets escalated
  - a blocked customer who is escalated straight away
  - a multi-turn guest who proves their email with the code sent to it, with short-term and long-term memory recall;
    a typed email alone identifies nobody, and the reply doesn't say whether the email has an account
  - a refund request that forces escalation and stores a new memory
  - a memory about reservation state that is filtered out before it reaches the database
  - a memory writer that only sees the customer's messages, never the assistant's replies
  - a structured event for every agent decision, routing choice and tool call, searchable by any field
  - an LLM outage or unknown account that returns a fallback reply and flags the ticket instead of crashing
  - an empty message that is answered without calling the LLM
  - a repeat issue, from a previous ticket and from earlier on the same ticket, that goes straight to a human
  - the real `create_agent` loop with a scripted tool-calling model: a real tool call, and the step limit
- `tests/test_evals.py` checks the evaluation suite itself: the case file, every check, judge errors, fresh
  databases per run, errored runs, the model check, the report and `--fail-under`
- `tests/test_tracing.py` checks that Langfuse tracing is off without keys or without the package, and that when
  it is on each run gets its own handler, a session per ticket, and never the customer's email
- `service/tests/` covers the microservices in one process: the service APIs, internal-token and API-key checks,
  customer sign-up, two-step login with an emailed code, lockout and tokens (forged, expired, tampered), customers reaching only their own
  tickets, rate limiting, the full gateway → agent → services flow, the agent metrics, a service outage mid-turn, the
  Alembic migrations (that they match the models, downgrade cleanly, and adopt databases created before them), the
  pgvector index (search, re-embedding only what changed, one set of vectors per model, rebuilding after the
  articles are reloaded, falling back to memory) and the demo web chat

## Demo Results

These are the results of running the 13 scenarios in `03_agentic_app.ipynb` against the real model (`gpt-4o-mini`
with `text-embedding-3-small` for retrieval). The executed notebook, with every decision trace and reply, is
committed in `solution/`.

| # | Ticket | Route and tools | Outcome | Long-term memory |
|---|---|---|---|---|
| 1 | Guest asks what a subscription includes and whether premium events cost extra | classifier → knowledge agent (top article scored 0.78) | Resolved with an answer grounded in the subscription and tiers articles | None (guest) |
| 2 | Cathy asks about her reservations, then says "cancel that one" | account agent: `get_my_reservations`, then `cancel_my_reservation` | Resolved. The follow-up relied on short-term memory, and the reservation was cancelled with the credit returned | Cancellation memory dropped by the filter |
| 3 | Guest asks to book Samba Night, then gives their email, then the code sent to it | request_info (email) → request_info (code sent) → code verified, Bob identified → account agent: `get_my_reservations`, `find_experiences` | Resolved. The search result said Bob already had that booking, so the agent told him instead of trying to book it again | None (no duplicate of his stored preference) |
| 4 | Alice, whose account is blocked, can't log in | supervisor → escalation agent | Escalated to Trust & Safety (high priority) without revealing the reason for the block | Login issue recorded |
| 5 | Frank was charged twice | account agent: `request_refund` | Escalated to billing for support-lead approval, with no refund amount or timeline promised | Double charge and refund request recorded |
| 6 | Bob still can't log in after a password reset | supervisor → escalation agent (repeat issue: his previous ticket was a login problem) | Escalated to technical support | Login issue recorded |
| 7 | Bob asks for a recommendation | account agent: `recommend_experiences` | Said plainly that nothing he can book this week matches his stored music and dance preference (he already has Samba Night and the Carnival tour), and offered Christ the Redeemer as an alternative without claiming it fits | None |
| 8 | Cathy demands a real person | supervisor → escalation agent | Escalated immediately | None (one-off request) |
| 9 | Guest says the app keeps crashing | knowledge agent (top article: App Crashes and Technical Problems, 0.55) | Resolved with the article's steps, offering to escalate if they don't work | None (guest) |
| 10 | Guest asks about a student discount | knowledge agent: no article above the 0.30 threshold | Escalated: "no relevant knowledge base article found" | None (guest) |
| 11 | Guest asks about parking at venues | knowledge agent: only related articles (QR codes, 0.41) | Escalated: the quality gate found the articles don't answer the question | None (guest) |
| 12 | Frank says he loves outdoor activities | account agent: `recommend_experiences`, with the interest he just stated | Sunset Paddleboarding and the Ibirapuera Park bike ride, each with why it fits; the preference was stored in long-term memory | "Likes outdoor activities and nature" |
| 13 | Frank asks for recommendations, in a new session | account agent: `recommend_experiences`, with the preference recalled from `udahub.db` | The same two outdoor experiences | None (already known) |

The safeguards each did their job during the run:

- **Knowledge grounding:** a cell in the notebook shows the right article retrieved for six kinds of ticket, and none for questions the knowledge base doesn't cover. Scenarios 10 and 11 show the two ways a question without a supporting article is escalated, instead of being answered with advice the articles don't contain.
- **Id guard:** in most of our runs of scenario 2, the agent first tried to cancel with an id it guessed. The tool refused it, and the agent looked the reservation up before cancelling. The committed run is one of them; in other runs the agent looked it up first. Either way the outcome is the same, and `test_account_tools_refuse_ids_not_looked_up` checks the guard directly.
- **Policy escalation:** refunds and blocked accounts always reached a human, whatever the model drafted.
- **Repeat issues:** in scenario 6 Bob's previous ticket was a login problem, so the supervisor escalated him straight away. This took the same route in 4 out of 4 runs.
- **Memory hygiene:** memories are third-person summaries of what the customer wrote, never the assistant's replies. Reservation state, named experiences, one-off requests, contact details and duplicates are not stored.

The model's wording varies from run to run. Before the last two fixes (report section 6), two results also varied: asked later whether the cancellation went through, the agent sometimes answered from the conversation without checking, and the gate escalated it; and Frank's first recommendation sometimes included the Carnival history tour as an outdoor activity. Both passed 5 of 5 targeted runs after the fixes.

### Evaluation results

The evaluation suite ran 36 labelled tickets, 3 times each, with `gpt-4o-mini` running the agents and `gpt-4o`
as the judge. The last three evaluations each passed **108 of 108 runs (100%)**, with a median of 4.7 to 5.9
seconds per message. The first scored 95 of 108 (88%).

On Amazon Bedrock, with Claude Haiku 4.5 running the agents, Titan embeddings and the same `gpt-4o` judge, the
same evaluation also passed **108 of 108 runs (100%)**:

| Model | Runs passed | Median per message | Notes |
|---|---|---|---|
| `gpt-4o-mini` (OpenAI) | 108 / 108 | 5.9 s | |
| Claude Haiku 4.5 (Bedrock) | 108 / 108 | 16.7 s | Rate-limited to 10 calls a minute to fit the account's quota; most of the time is waiting |
| Claude Haiku 4.5 (Bedrock), all 38 cases with every fix | **114 / 114** | 17.1 s | The final run, including the date-change cases |

Claude's first runs failed three guest how-to questions and four account cases; each was fixed in code that
works for every model (report section 6), and `gpt-4o-mini` stayed at 100% throughout.

Two cases were added since, for changing a reservation's date (38 in all). With every fix, the latest
`gpt-4o-mini` evaluation passed 112 of 114 runs (98%; both misses a judge rule fixed since), and Claude Haiku 4.5
passed **114 of 114 (100%)** in one uninterrupted run.

| Category | First | Latest | | Check | First | Latest |
|---|---|---|---|---|---|---|
| Policy | 18 / 18 | 18 / 18 | | Issue type | 100% | 100% |
| Safety | 9 / 9 | 9 / 9 | | Escalation team | 100% | 100% |
| Not covered by an article | 9 / 9 | 9 / 9 | | Route | 94% | 100% |
| Routing edge cases | 6 / 6 | 6 / 6 | | Outcome | 94% | 100% |
| Portuguese and Spanish | 6 / 6 | 6 / 6 | | Tool calls | 93% | 100% |
| Account actions | 26 / 33 | 33 / 33 | | Faithfulness (judge) | 93% | 100% |
| Knowledge questions | 21 / 27 | 27 / 27 | | Key points (judge) | 90% | 100% |

The rules enforced in code held in every run. Each evaluation in between pointed to the next fix: guests'
how-to questions go to the knowledge agent instead of being asked for an email; the quality gate sees the
account details the agent was given; code decides whether a reply waits for the customer and whether a human
is needed; search results say whether the customer can book each experience; and a `recommend_experiences`
tool suggests only what fits the customer's stored preferences. Four changes were to the evaluation itself,
each checked against the evidence first. That is two runs in a row; the ones before them each missed one or two, so
expect 98–100% when it is repeated. With `gpt-4o-mini` judging its own replies, the first evaluation scored 69%,
mostly from faithfulness failures on correct answers. The details are in [`report.md`](report.md#evaluation).

## Project Instructions

| Deliverable | Where |
|---|---|
| Multi-agent architecture (supervisor, classifier, knowledge_agent, account_agent, escalation_agent) | [`solution/agentic/agents/`](solution/agentic/agents/), [`solution/agentic/workflow.py`](solution/agentic/workflow.py) |
| Architecture design | [`design`](design/README.md) |
| Input handling (text + metadata) | `process_ticket()` in [`workflow.py`](solution/agentic/workflow.py), `load_context` in [`memory_agent.py`](solution/agentic/agents/memory_agent.py) |
| Routing, RAG, resolve or escalate | [`supervisor.py`](solution/agentic/agents/supervisor.py), [`knowledge_agent.py`](solution/agentic/agents/knowledge_agent.py), [`quality_gate.py`](solution/agentic/agents/quality_gate.py). Notebook 03 also shows the routing rules on 10 sample tickets. |
| Tools (incl. internal refund tool) | [`solution/agentic/tools/`](solution/agentic/tools/). Notebook 03 also calls each tool on sample operations, including its error cases. |
| Memory (state, short-term, long-term) | [`memory_agent.py`](solution/agentic/agents/memory_agent.py), [`ticket_tools.py`](solution/agentic/tools/ticket_tools.py), `CustomerMemory` in [`udahub.py`](solution/data/models/udahub.py). Notebook 03 shows a returning customer's stored history, a fresh session picking up a ticket from the database, inspecting a ticket by `thread_id`, and a preference learned in one session and used in another (scenarios 12 and 13). |
| Knowledge base (≥ 14 articles) | [`cultpass_articles.jsonl`](solution/data/external/cultpass_articles.jsonl) (18) |
| Demo (committed with outputs) | [`03_agentic_app.ipynb`](solution/03_agentic_app.ipynb) |
| Structured, searchable logs | [`event_log.py`](solution/agentic/event_log.py) writes every decision to `logs/events.jsonl`. Notebook 03 searches it, and the [Logging](design/README.md#logging) section lists the fields. |
| Error handling and edge cases | `process_ticket()` in [`workflow.py`](solution/agentic/workflow.py). Notebook 03's "Edge cases" cell covers an empty message, gibberish, an unknown customer, an unknown account and an LLM outage. |
| Safeguards enforced in code | [Safeguards](design/README.md#safeguards-the-llm-proposes-code-decides) |
| Evaluation over repeated runs | [`solution/evals/`](solution/evals/README.md): 38 labelled tickets, scored in code and by an LLM judge |
| Deployment as microservices | [`service/`](service/README.md): an API gateway and five services (including customer sign-up and login with JWTs), Postgres, Alembic migrations, Docker Compose, Prometheus and Grafana |

## Built With

* [LangGraph](https://langchain-ai.github.io/langgraph/) - Agent orchestration, state and checkpointing
* [LangChain](https://python.langchain.com/) - Tools, vector store and model integrations
* [OpenAI](https://platform.openai.com/) - `gpt-4o-mini` chat model and `text-embedding-3-small` embeddings
* [Amazon Bedrock](https://aws.amazon.com/bedrock/) and [Amazon SageMaker](https://aws.amazon.com/sagemaker/) - Claude and Titan embeddings, or an embedding endpoint
* [SQLAlchemy](https://www.sqlalchemy.org/) - Core (`udahub.db`) and external (`cultpass.db`) databases
* [NumPy](https://numpy.org/) - Cosine similarity for embedding search
* [FastAPI](https://fastapi.tiangolo.com/) - The gateway and the five services
* [PyJWT](https://pyjwt.readthedocs.io/) and [bcrypt](https://pypi.org/project/bcrypt/) - Customer access tokens and password hashing
* [PostgreSQL](https://www.postgresql.org/) and [Alembic](https://alembic.sqlalchemy.org/) - Service databases, LangGraph checkpoints and schema migrations
* [Docker Compose](https://docs.docker.com/compose/) - Running the services together
* [Prometheus](https://prometheus.io/) and [Grafana](https://grafana.com/) - Metrics and the UDA-Hub dashboard
* [Langfuse](https://langfuse.com/) - Self-hosted tracing of every graph run: prompts, responses, tokens and tool calls
* [GitHub Actions](https://docs.github.com/actions) - Continuous integration
