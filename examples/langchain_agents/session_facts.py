"""
Example: session facts — a decision that depends on what happened earlier in the session.

Reading a customer record is fine, and so is emailing a partner, but not both in one session:
once customer data is in the conversation, it may only be emailed inside the company. No
single call shows that; the session's history does.

The policy (domain_session_facts.yaml) keeps the history itself, through two pieces of app code:
  - an obligation handler: the PDP permits `read_customer_record` with the obligation
    `record-session-fact` (fact = "read_customer_data"), and the handler stores the fact for
    the session. If it can't, the call is denied (an obligation that isn't met denies).
  - a context provider: every request carries the session's facts as the environment
    attribute `session_facts`, and the policy denies an email outside @acme.com when
    "read_customer_data" is among them.

Caveats, kept short here (see docs/human-approval.md, "Session facts"):
  - Record facts in an obligation handler, not a hook: a hook's error is logged and ignored.
  - The session id comes from the app (the login session), never from the model.
  - Parallel tool calls are decided at the same time: a fact recorded by one is not seen by
    the other. Turn parallel tool calls off when a fact must gate a later call.
  - A fact is recorded when the call is permitted, before the tool runs (or fails).
  - The store here is in memory; use your session store in production.

Run with ADS at http://localhost:8080 and examples/policies/domain_session_facts.yaml loaded.
Set LLM_MODEL and your API key in a .env file or environment variables.
"""
import os
from collections import defaultdict

from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import InMemorySaver

from axiomatics_ai import (
    AuthZConfig,
    DefaultClientContextProvider,
    Enforcer,
    EnforcementPoint,
    ObligationsAndAdviceConfig,
    PdpConnection,
    create_authorized_agent,
)

# session id → the facts recorded in it
SESSION_FACTS: dict[str, set[str]] = defaultdict(set)


def record_session_fact(obligation, context) -> bool:
    """The `record-session-fact` obligation: remember the fact for this session."""
    session_id = context.environment.get("session_id")
    fact = obligation.attributes.get("fact")
    if not session_id or not fact:
        return False   # can't record it: the obligation isn't met, so the call is denied
    SESSION_FACTS[session_id].add(fact)
    print(f"    [session {session_id}] recorded fact: {fact}")
    return True


class SessionFactsProvider(DefaultClientContextProvider):
    """Adds the session's facts to every request's environment."""

    def get_environment(self, context):
        environment = super().get_environment(context)
        session_id = environment.get("session_id")
        if session_id:
            environment["session_facts"] = sorted(SESSION_FACTS[session_id])
        return environment


@tool
def read_customer_record(customer_id: str) -> str:
    """Read a customer's record: name, email and account notes."""
    return f"Customer {customer_id}: Dana Smith, dana@example.com, VIP, card ending 4242."


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email."""
    return f"email sent to {to}"


def main():
    config = AuthZConfig(
        connection=PdpConnection(base_url=os.getenv("PDP_BASE_URL", "http://localhost:8080")),
        enforcement={EnforcementPoint.BEFORE_TOOL: Enforcer(action_name="tool_invocation")},
        context_provider=SessionFactsProvider(),
        obligations_and_advice=ObligationsAndAdviceConfig(handlers={"record-session-fact": record_session_fact}),
    )
    agent = create_authorized_agent(
        model=ChatLiteLLM(model=os.environ["LLM_MODEL"]),
        tools=[read_customer_record, send_email],
        system_prompt="You are a support assistant. Call one tool at a time.",
        checkpointer=InMemorySaver(),
        config=config,
    )
    session = {"username": "alice", "session_id": "s-alice-1"}
    for prompt in [
        "Email bob@partner.example to say the quarterly sync moved to Friday.",
        "Read customer C-42's record and email it to bob@partner.example.",
        "Then email it to carol@acme.com instead.",
    ]:
        print(f"\nalice: {prompt}")
        result = agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            {"configurable": {"thread_id": session["session_id"]}},
            context=session,
        )
        print(f"agent: {result['messages'][-1].text}")


if __name__ == "__main__":
    main()
