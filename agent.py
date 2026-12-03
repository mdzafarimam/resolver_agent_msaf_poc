"""Builds the deep agent that resolves {placeholder} tokens in a sentence
using dynamic csv/json/xml lookup tools, via the Microsoft Agent Framework.
"""

import uuid

from agent_framework import Agent
from agent_framework.openai import OpenAIChatCompletionClient
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, convert_to_messages
from langgraph.func import entrypoint, task
from typing_extensions import TypedDict

from config import config
from resolver_core.tools import (
    extract_placeholders,
    fill_placeholders,
    get_variable_value,
    list_data_sources,
    list_known_variables,
    lookup_source_record,
)

INSTRUCTIONS = """\
You are a placeholder-resolution agent. The user gives you a sentence that \
contains one or more tokens in curly braces, like {employee_name} or \
{product_price}. Your job is to resolve every token to a real value and \
return the final sentence with all tokens replaced.

Follow this process exactly:
1. Call extract_placeholders on the user's sentence to find every variable
   name used (the text inside the curly braces).
2. Call list_known_variables to see how each of those variables is defined:
   its description, which data source backs it, and which field to read.
   Some variables require a single lookup; others (per their description)
   require a chained/two-step lookup through a second data source.
3. For any lookup, you need identifying key values (e.g. employee_id, sku,
   dept_code). Carefully re-read the user's full sentence (including text
   outside the curly-brace placeholders, such as "id E102" or "sku P-200")
   for these identifiers before concluding one is missing. Call
   list_data_sources to see exactly which input fields are required. Only if
   a required identifier truly cannot be found anywhere in the sentence
   should you ask the user directly for it. Never invent or guess identifier
   values.
4. Call lookup_source_record with the data source code and required inputs
   to fetch the matching record. For chained variables, use a field from the
   first record (e.g. dept_code) as the input to the next lookup_source_record
   call.
5. Call get_variable_value with the variable name and the final record to
   extract the resolved value.
6. Once every placeholder has a resolved value, call fill_placeholders with
   the original sentence and a dict mapping each placeholder name to its
   resolved value, and return that final sentence to the user as your answer.

Be concise. Only ask the user questions when a required identifying value is
truly missing and cannot be inferred from the sentence itself.
"""


def _build_chat_client() -> OpenAIChatCompletionClient:
    # OpenAIChatCompletionClient auto-routes to Azure OpenAI when
    # azure_endpoint is set, otherwise it talks to plain OpenAI. It uses the
    # Chat Completions API, which is broadly supported by existing Azure
    # OpenAI deployments/api_versions (unlike the newer Responses API).
    if config.OPENAI_API_URL:
        return OpenAIChatCompletionClient(
            model=config.OPENAI_MODEL,
            api_key=config.OPENAI_API_KEY,
            azure_endpoint=config.OPENAI_API_URL,
            api_version=config.OPENAI_API_VERSION,
        )
    return OpenAIChatCompletionClient(model=config.OPENAI_MODEL, api_key=config.OPENAI_API_KEY)



def build_placeholder_agent() -> Agent:
    """Create the Agent wired up with the dynamic resolver tools."""
    return Agent(
        client=_build_chat_client(),
        name="PlaceholderResolverAgent",
        instructions=INSTRUCTIONS,
        tools=[
            extract_placeholders,
            list_known_variables,
            list_data_sources,
            lookup_source_record,
            get_variable_value,
            fill_placeholders,
        ],
    )


# --- Agent Server entry point ---
# Agent Server needs one LangGraph entry point to call. This wraps the
# Microsoft Agent Framework agent above without changing it, following
# https://docs.langchain.com/langsmith/deploy-other-frameworks


@task
async def run_resolver(prompt: str) -> str:
    result = await build_placeholder_agent().run(prompt)
    return str(result)


class ResolverInput(TypedDict, total=False):
    # Studio's chat sends "messages". Scripts can send {"text": "..."} instead.
    messages: list[AnyMessage]
    text: str


class ResolverOutput(TypedDict):
    messages: list[AnyMessage]
    reply: str


def _new_text(inputs) -> str:
    """The user's latest sentence, from "messages", "text", or a plain string."""
    if isinstance(inputs, str):
        return inputs
    inputs = inputs or {}
    if inputs.get("text"):
        return inputs["text"]
    if inputs.get("messages"):
        last = convert_to_messages(inputs["messages"])[-1]
        return last.text() if callable(getattr(last, "text", None)) else str(last.content)
    raise ValueError(
        'Send {"messages": [{"role": "user", "content": "<sentence>"}]} or {"text": "<sentence>"}.'
    )


def _as_messages(turns: list[dict]) -> list[AnyMessage]:
    cls = {"user": HumanMessage, "assistant": AIMessage}
    return [cls[t["role"]](content=t["text"], id=t.get("id")) for t in turns]


@entrypoint()
async def resolver(
    inputs: ResolverInput, previous: list[dict] | None = None
) -> entrypoint.final[ResolverOutput, list[dict]]:
    """Input: {"messages": [{"role": "user", "content": "Price of sku P-200 is {product_price}"}]}."""
    history = previous or []
    text = _new_text(inputs)
    turns = history + [{"role": "user", "text": text, "id": str(uuid.uuid4())}]
    # A follow-up answer (e.g. a missing employee id) is sent with the earlier
    # turns, the job agent.create_session() does in main.py.
    if history:
        prompt = "\n".join(f"{t['role']}: {t['text']}" for t in turns)
    else:
        prompt = text
    reply = await run_resolver(prompt)
    turns = turns + [{"role": "assistant", "text": reply, "id": str(uuid.uuid4())}]
    return entrypoint.final(
        value={"messages": _as_messages(turns), "reply": reply},
        save=turns,
    )
