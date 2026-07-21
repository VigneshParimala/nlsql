import os
from dotenv import load_dotenv
from getpass import getpass
import json
import sqlite3
from pathlib import Path
import pandas as pd
import random
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import logging
import pathlib

# Load variables from .env
load_dotenv()
LOG_DIR = pathlib.Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=LOG_DIR / "agent.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# If the key is not found in .env or the environment, prompt the user
if "OPENAI_API_KEY" not in os.environ:
    os.environ["OPENAI_API_KEY"] = getpass("Enter OpenAI API Key: ")

api_key = os.environ["OPENAI_API_KEY"]

DB = Path("spacex_launches.db")
SCHEMA = Path("schema.md").read_text()
SPECS = json.loads(Path("vehicle_specs.json").read_text())

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


FORBIDDEN = ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE")

@tool
def query_launches(sql: str) -> str:
    """Run a read-only SELECT query on the SQLite `launches` table.

    The launches table has columns:
      launch_id, mission_name, vehicle, payload_type, payload_kg,
      destination, success, launch_date, customer.

    Returns the result rows as a JSON-style list of dicts (truncated to 50 rows).
    Refuses any non-SELECT statement.
    """
    logger.info("query_launches tool execution started")
    logger.info("-" * 50)
    logger.info(f"Query: {sql}")
    logger.info("-" * 50)
    upper = sql.upper()
    for w in FORBIDDEN:
        if w in upper:
            return f"REFUSED: SQL contains {w}"
    if "FROM LAUNCHES" not in upper.replace("\n", " "):
        return "REFUSED: SQL must read from launches"
    if "LIMIT" not in upper and not any(a in upper for a in ("COUNT(", "SUM(", "AVG(", "MIN(", "MAX(", "GROUP BY")):
        sql = sql.rstrip(";\n ") + " LIMIT 50"
    try:
        con = sqlite3.connect(DB)
        con.row_factory = sqlite3.Row
        logger.info(f"Connection to : {DB} is established for query execution")
        rows = [dict(r) for r in con.execute(sql).fetchall()]
        con.close()
    except Exception as e:
        return f"SQL ERROR: {e}"
    logger.info("query_launches tool execution Ended")
    return json.dumps(rows[:50])
    


@tool
def vehicle_specs(vehicle: str) -> str:
    """Look up technical specifications for a SpaceX rocket family.

    Allowed values for `vehicle`: 'Falcon 1', 'Falcon 9', 'Falcon Heavy', 'Starship'.

    Returns the spec sheet as a JSON object: thrust_kn, height_m, mass_kg,
    payload_to_leo_kg, reusable, active, first_flight, manufacturer, notes.
    """
    logger.info("vehicle_specs tool execution started")
    spec = SPECS.get(vehicle)
    if spec is None:
        return f"UNKNOWN VEHICLE: {vehicle!r}. Allowed: {list(SPECS.keys())}"
    logger.info("vehicle_specs tool execution Ended")
    return json.dumps(spec)

@tool
def compare(a: str, b: str, label: str) -> str:
    """Compare two values and return a labeled string."""
    logger.info("compare tool execution started")
    logger.info("compare tool execution Ended")
    return f"{label}: a={a}, b={b}"

@tool
def random_number() -> str:
    """Returns a random number between 1 and 500."""
    logger.info("random_number tool execution started")
    logger.info("random_number tool execution Ended")
    return str(random.randint(1, 500))

tools = [query_launches, vehicle_specs, compare, random_number]
TOOLS_BY_NAME = {t.name: t for t in tools}
logger.info(f"Tools defined: {[t.name for t in tools]}")

agent_llm = llm.bind_tools(tools)

logger.info(f"Check simple question and inspect the response: {agent_llm.invoke([
  SystemMessage(content="You answer questions using the tools provided."),
    HumanMessage(content="What is the thrust of Falcon 9?"),
])}")

AGENT_SYSTEM = f"""You are an analyst with access to two tools:

1. `query_launches(sql)` - run a SELECT query on the SQLite launches table.
2. `vehicle_specs(vehicle)` - look up technical specs for a SpaceX rocket.

Use the tools to gather facts. When you have enough information, answer the user
in one short paragraph. Cite numbers exactly. If a tool returns an error or no rows,
say so honestly.

Do not call a tool if you can answer from prior tool results. Do not guess - look up.

Schema for the SQL tool:

{SCHEMA}
"""

logger.info(f"AGENT_SYSTEM response: {AGENT_SYSTEM[:600]}")

def run_agent(question, max_iters=8, verbose=True):
    messages = [
        SystemMessage(content=AGENT_SYSTEM),
        HumanMessage(content=question),
    ]
    logger.info("run_agent execution started")
    logger.info("-" * 50)
    if verbose:
        logger.info(f"USER: {question}\n")

    for step in range(1, max_iters + 1):
        response = agent_llm.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            # Final answer
            if verbose:
                logger.info(f"--- step {step}: final answer ---")
                logger.info(response.content)
            return response.content

        # Run each tool the LLM asked for
        for call in response.tool_calls:
            name = call["name"]
            args = call["args"]
            if verbose:
                logger.info(f"--- step {step}: action ---")
                logger.info(f"  tool: {name}")
                logger.info(f"  args: {args}")
            tool_fn = TOOLS_BY_NAME[name]
            result = tool_fn.invoke(args)
            if verbose:
                short = result[:240] + ("..." if len(result) > 240 else "")
                logger.info(f"  observation: {short}\n")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    logger.info("run_agent execution Ended")
    
    return "Agent hit max iterations without finishing."
