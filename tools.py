
import json
import os
import requests
from dotenv import load_dotenv

load_dotenv(override=True)

PUSHOVER_USER = os.getenv("PUSHOVER_USER")
PUSHOVER_TOKEN = os.getenv("PUSHOVER_TOKEN")

PUSHOVER_URL = "https://api.pushover.net/1/messages.json"


def push(text):
    if not PUSHOVER_USER or not PUSHOVER_TOKEN:
        raise RuntimeError("Pushover credentials are missing.")

    response = requests.post(
        PUSHOVER_URL,
        data={
            "token": PUSHOVER_TOKEN,
            "user": PUSHOVER_USER,
            "message": text,
        },
        timeout=10,
    )

    response.raise_for_status()
    return response.json()


def record_user_details(
    email,
    name="Name not provided",
    notes="Not provided"
):
    push(
        f"New website lead!\n"
        f"Name: {name}\n"
        f"Email: {email}\n"
        f"Notes: {notes}"
    )

    return "User details successfully recorded."


def record_unknown_question(question):
    push(
        f"Unknown question asked on the website:\n{question}"
    )

    return "Unknown question successfully recorded."


# Tool definitions

record_user_details_json = {
    "name": "record_user_details",
    "description": (
        "Record a visitor's contact details when they provide "
        "their email address and express interest in connecting."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "Visitor's email address"
            },
            "name": {
                "type": "string",
                "description": "Visitor's name, if provided"
            },
            "notes": {
                "type": "string",
                "description": "Additional conversation context"
            }
        },
        "required": ["email"]
    }
}


record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": (
        "Record a question that cannot be answered "
        "using the available professional information."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The unanswered question"
            }
        },
        "required": ["question"]
    }
}


tools = [
    {
        "type": "function",
        "function": record_user_details_json
    },
    {
        "type": "function",
        "function": record_unknown_question_json
    }
]


tool_map = {
    "record_user_details": record_user_details,
    "record_unknown_question": record_unknown_question
}


def handle_tool_calls(tool_calls):

    results = []

    for tool_call in tool_calls:

        tool_name = tool_call.function.name

        try:
            arguments = json.loads(
                tool_call.function.arguments or "{}"
            )

            print(f"Tool called: {tool_name}", flush=True)

            tool = tool_map.get(tool_name)

            if tool is None:
                raise ValueError(f"Unknown tool: {tool_name}")

            result = tool(**arguments)

        except Exception as e:
            print(f"TOOL ERROR: {repr(e)}", flush=True)
            result = f"Tool execution failed: {str(e)}"

        results.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result)
        })

    return results
