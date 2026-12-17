import os
import traceback
import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

from context import TWIN_SYSTEM_PROMPT
from tools import tools, handle_tool_calls

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise RuntimeError("GOOGLE_API_KEY environment variable is missing.")

gemini = OpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

MODEL_NAME = "gemini-3.5-flash"
MAX_TOOL_ITERATIONS = 5


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        ).strip()
    return ""


def chat(message: str, history: list[dict]) -> str:
    messages = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]

    for turn in history:
        role = turn.get("role")
        text = _extract_text(turn.get("content"))
        if role in ("user", "assistant") and text:
            messages.append({"role": role, "content": text})

    messages.append({"role": "user", "content": message})

    try:
        for _ in range(MAX_TOOL_ITERATIONS):
            response = gemini.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            choice = response.choices[0]

            if choice.finish_reason != "tool_calls":
                return choice.message.content or "I'm sorry, I couldn't generate a response."

            messages.append(choice.message.model_dump(exclude_none=True))
            messages.extend(handle_tool_calls(choice.message.tool_calls))

        return "I'm having trouble completing that request. Please try again."

    except Exception:
        traceback.print_exc()
        return "I'm experiencing a technical issue. Please try again."


demo = gr.ChatInterface(
    fn=chat,
    title="My AI Digital Twin",
    description="Chat with my AI Digital Twin.",
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000)),
    )
