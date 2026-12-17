
import os
import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

from context import TWIN_SYSTEM_PROMPT
from tools import tools, handle_tool_calls

# Load environment variables
load_dotenv()

# Check API key
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

# Gemini initialization
gemini = OpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

MODEL_NAME = "gemini-3.5-flash"


def chat(message, history):

    messages = [
        {
            "role": "system",
            "content": TWIN_SYSTEM_PROMPT
        }
    ]

    # Add previous conversation
    for h in history:

        if h.get("role") not in ("user", "assistant"):
            continue

        content = h.get("content")

        if isinstance(content, str) and content.strip():
            messages.append({
                "role": h["role"],
                "content": content
            })

    # Add current user message
    messages.append({
        "role": "user",
        "content": message
    })

    try:

        response = gemini.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        # Handle tool calls
        max_tool_iterations = 5
        iteration = 0

        while (
            response.choices[0].finish_reason == "tool_calls"
            and iteration < max_tool_iterations
        ):

            iteration += 1

            assistant_message = response.choices[0].message

            # Preserve assistant tool call request
            messages.append(
                assistant_message.model_dump(exclude_none=True)
            )

            # Execute tools
            results = handle_tool_calls(
                assistant_message.tool_calls
            )

            messages.extend(results)

            # Ask Gemini to continue
            response = gemini.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                tools=tools,
                tool_choice="auto"
            )

        if response.choices[0].finish_reason == "tool_calls":
            return "I'm having trouble completing that request. Please try again."

        return (
            response.choices[0].message.content
            or "I'm sorry, I couldn't generate a response."
        )

    except Exception as e:

        print("ERROR TYPE:", type(e).__name__)
        print("ERROR DETAILS:", repr(e))

        if getattr(e, "response", None) is not None:
            print("API RESPONSE:", e.response.text)

        return "I'm experiencing a technical issue. Please try again."


# Gradio interface
demo = gr.ChatInterface(
    fn=chat,
    type="messages",
    title="My AI Digital Twin",
    description="Chat with my AI Digital Twin."
)

if __name__ == "__main__":
    demo.launch()
