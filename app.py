import os
import json
import gradio as gr

from dotenv import load_dotenv
from openai import OpenAI

from tool_schemas import tools

from tools import (
    check_order_status,
    search_products,
    cancel_order,
    check_refund_eligibility,
    ticket_inquiry,
    send_support_email
)

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


SYSTEM_PROMPT = """
You are TechStore's AI Customer Support Assistant.

You have access to six tools.

Always use the appropriate tool.

If a customer reports an issue that cannot be solved using the other tools, such as:

- duplicate charge
- payment issue
- fraud
- damaged order
- missing package
- account problem

and the customer provides an order ID, call send_support_email.

Never tell the customer to contact support manually if the email tool is available.
"""


def respond(message, history):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # Gradio 6 history
    for msg in history:
        messages.append(msg)

    messages.append(
        {
            "role": "user",
            "content": message
        }
    )

    response = client.chat.completions.create(
        model="gpt-5.4-mini",
        messages=messages,
        tools=tools
    )

    assistant_message = response.choices[0].message

        # If GPT wants to call a tool
    if assistant_message.tool_calls:

        tool_call = assistant_message.tool_calls[0]

        function_name = tool_call.function.name

        arguments = json.loads(tool_call.function.arguments)

        # Call the correct Python function
        if function_name == "check_order_status":

            result = check_order_status(
                arguments["order_id"]
            )

        elif function_name == "search_products":

            result = search_products(
                arguments["keyword"]
            )

        elif function_name == "cancel_order":

            result = cancel_order(
                arguments["order_id"]
            )

        elif function_name == "check_refund_eligibility":

            result = check_refund_eligibility(
                arguments["order_id"]
            )

        elif function_name == "ticket_inquiry":

            result = ticket_inquiry(
                arguments["ticket_id"]
            )

        elif function_name == "send_support_email":

            result = send_support_email(
                arguments["order_id"],
                arguments["issue"]
            )

        else:

            result = {
                "error": "Unknown tool."
            }

                # Give the tool result back to GPT
        messages.append(assistant_message)

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result)
            }
        )

        final_response = client.chat.completions.create(
            model="gpt-5.4-mini",
            messages=messages
        )

        return final_response.choices[0].message.content

    # GPT answered normally
    return assistant_message.content

# -----------------------
# Gradio Chat Interface
# -----------------------

demo = gr.ChatInterface(
    fn=respond,
    title=" TechStore AI Customer Support",
    description="Ask about orders, products, refunds, tickets, or customer support.",
    examples=[
        "Where is order 1001?",
        "Find laptops",
        "Cancel order 1001",
        "Is order 1002 eligible for a refund?",
        "Check ticket T1001",
        "I was charged twice. Please contact support."
    ]
)

if __name__ == "__main__":
    demo.launch()