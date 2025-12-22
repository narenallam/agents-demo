"""
Custom Agent Behavior Using create_agent() with Middleware

This demonstrates achieving similar custom behavior using LangChain 1.0's
create_agent() with middleware hooks instead of manual AgentAction/AgentFinish
parsing.

This is the MODERN approach for production code.
"""

import os
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from typing import Any
from gemini_helpers import get_gemini_llm

# Load environment variables
load_dotenv()


# Define tools using @tool decorator
@tool
def multiply(expression: str) -> str:
    """Multiply two numbers. Input format: 'number1,number2'"""
    try:
        nums = [float(x.strip()) for x in expression.split(",")]
        if len(nums) != 2:
            err_msg = "Error: Please provide exactly two numbers " "separated by comma"
            return err_msg
        result = nums[0] * nums[1]
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def text_length(text: str) -> str:
    """Get the length of a text"""
    return str(len(text))


@tool
def to_uppercase(text: str) -> str:
    """Convert text to uppercase"""
    return text.upper()


class VerboseLoggingMiddleware(AgentMiddleware):
    """
    Custom middleware to add verbose logging similar to custom agent.

    This demonstrates how to achieve custom behavior using middleware
    instead of manual AgentAction/AgentFinish parsing.

    Note: Middleware API uses state/runtime pattern, not request/response.
    """

    def __init__(self, verbose: bool = True):
        super().__init__()
        self.verbose = verbose
        self.iteration_count = 0

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Called before each LLM call"""
        if self.verbose:
            self.iteration_count += 1
            print(f"\n{'=' * 80}")
            print(f"Iteration {self.iteration_count}")
            print(f"{'=' * 80}\n")
        return None

    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Called after each LLM response"""
        if self.verbose:
            # Extract messages from state
            messages = state.get("messages", [])
            if messages:
                last_msg = messages[-1]
                if hasattr(last_msg, "content"):
                    print(f"Agent Thought:\n{last_msg.content}\n")
        return None

    def wrap_tool_call(
        self,
        request: Any,
        handler: Any,
    ) -> Any:
        """Called around each tool call"""
        if self.verbose:
            # ToolCallRequest has tool_call (TypedDict) with name and args
            tool_call = getattr(request, "tool_call", None)
            if tool_call:
                # ToolCall is a TypedDict, access like dictionary
                tool_name = tool_call.get("name", "unknown")
                tool_args = tool_call.get("args", {})
            else:
                # Fallback: try to get from tool attribute
                tool = getattr(request, "tool", None)
                tool_name = getattr(tool, "name", "unknown") if tool else "unknown"
                tool_args = {}
            print(f"Executing Tool: {tool_name}")
            print(f"Input: {tool_args}\n")

        # Execute the tool
        response = handler(request)

        if self.verbose:
            # Extract content from response (ToolMessage has content)
            content = getattr(response, "content", str(response))
            print(f"Observation: {content}\n")

        return response


def main():
    """Run the agent using create_agent with custom middleware"""

    # Initialize LLM (using Gemini API)
    llm = get_gemini_llm(temperature=0, model="gemini-pro")

    # Define tools list
    tools = [multiply, text_length, to_uppercase]

    # Create middleware for verbose logging
    verbose_middleware = VerboseLoggingMiddleware(verbose=True)

    # Create agent using LangChain 1.0 create_agent
    # This handles AgentAction/AgentFinish parsing automatically
    agent = create_agent(
        llm,
        tools,
        middleware=[verbose_middleware],
        system_prompt=(
            "You are a helpful AI assistant with access to tools. "
            "Think step by step and use tools when necessary. "
            "When you have the final answer, provide it clearly."
        ),
    )

    # Test queries
    queries = [
        "What is 15 multiplied by 8?",
        "Convert 'hello world' to uppercase",
        "What is the length of the text 'LangChain is awesome'?",
    ]

    print("=" * 80)
    print("Custom Agent Demo (using create_agent + middleware)")
    print("=" * 80)

    for query in queries:
        print(f"\n\nQuery: {query}")
        print("─" * 80)

        # Invoke agent - AgentAction/AgentFinish handled automatically
        result = agent.invoke({"messages": [{"role": "user", "content": query}]})

        # Extract final answer
        messages = result.get("messages", [])
        answer = messages[-1].content if messages else "No response"

        print(f"\n{'─' * 80}")
        print(f"Final Answer: {answer}")
        print(f"{'─' * 80}\n")


if __name__ == "__main__":
    main()
