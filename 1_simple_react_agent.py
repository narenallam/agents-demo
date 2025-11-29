"""
Simple ReAct Agent with LangChain

This demonstrates a basic agent that can:
- Answer questions using reasoning
- Use tools when needed
- Show its thought process
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent

# Load environment variables
load_dotenv()


# Define some simple tools for the agent using @tool decorator
@tool
def calculator(expression: str) -> str:
    """Evaluates a mathematical expression"""
    try:
        result = eval(expression)
        return f"The result is: {result}"
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def get_word_count(text: str) -> str:
    """Counts the number of words in a text"""
    word_count = len(text.split())
    return f"The text contains {word_count} words"


@tool
def reverse_text(text: str) -> str:
    """Reverses the input text"""
    return text[::-1]


# Create tools list
tools = [calculator, get_word_count, reverse_text]


def main():
    """Run the ReAct agent"""
    
    # Initialize the LLM (using Ollama with local model)
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0
    )
    
    # Create the ReAct agent using modern LangChain
    # Note: create_agent handles prompts internally
    agent_executor = create_agent(llm, tools)
    
    # Example queries
    queries = [
        "What is 25 * 4 + 10?",
        "How many words are in this sentence: 'LangChain makes building AI agents easy'?",
        "Can you reverse the text 'Hello World'?",
        "What is 100 divided by 5, and then reverse that number as text?"
    ]
    
    print("=" * 80)
    print("ReAct Agent Demo")
    print("=" * 80)
    
    for query in queries:
        print(f"\n{'=' * 80}")
        print(f"Query: {query}")
        print(f"{'=' * 80}\n")
        
        # Invoke the agent
        result = agent_executor.invoke({"messages": [("user", query)]})
        
        # Extract the final answer from messages
        messages = result.get("messages", [])
        answer = messages[-1].content if messages else "No answer generated"
        
        print(f"{'─' * 80}")
        print(f"Final Answer: {answer}")
        print(f"{'─' * 80}\n")


if __name__ == "__main__":
    main()
