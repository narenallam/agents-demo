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
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate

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
    
    # Create a prompt template for the ReAct agent
    prompt = PromptTemplate.from_template("""Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}""")
    
    # Create the ReAct agent using modern LangChain
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False, handle_parsing_errors=True)
    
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
        result = agent_executor.invoke({"input": query})
        
        # Extract the final answer
        answer = result.get("output", "No answer generated")
        
        print(f"{'─' * 80}")
        print(f"Final Answer: {answer}")
        print(f"{'─' * 80}\n")


if __name__ == "__main__":
    main()
