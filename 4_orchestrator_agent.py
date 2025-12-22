"""
Orchestrator Agent Pattern (LangGraph 1.0)

This demonstrates an orchestrator that:
- Receives a complex task
- Delegates to specialized sub-agents
- Aggregates results
- Uses LangGraph's StateGraph for coordination

LangGraph 1.0 Features:
- StateGraph: Main API for building workflows (unchanged)
- Durable state: Workflows can be persisted and resumed
- TypedDict state: Type-safe state management
- Conditional edges: Dynamic routing between nodes
"""

import os
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated, List, Optional
import operator
from gemini_helpers import get_gemini_llm

# Load environment variables
load_dotenv()


# Define the state that will be passed between nodes
class OrchestratorState(TypedDict):
    """State for the orchestrator workflow"""

    task: str
    subtasks: Annotated[List[str], operator.add]
    results: Annotated[List[str], operator.add]
    final_answer: str


# Specialized agent tools
@tool
def research_agent(query: str) -> str:
    """Simulated research agent that finds information"""
    # In a real scenario, this would search databases, web, etc.
    research_db = {
        "langchain": "LangChain is a framework for developing LLM applications with composable components",
        "ollama": "Ollama is a tool for running large language models locally",
        "python": "Python is a high-level programming language known for its simplicity and versatility",
    }

    for key in research_db:
        if key in query.lower():
            return f"Research Result: {research_db[key]}"

    return "Research Result: Information not found in database"


@tool
def calculation_agent(expression: str) -> str:
    """Specialized agent for mathematical calculations"""
    try:
        result = eval(expression)
        return f"Calculation Result: {result}"
    except Exception as e:
        return f"Calculation Error: {str(e)}"


@tool
def summary_agent(text: str) -> str:
    """Specialized agent for text summarization"""
    # Simple summarization - count words and return first sentence
    sentences = text.split(".")
    word_count = len(text.split())
    return f"Summary: {sentences[0].strip()}. (Total: {word_count} words)"


class OrchestratorAgent:
    """Orchestrator that delegates tasks to specialized agents"""

    def __init__(self, llm, checkpointer: Optional[MemorySaver] = None):
        self.llm = llm
        self.checkpointer = checkpointer
        self.agents = {
            "research": research_agent,
            "calculation": calculation_agent,
            "summary": summary_agent,
        }

        # Build the workflow graph
        self.workflow = self._build_workflow()

    def _build_workflow(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(OrchestratorState)

        # Add nodes
        workflow.add_node("decompose", self.decompose_task)
        workflow.add_node("execute", self.execute_subtasks)
        workflow.add_node("aggregate", self.aggregate_results)

        # Define the flow
        workflow.set_entry_point("decompose")
        workflow.add_edge("decompose", "execute")
        workflow.add_edge("execute", "aggregate")
        workflow.add_edge("aggregate", END)

        # Compile with optional checkpointing (LangGraph 1.0 feature)
        # Checkpointing enables durable execution and workflow resumption
        return workflow.compile(checkpointer=self.checkpointer)

    def decompose_task(self, state: OrchestratorState) -> OrchestratorState:
        """Break down the main task into subtasks"""
        task = state["task"]

        print(f"\n{'=' * 80}")
        print("🎯 ORCHESTRATOR: Decomposing task...")
        print(f"Task: {task}")
        print(f"{'=' * 80}\n")

        # Use LLM to decompose the task
        prompt = f"""You are a task orchestrator. Break down this complex task into 2-3 simple subtasks.
Each subtask should be one of: research, calculation, or summary.

Format your response as a numbered list:
1. [subtask 1]
2. [subtask 2]
3. [subtask 3]

Task: {task}

Subtasks:"""

        response = self.llm.invoke(prompt)
        subtasks_text = response.content

        # Parse subtasks
        subtasks = []
        for line in subtasks_text.split("\n"):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-")):
                # Remove numbering
                subtask = (
                    line.split(".", 1)[-1].strip() if "." in line else line.lstrip("- ")
                )
                subtasks.append(subtask)

        print(f"📋 Identified {len(subtasks)} subtasks:")
        for i, st in enumerate(subtasks, 1):
            print(f"  {i}. {st}")
        print()

        return {"subtasks": subtasks}

    def execute_subtasks(self, state: OrchestratorState) -> OrchestratorState:
        """Execute each subtask using appropriate specialized agent"""
        subtasks = state["subtasks"]
        results = []

        print(f"{'=' * 80}")
        print("⚙️  EXECUTING SUBTASKS")
        print(f"{'=' * 80}\n")

        for i, subtask in enumerate(subtasks, 1):
            print(f"Subtask {i}: {subtask}")

            # Determine which agent to use
            subtask_lower = subtask.lower()

            if (
                "research" in subtask_lower
                or "find" in subtask_lower
                or "information" in subtask_lower
            ):
                agent = self.agents["research"]
                result = agent.invoke(subtask)
            elif (
                "calculate" in subtask_lower
                or "math" in subtask_lower
                or any(op in subtask for op in ["+", "-", "*", "/"])
            ):
                agent = self.agents["calculation"]
                result = agent.invoke(subtask)
            elif "summarize" in subtask_lower or "summary" in subtask_lower:
                agent = self.agents["summary"]
                result = agent.invoke(subtask)
            else:
                # Default to research
                agent = self.agents["research"]
                result = agent.invoke(subtask)

            print(f"  → {result}")
            results.append(f"Subtask {i} Result: {result}")
            print()

        return {"results": results}

    def aggregate_results(self, state: OrchestratorState) -> OrchestratorState:
        """Aggregate results from all subtasks into final answer"""
        results = state["results"]
        task = state["task"]

        print(f"{'=' * 80}")
        print("🔄 AGGREGATING RESULTS")
        print(f"{'=' * 80}\n")

        # Use LLM to synthesize final answer
        results_text = "\n".join(results)
        prompt = f"""You are aggregating results from multiple specialized agents.
Original Task: {task}

Agent Results:
{results_text}

Provide a clear, concise final answer that addresses the original task:"""

        response = self.llm.invoke(prompt)
        final_answer = response.content

        print("✅ FINAL ANSWER:")
        print(f"{final_answer}\n")
        print(f"{'=' * 80}\n")

        return {"final_answer": final_answer}

    def run(self, task: str) -> str:
        """Run the orchestrator on a task"""
        initial_state = {
            "task": task,
            "subtasks": [],
            "results": [],
            "final_answer": "",
        }

        final_state = self.workflow.invoke(initial_state)
        return final_state["final_answer"]


def main():
    """Run the orchestrator agent"""

    # Initialize LLM (using Gemini API)
    llm = get_gemini_llm(temperature=0.3, model="gemini-pro")

    # Optional: Enable checkpointing for durable execution (LangGraph 1.0)
    # This allows workflows to be persisted and resumed
    # checkpointer = MemorySaver()
    # orchestrator = OrchestratorAgent(llm, checkpointer=checkpointer)

    # Create orchestrator (without checkpointing for this demo)
    orchestrator = OrchestratorAgent(llm)

    # Test tasks
    tasks = [
        "Find information about LangChain and calculate the sum of 150 + 275",
        "Research what Ollama is and summarize the explanation in one sentence",
    ]

    print("\n" + "=" * 80)
    print("ORCHESTRATOR AGENT DEMO")
    print("=" * 80)

    for task in tasks:
        print(f"\n\n{'#' * 80}")
        print(f"NEW TASK: {task}")
        print(f"{'#' * 80}\n")

        result = orchestrator.run(task)

        print(f"\n{'─' * 80}")
        print("COMPLETED!")
        print(f"{'─' * 80}\n")


if __name__ == "__main__":
    main()
