#!/bin/bash

# Quick start script for running LangChain agent examples

echo "=================================="
echo "LangChain Ollama Agents - Quick Start"
echo "=================================="

# Check if Ollama is running
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "❌ Ollama is not running!"
    echo "Please start Ollama with: ollama serve"
    exit 1
fi

echo "✅ Ollama is running"

# Check if model is available
if ! ollama list | grep -q "llama3.1:8b"; then
    echo "⚠️  Model llama3.1:8b not found"
    echo "Pulling model... (this may take a while)"
    ollama pull llama3.1:8b
fi

echo "✅ Model is available"

# Menu
echo ""
echo "Select an example to run:"
echo ""
echo "Basic Examples:"
echo "  1) Simple ReAct Agent"
echo "  2) Conversational Agent (Interactive)"
echo "  3) Custom Agent"
echo ""
echo "LangGraph Patterns:"
echo "  4) Orchestrator Agent"
echo "  5) Planner Agent"
echo "  6) Multi-Agent System"
echo ""
echo "Advanced Agentic AI:"
echo "  7) MCP Server (Model Context Protocol)"
echo "  8) A2A Protocol (Agent-to-Agent)"
echo "  9) Swarm Intelligence"
echo " 10) Hierarchical Multi-Agent"
echo ""
read -p "Enter choice [1-10]: " choice

case $choice in
    1)
        echo "Running Simple ReAct Agent..."
        uv run 1_simple_react_agent.py
        ;;
    2)
        echo "Running Conversational Agent..."
        uv run 2_conversational_agent.py
        ;;
    3)
        echo "Running Custom Agent..."
        uv run 3_custom_agent.py
        ;;
    4)
        echo "Running Orchestrator Agent..."
        uv run 4_orchestrator_agent.py
        ;;
    5)
        echo "Running Planner Agent..."
        uv run 5_planner_agent.py
        ;;
    6)
        echo "Running Multi-Agent System..."
        uv run 6_multi_agent_system.py
        ;;
    7)
        echo "Running MCP Server Demo..."
        uv run 7_mcp_server.py
        ;;
    8)
        echo "Running A2A Protocol Demo..."
        uv run 8_a2a_protocol.py
        ;;
    9)
        echo "Running Swarm Intelligence Demo..."
        uv run 9_swarm_intelligence.py
        ;;
    10)
        echo "Running Hierarchical Agents Demo..."
        uv run 10_hierarchical_agents.py
        ;;
    *)
        echo "Invalid choice"
        exit 1
        ;;
esac
