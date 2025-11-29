"""
Agent-to-Agent (A2A) Protocol Communication - Authentic Implementation

This demonstrates the A2A Protocol using industry-standard patterns:
- Message passing between agents following A2A specifications
- Task delegation and collaboration
- Request/Response patterns
- Agent capability discovery

Note: This is an educational implementation following A2A protocol patterns.
For production, consider using official libraries like:
- google-a2a/a2a-python (GitHub)
- python-a2a with MCP integration

Learn more: https://a2a-protocol.org
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.tools import tool
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import json
from datetime import datetime
import uuid

# Load environment variables
load_dotenv()


class MessageType(Enum):
    """A2A Protocol Message Types (following A2A spec patterns)"""
    REQUEST = "request"          # Request an action
    RESPONSE = "response"         # Response to a request
    QUERY = "query"              # Query for information
    INFORM = "inform"            # Inform about state/data
    PROPOSE = "propose"          # Propose a course of action
    ACCEPT = "accept"            # Accept a proposal
    REJECT = "reject"            # Reject a proposal
    DELEGATE = "delegate"        # Delegate a task
    NOTIFY = "notify"            # Notify of an event


@dataclass
class A2AMessage:
    """
    Agent-to-Agent message structure following A2A protocol patterns
    
    Based on A2A specification for agent communication:
    - Unique message ID
    - Clear sender/receiver
    - Message type and content
    - Conversation tracking
    - Metadata for extensibility
    """
    message_id: str
    sender: str
    receiver: str
    message_type: MessageType
    content: Any
    conversation_id: str
    timestamp: str
    metadata: Dict = field(default_factory=dict)
    in_reply_to: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization"""
        return {
            "message_id": self.message_id,
            "sender": self.sender,
            "receiver": self.receiver,
            "type": self.message_type.value,
            "content": self.content,
            "conversation_id": self.conversation_id,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "in_reply_to": self.in_reply_to
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'A2AMessage':
        """Create message from dictionary"""
        return cls(
            message_id=data["message_id"],
            sender=data["sender"],
            receiver=data["receiver"],
            message_type=MessageType(data["type"]),
            content=data["content"],
            conversation_id=data["conversation_id"],
            timestamp=data["timestamp"],
            metadata=data.get("metadata", {}),
            in_reply_to=data.get("in_reply_to")
        )


@dataclass
class AgentCapability:
    """Agent capability description for discovery"""
    name: str
    description: str
    input_schema: Dict
    output_schema: Dict


class A2AAgent:
    """
    Base Agent with A2A Protocol Communication
    
    Following A2A protocol patterns for:
    - Message handling
    - Capability advertisement
    - Task delegation
    - Collaborative problem solving
    """
    
    def __init__(self, name: str, llm=None, specialty: str = "general"):
        self.name = name
        self.llm = llm
        self.specialty = specialty
        self.message_history: List[A2AMessage] = []
        self.capabilities: List[AgentCapability] = []
        self.conversation_contexts: Dict[str, List[A2AMessage]] = {}
    
    def create_message(self, receiver: str, message_type: MessageType, 
                      content: Any, conversation_id: str,
                      in_reply_to: Optional[str] = None) -> A2AMessage:
        """Create a new A2A protocol message"""
        return A2AMessage(
            message_id=str(uuid.uuid4()),
            sender=self.name,
            receiver=receiver,
            message_type=message_type,
            content=content,
            conversation_id=conversation_id,
            timestamp=datetime.utcnow().isoformat(),
            in_reply_to=in_reply_to
        )
    
    def send_message(self, message: A2AMessage) -> A2AMessage:
        """Send a message (adds to history)"""
        self.message_history.append(message)
        
        # Track by conversation
        if message.conversation_id not in self.conversation_contexts:
            self.conversation_contexts[message.conversation_id] = []
        self.conversation_contexts[message.conversation_id].append(message)
        
        print(f"\n📤 {self.name} → {message.receiver}")
        print(f"   Type: {message.message_type.value}")
        print(f"   Content: {message.content}")
        
        return message
    
    def receive_message(self, message: A2AMessage) -> Optional[A2AMessage]:
        """Receive and process a message"""
        self.message_history.append(message)
        
        # Track by conversation
        if message.conversation_id not in self.conversation_contexts:
            self.conversation_contexts[message.conversation_id] = []
        self.conversation_contexts[message.conversation_id].append(message)
        
        print(f"\n📨 {self.name} ← {message.sender}")
        print(f"   Type: {message.message_type.value}")
        print(f"   Content: {message.content}")
        
        # Route based on message type
        handler_map = {
            MessageType.REQUEST: self.handle_request,
            MessageType.QUERY: self.handle_query,
            MessageType.PROPOSE: self.handle_proposal,
            MessageType.DELEGATE: self.handle_delegation,
            MessageType.INFORM: self.handle_inform,
        }
        
        handler = handler_map.get(message.message_type, self.handle_generic)
        return handler(message)
    
    def handle_request(self, message: A2AMessage) -> A2AMessage:
        """Handle a REQUEST message"""
        response_content = f"Processed request: {message.content}"
        
        response = self.create_message(
            receiver=message.sender,
            message_type=MessageType.RESPONSE,
            content=response_content,
            conversation_id=message.conversation_id,
            in_reply_to=message.message_id
        )
        
        return self.send_message(response)
    
    def handle_query(self, message: A2AMessage) -> A2AMessage:
        """Handle a QUERY message"""
        response_content = f"Query result: {message.content}"
        
        response = self.create_message(
            receiver=message.sender,
            message_type=MessageType.RESPONSE,
            content=response_content,
            conversation_id=message.conversation_id,
            in_reply_to=message.message_id
        )
        
        return self.send_message(response)
    
    def handle_proposal(self, message: A2AMessage) -> A2AMessage:
        """Handle a PROPOSE message"""
        # Simple acceptance logic
        response = self.create_message(
            receiver=message.sender,
            message_type=MessageType.ACCEPT,
            content=f"Accepted proposal: {message.content}",
            conversation_id=message.conversation_id,
            in_reply_to=message.message_id
        )
        
        return self.send_message(response)
    
    def handle_delegation(self, message: A2AMessage) -> A2AMessage:
        """Handle a DELEGATE message"""
        response_content = f"Accepted delegation: {message.content}"
        
        response = self.create_message(
            receiver=message.sender,
            message_type=MessageType.ACCEPT,
            content=response_content,
            conversation_id=message.conversation_id,
            in_reply_to=message.message_id
        )
        
        return self.send_message(response)
    
    def handle_inform(self, message: A2AMessage) -> None:
        """Handle an INFORM message (no response needed)"""
        print(f"   ℹ️  Information received: {message.content}")
        return None
    
    def handle_generic(self, message: A2AMessage) -> A2AMessage:
        """Handle other message types"""
        response = self.create_message(
            receiver=message.sender,
            message_type=MessageType.RESPONSE,
            content="Message received",
            conversation_id=message.conversation_id,
            in_reply_to=message.message_id
        )
        
        return self.send_message(response)
    
    def advertise_capabilities(self) -> List[AgentCapability]:
        """Advertise agent capabilities (for discovery)"""
        return self.capabilities


class ResearchAgent(A2AAgent):
    """Specialized agent for research tasks"""
    
    def __init__(self, name: str, llm):
        super().__init__(name, llm, specialty="research")
        
        # Define capabilities
        self.capabilities = [
            AgentCapability(
                name="web_search",
                description="Search the web for information",
                input_schema={"query": "string"},
                output_schema={"results": "list"}
            ),
            AgentCapability(
                name="summarize",
                description="Summarize research findings",
                input_schema={"content": "string"},
                output_schema={"summary": "string"}
            )
        ]
    
    def handle_request(self, message: A2AMessage) -> A2AMessage:
        """Handle research requests"""
        task = message.content
        
        print(f"   🔬 Conducting research on: {task}")
        
        # Use LLM for research
        if self.llm:
            prompt = f"Provide a brief research summary about: {task}"
            result = self.llm.invoke(prompt)
            research_result = result.content if hasattr(result, 'content') else str(result)
        else:
            research_result = f"Research completed on: {task}"
        
        response = self.create_message(
            receiver=message.sender,
            message_type=MessageType.RESPONSE,
            content=research_result,
            conversation_id=message.conversation_id,
            in_reply_to=message.message_id
        )
        
        return self.send_message(response)


class AnalysisAgent(A2AAgent):
    """Specialized agent for data analysis"""
    
    def __init__(self, name: str, llm):
        super().__init__(name, llm, specialty="analysis")
        
        self.capabilities = [
            AgentCapability(
                name="analyze_data",
                description="Analyze data and provide insights",
                input_schema={"data": "any"},
                output_schema={"insights": "string"}
            )
        ]
    
    def handle_request(self, message: A2AMessage) -> A2AMessage:
        """Handle analysis requests"""
        data = message.content
        
        print(f"   📊 Analyzing: {data}")
        
        # Use LLM for analysis
        if self.llm:
            prompt = f"Analyze the following and provide insights: {data}"
            result = self.llm.invoke(prompt)
            analysis_result = result.content if hasattr(result, 'content') else str(result)
        else:
            analysis_result = f"Analysis completed on: {data}"
        
        response = self.create_message(
            receiver=message.sender,
            message_type=MessageType.RESPONSE,
            content=analysis_result,
            conversation_id=message.conversation_id,
            in_reply_to=message.message_id
        )
        
        return self.send_message(response)


class CoordinatorAgent(A2AAgent):
    """Coordinator agent that delegates tasks to specialists"""
    
    def __init__(self, name: str, llm):
        super().__init__(name, llm, specialty="coordination")
        self.available_agents: Dict[str, A2AAgent] = {}
    
    def register_agent(self, agent: A2AAgent):
        """Register a specialist agent"""
        self.available_agents[agent.name] = agent
        print(f"✅ Registered agent: {agent.name} ({agent.specialty})")
    
    def delegate_task(self, task: str, specialist_name: str, conversation_id: str) -> A2AMessage:
        """Delegate a task to a specialist agent"""
        if specialist_name not in self.available_agents:
            print(f"❌ Agent {specialist_name} not found")
            return None
        
        # Create delegation message
        message = self.create_message(
            receiver=specialist_name,
            message_type=MessageType.DELEGATE,
            content=task,
            conversation_id=conversation_id
        )
        
        self.send_message(message)
        
        # Send to specialist
        specialist = self.available_agents[specialist_name]
        response = specialist.receive_message(message)
        
        # Receive response
        if response:
            self.receive_message(response)
        
        return response


def main():
    """Demonstrate A2A Protocol Communication"""
    
    print("=" * 80)
    print("AGENT-TO-AGENT (A2A) PROTOCOL DEMONSTRATION")
    print("=" * 80)
    print()
    print("Following A2A Protocol patterns for agent communication")
    print("Learn more: https://a2a-protocol.org")
    print()
    
    # Initialize LLM
    llm = ChatOllama(
        model=os.getenv("MODEL_NAME", "llama3.1:8b-instruct-q8_0"),
        temperature=0.7
    )
    
    # Create agents
    coordinator = CoordinatorAgent("Coordinator", llm)
    researcher = ResearchAgent("Researcher", llm)
    analyst = AnalysisAgent("Analyst", llm)
    
    # Register specialists with coordinator
    print("🔧 Setting up A2A Multi-Agent System...")
    print()
    coordinator.register_agent(researcher)
    coordinator.register_agent(analyst)
    
    print()
    print("=" * 80)
    print("SCENARIO: Collaborative Research and Analysis")
    print("=" * 80)
    
    conversation_id = str(uuid.uuid4())
    
    # Task 1: Research
    print("\n📋 Task 1: Research on AI Agents")
    print("-" * 80)
    coordinator.delegate_task(
        task="What are the latest trends in AI agents?",
        specialist_name="Researcher",
        conversation_id=conversation_id
    )
    
    # Task 2: Analysis
    print("\n📋 Task 2: Analyze Research Data")
    print("-" * 80)
    coordinator.delegate_task(
        task="AI agents are becoming more autonomous and collaborative",
        specialist_name="Analyst",
        conversation_id=conversation_id
    )
    
    # Direct agent-to-agent communication
    print("\n📋 Task 3: Direct Agent Communication")
    print("-" * 80)
    
    # Researcher queries Analyst
    query_msg = researcher.create_message(
        receiver="Analyst",
        message_type=MessageType.QUERY,
        content="What metrics should I use for evaluating AI agents?",
        conversation_id=conversation_id
    )
    
    researcher.send_message(query_msg)
    response = analyst.receive_message(query_msg)
    if response:
        researcher.receive_message(response)
    
    # Summary
    print("\n" + "=" * 80)
    print("CONVERSATION SUMMARY")
    print("=" * 80)
    print(f"Conversation ID: {conversation_id}")
    print(f"Total messages: {len(coordinator.conversation_contexts.get(conversation_id, []))}")
    print()
    
    print("Message Flow:")
    for msg in coordinator.conversation_contexts.get(conversation_id, [])[:10]:
        print(f"  {msg.sender} → {msg.receiver}: {msg.message_type.value}")
    
    print()
    print("=" * 80)
    print("✅ A2A Protocol Communication Demonstration Complete!")
    print("=" * 80)
    print()
    print("Key Concepts Demonstrated:")
    print("✓ Message-based communication (A2A Protocol patterns)")
    print("✓ Task delegation between agents")
    print("✓ Capability-based agent design")
    print("✓ Request/Response patterns")
    print("✓ Conversation tracking")
    print()
    print("Note: For production use, consider:")
    print("  - google-a2a/a2a-python (Official SDK)")
    print("  - python-a2a with MCP integration")
    print("  - A2A Protocol: https://a2a-protocol.org")


if __name__ == "__main__":
    main()
