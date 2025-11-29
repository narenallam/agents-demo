"""
Pydantic v2 for AI Engineering - Real-World Use Cases

This demonstrates essential Pydantic v2 patterns for AI Engineering:

1. LLM Output Validation - Ensure AI responses match expected schema
2. Agent Communication - Type-safe message passing
3. RAG Pipeline Validation - Validate retrieval and generation
4. Tool Calling - Structured tool inputs/outputs
5. Prompt Templates - Validate template variables
6. Multi-Agent Systems - Coordinate agent messages
7. Production Safety - Input sanitization and validation
8. API Integration - Validate external AI service calls

Perfect for production AI systems requiring reliability and type safety.
"""

import os
from dotenv import load_dotenv
from pydantic import (
    BaseModel, 
    Field, 
    field_validator, 
    model_validator,
    ConfigDict,
    ValidationError
)
from typing import Optional, List, Dict, Any, Literal, Union
from enum import Enum
from datetime import datetime
import uuid
import json

# Load environment variables
load_dotenv()


# ============================================================================
# USE CASE 1: LLM OUTPUT VALIDATION
# ============================================================================

class Sentiment(str, Enum):
    """Sentiment classification"""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


class SentimentAnalysis(BaseModel):
    """
    Validate LLM sentiment analysis output
    
    Use Case: Ensure LLM returns properly structured sentiment data
    """
    model_config = ConfigDict(str_strip_whitespace=True)
    
    text: str = Field(..., min_length=1, description="Original text")
    sentiment: Sentiment = Field(..., description="Overall sentiment")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    key_phrases: List[str] = Field(default_factory=list, max_length=10)
    emotions: Dict[str, float] = Field(default_factory=dict)
    
    @field_validator('emotions')
    @classmethod
    def validate_emotions(cls, v: Dict[str, float]) -> Dict[str, float]:
        """Ensure emotion scores are valid"""
        for emotion, score in v.items():
            if not 0.0 <= score <= 1.0:
                raise ValueError(f'Emotion score for {emotion} must be 0-1')
        return v


class EntityExtraction(BaseModel):
    """
    Validate LLM named entity recognition output
    
    Use Case: Extract and validate entities from text
    """
    entity_type: Literal["person", "organization", "location", "date", "product"] = Field(...)
    text: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    start_pos: int = Field(..., ge=0)
    end_pos: int = Field(..., ge=0)
    
    @model_validator(mode='after')
    def validate_positions(self) -> 'EntityExtraction':
        """Ensure end position is after start"""
        if self.end_pos <= self.start_pos:
            raise ValueError('end_pos must be greater than start_pos')
        return self


class TextGeneration(BaseModel):
    """
    Validate LLM text generation output
    
    Use Case: Ensure generated text meets quality criteria
    """
    prompt: str = Field(..., description="Input prompt")
    generated_text: str = Field(..., min_length=10, max_length=5000)
    tokens_used: int = Field(..., ge=0, description="Tokens consumed")
    model_name: str = Field(...)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    contains_harmful_content: bool = Field(default=False)
    
    @field_validator('generated_text')
    @classmethod
    def check_content_quality(cls, v: str) -> str:
        """Basic content quality checks"""
        if v.strip().lower() in ['n/a', 'none', 'null', 'error']:
            raise ValueError('Generated text appears to be error message')
        return v


# ============================================================================
# USE CASE 2: AGENT COMMUNICATION SCHEMAS
# ============================================================================

class AgentRole(str, Enum):
    """Agent roles in multi-agent system"""
    COORDINATOR = "coordinator"
    RESEARCHER = "researcher"
    ANALYZER = "analyzer"
    GENERATOR = "generator"
    VALIDATOR = "validator"


class AgentCapability(BaseModel):
    """
    Define agent capabilities for discovery
    
    Use Case: Agents advertise what they can do
    """
    capability_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(..., min_length=1, max_length=100)
    description: str = Field(..., min_length=10, max_length=500)
    input_schema: Dict[str, Any] = Field(...)
    output_schema: Dict[str, Any] = Field(...)
    cost_estimate: Optional[float] = Field(default=None, ge=0.0)
    avg_latency_ms: Optional[int] = Field(default=None, ge=0)


class AgentMessage(BaseModel):
    """
    Type-safe agent communication
    
    Use Case: Ensure agents communicate correctly
    """
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sender_role: AgentRole = Field(...)
    receiver_role: AgentRole = Field(...)
    task: str = Field(..., min_length=5, max_length=2000)
    context: Dict[str, Any] = Field(default_factory=dict)
    priority: Literal["low", "medium", "high", "critical"] = Field(default="medium")
    requires_response: bool = Field(default=True)
    timeout_seconds: Optional[int] = Field(default=30, ge=1, le=300)
    
    @model_validator(mode='after')
    def validate_self_messaging(self) -> 'AgentMessage':
        """Prevent agents from messaging themselves"""
        if self.sender_role == self.receiver_role:
            raise ValueError('Agent cannot send message to itself')
        return self


# ============================================================================
# USE CASE 3: RAG PIPELINE VALIDATION
# ============================================================================

class DocumentChunk(BaseModel):
    """
    Validate document chunks for RAG
    
    Use Case: Ensure chunks are properly formatted for vector DB
    """
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str = Field(..., min_length=50, max_length=2000)
    source: str = Field(..., description="Source document")
    chunk_index: int = Field(..., ge=0)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = Field(default=None)
    
    @field_validator('embedding')
    @classmethod
    def validate_embedding_dim(cls, v: Optional[List[float]]) -> Optional[List[float]]:
        """Validate embedding dimensions"""
        if v is not None:
            expected_dim = 1536  # e.g., OpenAI ada-002
            if len(v) != expected_dim:
                # For this example, just warn - in production, adjust as needed
                pass
        return v


class RetrievalQuery(BaseModel):
    """
    Validate RAG retrieval queries
    
    Use Case: Ensure queries are well-formed before retrieval
    """
    query_text: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    filters: Dict[str, Any] = Field(default_factory=dict)
    rerank: bool = Field(default=False)
    
    @field_validator('query_text')
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        """Sanitize query text"""
        # Remove excessive whitespace
        v = ' '.join(v.split())
        # Basic SQL injection prevention for metadata filters
        dangerous_chars = [';', '--', '/*', '*/']
        for char in dangerous_chars:
            if char in v:
                raise ValueError(f'Query contains potentially dangerous character: {char}')
        return v


class RAGResponse(BaseModel):
    """
    Validate RAG generation output
    
    Use Case: Ensure RAG responses are complete and valid
    """
    query: str = Field(...)
    answer: str = Field(..., min_length=10)
    sources: List[str] = Field(..., min_length=1, max_length=10)
    confidence: float = Field(..., ge=0.0, le=1.0)
    citations: List[Dict[str, str]] = Field(default_factory=list)
    tokens_used: int = Field(..., ge=0)
    
    @model_validator(mode='after')
    def validate_citations_match_sources(self) -> 'RAGResponse':
        """Ensure we have citations for claimed sources"""
        if self.sources and not self.citations:
            raise ValueError('Sources provided but no citations')
        return self


# ============================================================================
# USE CASE 4: TOOL CALLING VALIDATION
# ============================================================================

class ToolParameter(BaseModel):
    """
    Define tool parameters with validation
    
    Use Case: Type-safe tool definitions
    """
    name: str = Field(..., pattern=r'^[a-z_][a-z0-9_]*$')
    type: Literal["string", "number", "boolean", "array", "object"] = Field(...)
    description: str = Field(..., min_length=10)
    required: bool = Field(default=True)
    default: Optional[Any] = Field(default=None)
    enum: Optional[List[Any]] = Field(default=None)


class ToolDefinition(BaseModel):
    """
    Validate AI tool definitions
    
    Use Case: Define tools for LLM agents with proper validation
    """
    name: str = Field(..., pattern=r'^[a-z_][a-z0-9_]*$')
    description: str = Field(..., min_length=20, max_length=500)
    parameters: List[ToolParameter] = Field(...)
    returns: str = Field(..., description="Return type description")
    examples: List[Dict[str, Any]] = Field(default_factory=list, max_length=5)
    
    @field_validator('name')
    @classmethod
    def validate_tool_name(cls, v: str) -> str:
        """Ensure tool name follows conventions"""
        reserved = ['eval', 'exec', 'compile', '__import__']
        if v in reserved:
            raise ValueError(f'Tool name cannot be reserved word: {v}')
        return v


class ToolCall(BaseModel):
    """
    Validate tool invocations
    
    Use Case: Ensure LLM tool calls are properly structured
    """
    call_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str = Field(...)
    arguments: Dict[str, Any] = Field(...)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    caller: str = Field(..., description="Agent or user calling the tool")


class ToolResult(BaseModel):
    """
    Validate tool execution results
    
    Use Case: Type-safe tool outputs
    """
    call_id: str = Field(...)
    success: bool = Field(...)
    result: Optional[Any] = Field(default=None)
    error: Optional[str] = Field(default=None)
    execution_time_ms: int = Field(..., ge=0)
    
    @model_validator(mode='after')
    def validate_result_or_error(self) -> 'ToolResult':
        """Ensure either result or error is provided"""
        if self.success and self.result is None:
            raise ValueError('Successful call must have result')
        if not self.success and self.error is None:
            raise ValueError('Failed call must have error message')
        return self


# ============================================================================
# USE CASE 5: PROMPT TEMPLATE VALIDATION
# ============================================================================

class PromptVariable(BaseModel):
    """
    Validate prompt template variables
    
    Use Case: Ensure prompt inputs are valid
    """
    name: str = Field(..., pattern=r'^[a-z_][a-z0-9_]*$')
    value: Union[str, int, float, bool, List, Dict] = Field(...)
    max_length: Optional[int] = Field(default=None)
    
    @model_validator(mode='after')
    def validate_length(self) -> 'PromptVariable':
        """Validate variable length"""
        if isinstance(self.value, str) and self.max_length:
            if len(self.value) > self.max_length:
                raise ValueError(f'Variable {self.name} exceeds max length {self.max_length}')
        return self


class PromptTemplate(BaseModel):
    """
    Validate prompt templates
    
    Use Case: Ensure prompts are well-formed before sending to LLM
    """
    template_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(...)
    template: str = Field(..., min_length=10)
    variables: List[str] = Field(...)
    system_message: Optional[str] = Field(default=None)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, ge=1, le=100000)
    
    @model_validator(mode='after')
    def validate_template_variables(self) -> 'PromptTemplate':
        """Ensure all variables are used in template"""
        for var in self.variables:
            placeholder = f"{{{var}}}"
            if placeholder not in self.template:
                raise ValueError(f'Variable {var} not found in template')
        return self


# ============================================================================
# USE CASE 6: PRODUCTION SAFETY VALIDATION
# ============================================================================

class ContentSafetyCheck(BaseModel):
    """
    Validate content safety
    
    Use Case: Screen inputs/outputs for harmful content
    """
    content: str = Field(...)
    contains_pii: bool = Field(default=False)
    contains_profanity: bool = Field(default=False)
    toxicity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    harmful_categories: List[str] = Field(default_factory=list)
    safe_for_production: bool = Field(...)
    
    @model_validator(mode='after')
    def determine_safety(self) -> 'ContentSafetyCheck':
        """Determine if content is safe"""
        if self.contains_pii or self.contains_profanity or self.toxicity_score > 0.7:
            if self.safe_for_production:
                raise ValueError('Content fails safety checks but marked as safe')
        return self


class RateLimitConfig(BaseModel):
    """
    Validate rate limiting configuration
    
    Use Case: Protect AI services from abuse
    """
    user_id: str = Field(...)
    requests_per_minute: int = Field(default=10, ge=1, le=1000)
    tokens_per_day: int = Field(default=100000, ge=100, le=10000000)
    concurrent_requests: int = Field(default=5, ge=1, le=100)
    
    @model_validator(mode='after')
    def validate_limits(self) -> 'RateLimitConfig':
        """Ensure rate limits are reasonable"""
        # Concurrent requests shouldn't exceed per-minute limit
        if self.concurrent_requests > self.requests_per_minute:
            raise ValueError('Concurrent requests cannot exceed per-minute limit')
        return self


# ============================================================================
# USE CASE 7: EXTERNAL AI SERVICE VALIDATION
# ============================================================================

class OpenAIRequest(BaseModel):
    """
    Validate OpenAI API requests
    
    Use Case: Type-safe external API calls
    """
    model: Literal["gpt-4", "gpt-4-turbo", "gpt-3.5-turbo"] = Field(...)
    messages: List[Dict[str, str]] = Field(..., min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=128000)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    
    @field_validator('messages')
    @classmethod
    def validate_messages_format(cls, v: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Validate message format"""
        for msg in v:
            if 'role' not in msg or 'content' not in msg:
                raise ValueError('Each message must have role and content')
            if msg['role'] not in ['system', 'user', 'assistant']:
                raise ValueError(f"Invalid role: {msg['role']}")
        return v


class OpenAIResponse(BaseModel):
    """
    Validate OpenAI API responses
    
    Use Case: Parse and validate external AI responses
    """
    id: str = Field(...)
    model: str = Field(...)
    choices: List[Dict[str, Any]] = Field(..., min_length=1)
    usage: Dict[str, int] = Field(...)
    
    @field_validator('usage')
    @classmethod
    def validate_usage(cls, v: Dict[str, int]) -> Dict[str, int]:
        """Validate token usage"""
        required_keys = ['prompt_tokens', 'completion_tokens', 'total_tokens']
        for key in required_keys:
            if key not in v:
                raise ValueError(f'Usage missing required key: {key}')
        return v


# ============================================================================
# DEMONSTRATIONS
# ============================================================================

def demo_llm_output_validation():
    """Demo 1: Validate LLM Outputs"""
    print("\n" + "="*80)
    print("USE CASE 1: LLM OUTPUT VALIDATION")
    print("="*80)
    
    print("\n✅ Valid sentiment analysis:")
    sentiment = SentimentAnalysis(
        text="I love this product! It's amazing!",
        sentiment=Sentiment.POSITIVE,
        confidence=0.95,
        key_phrases=["love", "amazing"],
        emotions={"joy": 0.9, "trust": 0.8}
    )
    print(f"   Text: {sentiment.text}")
    print(f"   Sentiment: {sentiment.sentiment} (confidence: {sentiment.confidence})")
    print(f"   Emotions: {sentiment.emotions}")
    
    print("\n❌ Invalid emotion scores:")
    try:
        invalid = SentimentAnalysis(
            text="Test",
            sentiment=Sentiment.NEUTRAL,
            confidence=0.5,
            emotions={"joy": 1.5}  # Invalid: > 1.0
        )
    except ValidationError as e:
        print(f"   Caught: {str(e.errors()[0]['msg'])[:80]}")


def demo_agent_communication():
    """Demo 2: Agent Communication"""
    print("\n" + "="*80)
    print("USE CASE 2: AGENT COMMUNICATION VALIDATION")
    print("="*80)
    
    print("\n✅ Valid agent message:")
    msg = AgentMessage(
        sender_role=AgentRole.COORDINATOR,
        receiver_role=AgentRole.RESEARCHER,
        task="Research the latest AI trends",
        priority="high",
        timeout_seconds=60
    )
    print(f"   {msg.sender_role} → {msg.receiver_role}")
    print(f"   Task: {msg.task}")
    print(f"   Priority: {msg.priority}")
    
    print("\n❌ Invalid: Agent messaging itself:")
    try:
        invalid = AgentMessage(
            sender_role=AgentRole.COORDINATOR,
            receiver_role=AgentRole.COORDINATOR,
            task="This should fail"
        )
    except ValidationError as e:
        print(f"   Caught: Agent cannot send message to itself")


def demo_rag_validation():
    """Demo 3: RAG Pipeline Validation"""
    print("\n" + "="*80)
    print("USE CASE 3: RAG PIPELINE VALIDATION")
    print("="*80)
    
    print("\n✅ Valid retrieval query:")
    query = RetrievalQuery(
        query_text="What are the benefits of AI?",
        top_k=5,
        similarity_threshold=0.75,
        rerank=True
    )
    print(f"   Query: {query.query_text}")
    print(f"   Top K: {query.top_k}, Threshold: {query.similarity_threshold}")
    
    print("\n❌ Query with SQL injection attempt:")
    try:
        malicious = RetrievalQuery(
            query_text="test'; DROP TABLE users; --",
            top_k=5
        )
    except ValidationError as e:
        print(f"   Caught: Query contains potentially dangerous character")
    
    print("\n✅ Valid RAG response:")
    response = RAGResponse(
        query="What is AI?",
        answer="AI is artificial intelligence...",
        sources=["doc1.pdf", "doc2.pdf"],
        confidence=0.9,
        citations=[{"source": "doc1.pdf", "page": "1"}],
        tokens_used=150
    )
    print(f"   Answer generated with {len(response.sources)} sources")
    print(f"   Confidence: {response.confidence}")


def demo_tool_validation():
    """Demo 4: Tool Calling Validation"""
    print("\n" + "="*80)
    print("USE CASE 4: TOOL CALLING VALIDATION")
    print("="*80)
    
    print("\n✅ Valid tool definition:")
    tool = ToolDefinition(
        name="calculate_sentiment",
        description="Analyze sentiment of text and return scores",
        parameters=[
            ToolParameter(
                name="text",
                type="string",
                description="Text to analyze for sentiment",
                required=True
            )
        ],
        returns="Sentiment analysis with scores"
    )
    print(f"   Tool: {tool.name}")
    print(f"   Parameters: {len(tool.parameters)}")
    
    print("\n✅ Valid tool call:")
    call = ToolCall(
        tool_name="calculate_sentiment",
        arguments={"text": "This is great!"},
        caller="agent_1"
    )
    print(f"   Call ID: {call.call_id}")
    print(f"   Tool: {call.tool_name}")
    
    print("\n✅ Successful tool result:")
    result = ToolResult(
        call_id=call.call_id,
        success=True,
        result={"sentiment": "positive", "score": 0.9},
        execution_time_ms=45
    )
    print(f"   Success: {result.success}")
    print(f"   Execution time: {result.execution_time_ms}ms")


def demo_prompt_validation():
    """Demo 5: Prompt Template Validation"""
    print("\n" + "="*80)
    print("USE CASE 5: PROMPT TEMPLATE VALIDATION")
    print("="*80)
    
    print("\n✅ Valid prompt template:")
    template = PromptTemplate(
        name="summarization",
        template="Summarize the following {document_type}: {content}",
        variables=["document_type", "content"],
        temperature=0.3,
        max_tokens=500
    )
    print(f"   Template: {template.name}")
    print(f"   Variables: {template.variables}")
    
    print("\n❌ Template with missing variable:")
    try:
        invalid = PromptTemplate(
            name="test",
            template="Process this: {input}",
            variables=["input", "missing_var"]  # missing_var not in template
        )
    except ValidationError as e:
        print(f"   Caught: Variable not found in template")


def demo_safety_validation():
    """Demo 6: Content Safety Validation"""
    print("\n" + "="*80)
    print("USE CASE 6: PRODUCTION SAFETY VALIDATION")
    print("="*80)
    
    print("\n✅ Safe content:")
    safe = ContentSafetyCheck(
        content="This is a normal business email",
        contains_pii=False,
        contains_profanity=False,
        toxicity_score=0.1,
        safe_for_production=True
    )
    print(f"   Safe: {safe.safe_for_production}")
    print(f"   Toxicity: {safe.toxicity_score}")
    
    print("\n❌ Unsafe content marked as safe:")
    try:
        unsafe = ContentSafetyCheck(
            content="Contains PII: SSN 123-45-6789",
            contains_pii=True,
            toxicity_score=0.8,
            safe_for_production=True  # Contradiction!
        )
    except ValidationError as e:
        print(f"   Caught: Content fails safety checks but marked as safe")


def demo_api_validation():
    """Demo 7: External AI Service Validation"""
    print("\n" + "="*80)
    print("USE CASE 7: EXTERNAL AI SERVICE VALIDATION")
    print("="*80)
    
    print("\n✅ Valid OpenAI request:")
    request = OpenAIRequest(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "What is AI?"}
        ],
        temperature=0.7,
        max_tokens=150
    )
    print(f"   Model: {request.model}")
    print(f"   Messages: {len(request.messages)}")
    
    print("\n❌ Invalid message format:")
    try:
        invalid = OpenAIRequest(
            model="gpt-4",
            messages=[{"content": "Missing role field"}]
        )
    except ValidationError as e:
        print(f"   Caught: Each message must have role and content")


def main():
    """Run all AI engineering demonstrations"""
    print("=" * 80)
    print("PYDANTIC V2 FOR AI ENGINEERING - REAL-WORLD USE CASES")
    print("=" * 80)
    print()
    print("Production-ready validation patterns for AI systems")
    print()
    
    demo_llm_output_validation()
    demo_agent_communication()
    demo_rag_validation()
    demo_tool_validation()
    demo_prompt_validation()
    demo_safety_validation()
    demo_api_validation()
    
    print("\n" + "=" * 80)
    print("✅ ALL AI ENGINEERING USE CASES DEMONSTRATED!")
    print("=" * 80)
    print()
    print("🎯 AI Engineering Use Cases Covered:")
    print("  1. LLM Output Validation - Ensure AI responses are structured")
    print("  2. Agent Communication - Type-safe multi-agent messaging")
    print("  3. RAG Pipeline - Validate queries, chunks, and responses")
    print("  4. Tool Calling - Type-safe tool definitions and invocations")
    print("  5. Prompt Templates - Validate prompts before LLM calls")
    print("  6. Production Safety - Content screening and rate limiting")
    print("  7. External APIs - Validate AI service requests/responses")
    print()
    print("💡 Key Benefits for AI Engineering:")
    print("  ✓ Catch errors before expensive LLM calls")
    print("  ✓ Ensure data quality in RAG pipelines")
    print("  ✓ Type-safe agent communication")
    print("  ✓ Prevent prompt injection and abuse")
    print("  ✓ Validate external AI service calls")
    print("  ✓ Self-documenting schemas")
    print("  ✓ Production-ready error handling")
    print()
    print("🚀 Production Best Practices:")
    print("  • Validate ALL LLM inputs and outputs")
    print("  • Use Pydantic for agent message schemas")
    print("  • Sanitize user inputs in RAG queries")
    print("  • Type-check tool calls before execution")
    print("  • Implement content safety checks")
    print("  • Validate API requests to prevent errors")
    print("  • Log validation failures for monitoring")


if __name__ == "__main__":
    main()

