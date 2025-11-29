"""
Advanced Prompt Templates and Libraries

This demonstrates:
- Creating reusable prompt templates
- Few-shot prompting
- Chat prompt templates
- Prompt composition
- Prompt template library organization
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    FewShotPromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)
from langchain.prompts.example_selector import LengthBasedExampleSelector

# Load environment variables
load_dotenv()


def demo_basic_prompt_template():
    """Demo 1: Basic PromptTemplate"""
    print("\n" + "="*80)
    print("DEMO 1: Basic PromptTemplate")
    print("="*80)
    
    # Create a simple prompt template
    prompt = PromptTemplate(
        input_variables=["product", "adjective"],
        template="Generate a marketing slogan for a {adjective} {product}."
    )
    
    # Format with values
    formatted = prompt.format(product="smartphone", adjective="innovative")
    print(f"Template: {prompt.template}")
    print(f"Formatted: {formatted}\n")
    
    # Use with LLM
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.9
    )
    
    response = llm.invoke(formatted)
    print(f"AI Response: {response.content}\n")


def demo_chat_prompt_template():
    """Demo 2: ChatPromptTemplate"""
    print("\n" + "="*80)
    print("DEMO 2: ChatPromptTemplate")
    print("="*80)
    
    # Create a chat prompt with system and human messages
    chat_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful {role} assistant."),
        ("human", "Tell me about {topic}."),
    ])
    
    messages = chat_prompt.format_messages(
        role="coding",
        topic="Python decorators"
    )
    
    print("Chat messages:")
    for msg in messages:
        print(f"  {msg.type}: {msg.content}")
    print()
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.7
    )
    
    response = llm.invoke(messages)
    print(f"AI Response: {response.content}\n")


def demo_few_shot_prompting():
    """Demo 3: Few-Shot Prompting"""
    print("\n" + "="*80)
    print("DEMO 3: Few-Shot Prompting")
    print("="*80)
    
    # Create examples for few-shot learning
    examples = [
        {"word": "happy", "antonym": "sad"},
        {"word": "tall", "antonym": "short"},
        {"word": "hot", "antonym": "cold"},
        {"word": "fast", "antonym": "slow"},
    ]
    
    # Create example template
    example_prompt = PromptTemplate(
        input_variables=["word", "antonym"],
        template="Word: {word}\nAntonym: {antonym}"
    )
    
    # Create few-shot prompt
    few_shot_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix="Give the antonym of each word:",
        suffix="Word: {input}\nAntonym:",
        input_variables=["input"]
    )
    
    formatted = few_shot_prompt.format(input="big")
    print(f"Few-shot prompt:\n{formatted}\n")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    response = llm.invoke(formatted)
    print(f"AI Response: {response.content}\n")


def demo_dynamic_few_shot():
    """Demo 4: Dynamic Few-Shot with Example Selector"""
    print("\n" + "="*80)
    print("DEMO 4: Dynamic Few-Shot (Length-Based Selection)")
    print("="*80)
    
    examples = [
        {"word": "enormous", "antonym": "tiny"},
        {"word": "brilliant", "antonym": "dull"},
        {"word": "ancient", "antonym": "modern"},
        {"word": "fascinating", "antonym": "boring"},
        {"word": "magnificent", "antonym": "ordinary"},
    ]
    
    example_prompt = PromptTemplate(
        input_variables=["word", "antonym"],
        template="Word: {word}\nAntonym: {antonym}"
    )
    
    # Select examples based on length to fit in context
    example_selector = LengthBasedExampleSelector(
        examples=examples,
        example_prompt=example_prompt,
        max_length=50  # Maximum character length
    )
    
    dynamic_prompt = FewShotPromptTemplate(
        example_selector=example_selector,
        example_prompt=example_prompt,
        prefix="Give the antonym of each word:",
        suffix="Word: {input}\nAntonym:",
        input_variables=["input"]
    )
    
    # Short input - more examples will be selected
    formatted = dynamic_prompt.format(input="good")
    print(f"Short input prompt:\n{formatted}\n")


def demo_prompt_composition():
    """Demo 5: Prompt Composition"""
    print("\n" + "="*80)
    print("DEMO 5: Prompt Composition (Combining Templates)")
    print("="*80)
    
    # Create reusable components
    system_template = "You are an expert {expertise} with {years} years of experience."
    task_template = "Task: {task}"
    constraints_template = "Constraints: {constraints}"
    
    # Compose them
    full_template = f"""{system_template}

{task_template}

{constraints_template}

Please provide your response:"""
    
    prompt = PromptTemplate(
        input_variables=["expertise", "years", "task", "constraints"],
        template=full_template
    )
    
    formatted = prompt.format(
        expertise="software architect",
        years="15",
        task="Design a microservices architecture",
        constraints="Must be cloud-native and support high availability"
    )
    
    print(f"Composed prompt:\n{formatted}\n")


# ============================================================================
# PROMPT LIBRARY: Collection of reusable prompts
# ============================================================================

class PromptLibrary:
    """A library of reusable prompt templates"""
    
    @staticmethod
    def code_review_prompt():
        """Prompt for code review"""
        return ChatPromptTemplate.from_messages([
            ("system", "You are an experienced code reviewer."),
            ("human", """Please review the following code:

Language: {language}
Code:
```
{code}
```

Provide feedback on:
1. Code quality
2. Potential bugs
3. Performance issues
4. Best practices""")
        ])
    
    @staticmethod
    def explain_concept_prompt():
        """Prompt for explaining concepts"""
        return PromptTemplate(
            input_variables=["concept", "audience"],
            template="""Explain {concept} for a {audience} audience.

Include:
1. Simple definition
2. Real-world analogy
3. Key points (3-5)
4. Example use case

Explanation:"""
        )
    
    @staticmethod
    def summarization_prompt():
        """Prompt for text summarization"""
        return PromptTemplate(
            input_variables=["text", "max_sentences"],
            template="""Summarize the following text in {max_sentences} sentences or less:

Text:
{text}

Summary:"""
        )
    
    @staticmethod
    def translation_prompt():
        """Prompt for translation"""
        return ChatPromptTemplate.from_messages([
            ("system", "You are a professional translator."),
            ("human", "Translate the following text from {source_lang} to {target_lang}:\n\n{text}")
        ])
    
    @staticmethod
    def brainstorming_prompt():
        """Prompt for brainstorming"""
        return PromptTemplate(
            input_variables=["topic", "num_ideas"],
            template="""Generate {num_ideas} creative ideas for: {topic}

Format each idea as:
- Idea: [description]
  Why it's good: [brief explanation]

Ideas:"""
        )


def demo_prompt_library():
    """Demo 6: Using Prompt Library"""
    print("\n" + "="*80)
    print("DEMO 6: Prompt Library (Reusable Templates)")
    print("="*80)
    
    library = PromptLibrary()
    
    # Example 1: Code review
    code_review = library.code_review_prompt()
    messages = code_review.format_messages(
        language="Python",
        code="def add(a, b):\n    return a + b"
    )
    print("1. Code Review Prompt:")
    print(f"   {messages[-1].content[:100]}...\n")
    
    # Example 2: Concept explanation
    explain = library.explain_concept_prompt()
    formatted = explain.format(
        concept="Machine Learning",
        audience="beginner"
    )
    print("2. Explain Concept Prompt:")
    print(f"   {formatted[:100]}...\n")
    
    # Example 3: Summarization
    summarize = library.summarization_prompt()
    formatted = summarize.format(
        text="This is a long document that needs summarization...",
        max_sentences="3"
    )
    print("3. Summarization Prompt:")
    print(f"   {formatted[:100]}...\n")
    
    print("✓ All prompt templates are ready to use!")
    print()


def main():
    """Run all prompt template demos"""
    print("="*80)
    print("ADVANCED PROMPT TEMPLATES & LIBRARIES")
    print("="*80)
    
    demo_basic_prompt_template()
    demo_chat_prompt_template()
    demo_few_shot_prompting()
    demo_dynamic_few_shot()
    demo_prompt_composition()
    demo_prompt_library()
    
    print("\n" + "="*80)
    print("PROMPT TEMPLATE BEST PRACTICES")
    print("="*80)
    print("""
1. Basic PromptTemplate
   - Use for: Simple single-turn prompts
   - Benefits: Easy to create and maintain

2. ChatPromptTemplate
   - Use for: Conversational interfaces
   - Benefits: Structured messages (system, human, AI)

3. Few-Shot Prompting
   - Use for: Tasks needing examples
   - Benefits: Better results with demonstrations

4. Dynamic Few-Shot
   - Use for: Adaptive example selection
   - Benefits: Optimizes token usage

5. Prompt Composition
   - Use for: Complex, multi-part prompts
   - Benefits: Reusable components

6. Prompt Library
   - Use for: Standardizing prompts across app
   - Benefits: Consistency, easy updates
    """)
    print("="*80)


if __name__ == "__main__":
    main()

