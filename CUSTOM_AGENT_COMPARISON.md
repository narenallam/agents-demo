# Custom Agent Implementation: Manual vs create_agent()

## Question
Is using `langchain_core.agents.AgentAction` and `AgentFinish` the old way? Should we use `create_agent()` instead?

## Answer

### ✅ `AgentAction` and `AgentFinish` are NOT deprecated

These are **core abstractions** in `langchain_core.agents` and are still valid. They represent:
- **AgentAction**: Agent wants to call a tool
- **AgentFinish**: Agent has completed and returns final answer

### 🔄 How `create_agent()` Works

`create_agent()` **internally uses** `AgentAction` and `AgentFinish` but handles them automatically:

```python
# create_agent() does this internally:
# 1. Calls LLM
# 2. Parses response → AgentAction or AgentFinish
# 3. Executes tools if AgentAction
# 4. Returns final answer if AgentFinish
# 5. Repeats until AgentFinish

# You don't see this - it's all handled for you!
```

---

## Two Approaches Compared

### Approach 1: Manual Custom Agent (`3_custom_agent.py`)

**What it does:**
- Manually parses LLM responses
- Manually creates `AgentAction`/`AgentFinish` objects
- Manually executes tools
- Full control over every step

**Code Pattern:**
```python
from langchain_core.agents import AgentAction, AgentFinish

# Manual parsing
def _parse_response(self, text: str) -> Union[AgentAction, AgentFinish]:
    if "Final Answer:" in text:
        return AgentFinish(...)
    return AgentAction(...)

# Manual execution loop
for iteration in range(max_iterations):
    response = llm.invoke(prompt)
    parsed = self._parse_response(response.content)
    if isinstance(parsed, AgentFinish):
        return parsed.return_values["output"]
    tool_result = tools[parsed.tool].invoke(parsed.tool_input)
    # ... continue loop
```

**When to use:**
- ✅ Educational/learning purposes
- ✅ Need custom parsing logic
- ✅ Need fine-grained control over each iteration
- ✅ Building specialized agent patterns
- ✅ Debugging agent internals

**Pros:**
- Full visibility into agent internals
- Complete control over behavior
- Great for learning

**Cons:**
- More code to maintain
- No built-in memory/checkpointing
- Must handle edge cases manually
- More error-prone

---

### Approach 2: `create_agent()` with Middleware (`3b_custom_agent_with_create_agent.py`)

**What it does:**
- Uses `create_agent()` which handles AgentAction/AgentFinish internally
- Uses middleware hooks for customization
- Built-in memory/checkpointing support
- Production-ready

**Code Pattern:**
```python
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware

# Custom middleware for logging/control
class VerboseLoggingMiddleware(AgentMiddleware):
    def before_model(self, request, handler):
        print(f"Iteration {self.count}")
        return request
    
    def wrap_tool_call(self, request, handler):
        print(f"Executing: {request.tool_name}")
        return handler(request)

# Create agent - AgentAction/AgentFinish handled automatically
agent = create_agent(
    llm,
    tools,
    middleware=[VerboseLoggingMiddleware()],
    system_prompt="You are a helpful assistant."
)

# Invoke - all parsing handled internally
result = agent.invoke({"messages": [...]})
```

**When to use:**
- ✅ Production applications
- ✅ Standard ReAct pattern is sufficient
- ✅ Want built-in features (memory, checkpointing)
- ✅ Need middleware hooks for customization
- ✅ Want less code to maintain

**Pros:**
- Less code
- Built-in features
- Production-ready
- Middleware for customization
- Handles edge cases

**Cons:**
- Less visibility into internals
- Less control over parsing logic
- Must use middleware for custom behavior

---

## Comparison Table

| Feature | Manual Custom Agent | create_agent() |
|---------|-------------------|----------------|
| **AgentAction/AgentFinish** | Manual parsing | Handled internally |
| **Code Complexity** | High | Low |
| **Control** | Full | Via middleware |
| **Memory/Checkpointing** | Manual | Built-in |
| **Production Ready** | Requires work | Yes |
| **Learning Value** | High | Medium |
| **Maintenance** | More | Less |
| **Error Handling** | Manual | Built-in |

---

## Recommendation

### For Learning (`3_custom_agent.py`)
✅ **Keep it!** This is valuable for understanding how agents work internally.

### For Production (`3b_custom_agent_with_create_agent.py`)
✅ **Use `create_agent()`** with middleware for customization needs.

---

## Key Takeaways

1. **`AgentAction`/`AgentFinish` are **NOT deprecated** - they're core abstractions
2. `create_agent()` uses them **internally** but handles parsing automatically
3. **Manual approach** = Educational, full control, more code
4. **create_agent() approach** = Production-ready, less code, middleware for customization
5. **Both approaches are valid** - choose based on your needs

---

## Migration Path

If you have a custom agent and want to modernize:

```python
# OLD: Manual parsing
class CustomAgent:
    def _parse_response(self, text):
        # Manual AgentAction/AgentFinish parsing
        return AgentAction(...) or AgentFinish(...)

# NEW: Use create_agent with middleware
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware

class CustomMiddleware(AgentMiddleware):
    # Customize behavior here
    pass

agent = create_agent(llm, tools, middleware=[CustomMiddleware()])
```

---

## Conclusion

**Both files serve different purposes:**

- **`3_custom_agent.py`**: Educational - shows how agents work internally
- **`3b_custom_agent_with_create_agent.py`**: Production - modern approach with middleware

**Neither is "wrong"** - they're tools for different use cases! 🎯

