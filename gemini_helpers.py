"""
Helper utilities for Gemini API with rate limiting

Handles rate limiting for free tier (15 calls per minute)
"""

import os
import time
from typing import Optional
from datetime import datetime, timedelta
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()


class GeminiRateLimiter:
    """Rate limiter for Gemini API (15 calls per minute)"""

    def __init__(self, max_calls: int = 15, time_window: int = 60):
        self.max_calls = max_calls
        self.time_window = time_window
        self.calls = []
        self.last_rate_limit_time: Optional[datetime] = None

    def wait_if_needed(self):
        """Wait if rate limit is reached"""
        now = datetime.now()

        # Remove calls outside the time window
        self.calls = [
            call_time
            for call_time in self.calls
            if (now - call_time).total_seconds() < self.time_window
        ]

        # Check if we've hit the rate limit
        if len(self.calls) >= self.max_calls:
            # Wait 30 seconds as per user requirement
            wait_time = 30
            print(
                f"\n⚠️  Rate limit reached ({len(self.calls)}/{self.max_calls} calls). "
                f"Waiting {wait_time} seconds..."
            )
            time.sleep(wait_time)
            # Clear calls after waiting
            self.calls = []
            self.last_rate_limit_time = now

    def record_call(self):
        """Record an API call"""
        self.calls.append(datetime.now())


# Global rate limiter instance
_rate_limiter = GeminiRateLimiter()


def get_gemini_llm(
    temperature: float = 0.7, model: str = "gemini-2.5-flash"
) -> ChatGoogleGenerativeAI:
    """
    Get a Gemini LLM instance with rate limiting

    Args:
        temperature: Temperature for generation (0.0-1.0)
        model: Model name (default: gemini-pro)

    Returns:
        ChatGoogleGenerativeAI instance
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment variables")

    _rate_limiter.wait_if_needed()

    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
    )

    _rate_limiter.record_call()
    return llm


def get_gemini_embeddings(
    model: str = "models/embedding-001",
) -> GoogleGenerativeAIEmbeddings:
    """
    Get Gemini embeddings instance with rate limiting

    Args:
        model: Embedding model name

    Returns:
        GoogleGenerativeAIEmbeddings instance
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment variables")

    _rate_limiter.wait_if_needed()

    embeddings = GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=api_key,
    )

    _rate_limiter.record_call()
    return embeddings


def invoke_with_retry(llm, *args, **kwargs):
    """
    Invoke LLM with automatic retry on rate limit

    Args:
        llm: LLM instance
        *args: Arguments to pass to invoke
        **kwargs: Keyword arguments to pass to invoke

    Returns:
        LLM response
    """
    max_retries = 3
    for attempt in range(max_retries):
        try:
            return llm.invoke(*args, **kwargs)
        except Exception as e:
            error_str = str(e).lower()
            if "rate limit" in error_str or "quota" in error_str or "429" in error_str:
                if attempt < max_retries - 1:
                    wait_time = 30
                    print(
                        f"\n⚠️  Rate limit error (attempt {attempt + 1}/{max_retries}). "
                        f"Waiting {wait_time} seconds..."
                    )
                    time.sleep(wait_time)
                    continue
            raise
    raise Exception("Failed after retries")
