"""Helper functions for OpenAI embedding and generation calls"""

import os
import json
from typing import List

from dotenv import load_dotenv
from openai import OpenAI

from src.config import EMBEDDING_MODEL, GENERATION_MODEL

load_dotenv()


def get_client() -> OpenAI:
    """
    Create an OpenAI client using the API key from environment variables

    Returns:
        OpenAI: Configured OpenAI client
    Raises:
        EnvironmentError: If OPENAI_API_KEY is missing
    """
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not found. Add it to your .env file"
        )

    return OpenAI(api_key=api_key)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for a list of text strings

    Args:
        texts: List of text inputs

    Returns:
        list[list[float]]: Embedding vectors returned by the configured OpenAI embedding model
    """
    texts = [text for text in texts if text and text.strip()]

    if not texts:
        return []

    client = get_client()

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )

    return [item.embedding for item in response.data]


def generate_json(prompt: str) -> dict:
    """
    Generate a JSON response from the configured OpenAI generation model

    Args:
        prompt: Prompt sent to the model
    Returns:
        dict: Parsed JSON object from the model response
    Raises:
        ValueError: If the model response is not valid JSON
    """
    client = get_client()

    response = client.responses.create(
        model=GENERATION_MODEL,
        input=prompt,
    )

    raw = response.output_text.strip()

    try:
        return json.loads(raw)

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Model returned invalid JSON:\n\n{raw}"
        ) from exc


def generate_text(prompt: str) -> str:
    """
    Generate plain text from the configured OpenAI generation model

    Args:
        prompt: Prompt sent to the model
    Returns:
        str: Model-generated text response
    """
    client = get_client()

    response = client.responses.create(
        model=GENERATION_MODEL,
        input=prompt,
    )

    return response.output_text.strip()