import asyncio
import os
from types import SimpleNamespace
import sys

from pathlib import Path
from datetime import datetime

from autogen_agentchat.ui import Console
from autogen_ext.teams.magentic_one import MagenticOne
# from autogen_ext.models.openai import AzureOpenAIChatCompletionClient
from autogen_ext.models.openai import OpenAIChatCompletionClient

PROJECT_ROOT = Path(__file__).parent.parent


async def get_full_m1_team() -> MagenticOne:
    # Read model selection from environment, default to gpt-4o-20241120
    model = os.environ.get("M1_MODEL", "gpt-4o")
    print(f"🤖 Using model: {model}")

    # client = AzureOpenAIChatCompletionClient(
    #     model=model,
    # )
    client = OpenAIChatCompletionClient(
        model=model,
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.environ["OPENAI_API_KEY"],
    )
    m1 = MagenticOne(
        client=client,
    )
    return m1
