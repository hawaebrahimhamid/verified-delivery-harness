from contextlib import asynccontextmanager

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


@asynccontextmanager
async def connect_to_relay(relay_url: str, relay_key: str):
    """Connect to the Sim Hours Relay and provide an initialized MCP session."""

    headers = {
        "Authorization": f"Bearer {relay_key}",
    }

    async with httpx2.AsyncClient(headers=headers) as http_client:
        async with streamable_http_client(
            relay_url,
            http_client=http_client,
        ) as (read_stream, write_stream):

            async with ClientSession(
                read_stream,
                write_stream,
            ) as session:

                await session.initialize()

                yield session
