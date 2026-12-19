"""Offline tool-loop regressions. Set BOT_MODULE=isaic.core for the Slack fork."""
import asyncio
import copy
import importlib
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, os.getcwd())
bot = importlib.import_module(os.getenv("BOT_MODULE", "bot"))
Bot = getattr(bot, "ClaudeBot", None) or bot.IsaicBot


def completion(text, calls=()):
    message = SimpleNamespace(content=text, tool_calls=calls, reasoning_content="reasoning")
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=100, prompt_cache_hit_tokens=40, completion_tokens=10),
    )


class ParallelSearch(unittest.IsolatedAsyncioTestCase):
    async def test_round_overlaps_searches_and_replies_in_order(self):
        client = Mock()
        calls = [
            SimpleNamespace(id=query, function=SimpleNamespace(
                name="web_search", arguments=json.dumps({"query": query})))
            for query in ("first", "second", "third", "fourth", "fifth")
        ]
        calls[0].extra_content = {"google": {"thought_signature": "signed"}}
        calls.append(SimpleNamespace(id="invalid", function=SimpleNamespace(
            name="web_search", arguments="[]")))
        calls.append(SimpleNamespace(id="unknown", function=SimpleNamespace(
            name="unknown", arguments="{}")))
        create = client.chat.completions.create
        create.side_effect = [completion("", calls), completion("done")]
        instance = Bot.__new__(Bot)
        instance.tavily_client = object()
        provider = copy.deepcopy(bot.DEEPSEEK_PROVIDER)
        started = []
        full = asyncio.Event()
        release = asyncio.Event()
        fifth_finished = asyncio.Event()

        async def search(active_provider, query):
            self.assertIs(active_provider, provider)
            started.append(query)
            if len(started) == 4:
                full.set()
            if query == "first":
                await fifth_finished.wait()
            elif query == "fifth":
                fifth_finished.set()
            else:
                await release.wait()
            if query == "second":
                raise TimeoutError()
            return bot.SearchResult(text=f"result {query}")

        instance._search_for = search
        task = asyncio.create_task(instance._generate_openai_compatible_response(
            client, provider, 0, [{"role": "user", "content": "look these up"}],
            "system", thinking=True))
        try:
            await asyncio.wait_for(full.wait(), timeout=5)
            self.assertEqual(started, ["first", "second", "third", "fourth"])
            self.assertEqual(create.call_count, 1)
        finally:
            release.set()
        self.assertEqual(await asyncio.wait_for(task, timeout=5), ("done", [], "reasoning"))
        self.assertEqual(started[-1], "fifth")
        self.assertEqual(len(started), 5)
        messages = create.call_args.kwargs["messages"]
        assistant = messages[2]
        self.assertEqual(assistant["reasoning_content"], "reasoning")
        self.assertEqual(assistant["tool_calls"][0]["extra_content"], calls[0].extra_content)
        replies = messages[3:]
        self.assertEqual([reply["tool_call_id"] for reply in replies], [c.id for c in calls])
        self.assertTrue(all(reply["role"] == "tool" for reply in replies))
        self.assertEqual([reply["content"] for reply in replies[:5]], [
            "result first", "Search error: TimeoutError", "result third", "result fourth", "result fifth",
        ])
        self.assertIn("query", replies[5]["content"])
        self.assertIn("unknown", replies[6]["content"])
        self.assertEqual(provider.total_requests, 1)
        self.assertEqual(provider.total_cached_input_tokens, 80)
        self.assertEqual(provider.total_input_tokens, 120)

    async def test_cancelled_round_cancels_in_flight_searches(self):
        instance = Bot.__new__(Bot)
        both_started = asyncio.Event()
        active = set()

        async def search(provider, query):
            active.add(query)
            if len(active) == 2:
                both_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                active.remove(query)

        instance._search_for = search
        calls = [
            {"id": query, "function": {"name": "web_search", "arguments": json.dumps({"query": query})}}
            for query in ("one", "two")
        ]
        task = asyncio.create_task(instance._search_tool_messages(bot.DEEPSEEK_PROVIDER, calls))
        await asyncio.wait_for(both_started.wait(), timeout=5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(active)


if __name__ == "__main__":
    unittest.main()
