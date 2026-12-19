"""Offline calendar checks. Set BOT_MODULE=isaic.core for the Slack bot."""
import asyncio
import copy
import importlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call, patch

sys.path.insert(0, os.getcwd())
bot = importlib.import_module(os.getenv("BOT_MODULE", "bot"))
Bot = getattr(bot, "ClaudeBot", None) or bot.IsaicBot
Calendar = bot._DeepSeekHolidayCalendar


def schedule(year, extra=()):
    """Fictitious dates for testing the feed format, never predictions."""
    dates = [date(year, m, d) for m, d in (
        (1, 1), (1, 3), (2, 1), (2, 2), (2, 3), (2, 4), (4, 4), (5, 1),
        (5, 2), (6, 1), (9, 12), (10, 1), (10, 2), (10, 3), (10, 4),
    )]
    rows = [{"date": d.isoformat(), "isOffDay": True} for d in dates + list(extra)]
    rows.append({"date": f"{year}-01-04", "isOffDay": False})
    return {"year": year, "papers": ["https://www.gov.cn/test.htm"], "days": rows}


def feed(year, extra=()):
    return json.dumps(schedule(year, extra)).encode()


class HolidayUpdates(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.cache = self.directory / "deepseek-holidays-2028.json"
        self.provider = copy.deepcopy(bot.DEEPSEEK_PROVIDER)
        self.calendar = Calendar(self.provider, self.directory)
        self.fetch = self.calendar._fetch = AsyncMock(side_effect=feed)

    async def test_prefetch_rollover_and_billing(self):
        await self.calendar.refresh(date(2026, 12, 1))
        await self.calendar.refresh(date(2027, 9, 30))
        self.fetch.assert_not_awaited()
        self.fetch.side_effect = lambda year: feed(year, [date(2027, 12, 31)])
        await self.calendar.refresh(date(2027, 10, 1))
        self.fetch.assert_awaited_once_with(2028)
        self.assertIn(date(2027, 12, 31), self.provider.peak_exempt_dates_utc)
        self.assertTrue(bot._DEEPSEEK_HOLIDAYS <= self.provider.peak_exempt_dates_utc)
        self.assertNotIn(date(2028, 1, 4), self.provider.peak_exempt_dates_utc)
        self.assertEqual(self.cache.read_bytes(), feed(2028, [date(2027, 12, 31)]))
        self.assertFalse(self.cache.with_suffix(".json.tmp").exists())
        await self.calendar.refresh(date(2027, 10, 7))
        self.fetch.assert_awaited_once()
        self.provider.record_usage(1_000_000, 0, when=datetime(2028, 1, 3, 1, tzinfo=timezone.utc))
        self.assertAlmostEqual(self.provider.get_cost(), 0.15)
        self.provider.record_usage(1_000_000, 0, when=datetime(2028, 1, 4, 6, tzinfo=timezone.utc))
        self.assertAlmostEqual(self.provider.get_cost(), 0.45)
        self.fetch.side_effect = feed
        await self.calendar.refresh(date(2028, 10, 1))
        self.assertEqual(self.fetch.await_args_list[-2:], [call(2028), call(2029)])
        self.assertIn(date(2029, 1, 3), self.provider.peak_exempt_dates_utc)

    async def test_late_release_then_correction(self):
        self.fetch.side_effect = [bot.aiohttp.ClientResponseError(None, (), status=404),
                                  feed(2028, [date(2028, 1, 5)]), feed(2028)]
        await self.calendar.refresh(date(2027, 11, 1))
        self.assertFalse(self.cache.exists())
        await self.calendar.refresh(date(2027, 11, 2))
        self.assertIn(date(2028, 1, 5), self.provider.peak_exempt_dates_utc)
        await self.calendar.refresh(date(2027, 11, 9))
        self.assertNotIn(date(2028, 1, 5), self.provider.peak_exempt_dates_utc)
        self.assertEqual(self.cache.read_bytes(), feed(2028))

    async def test_offline_restart_and_bad_update_preserve_last_good_dates(self):
        self.cache.write_bytes(feed(2028))
        stamp = datetime(2028, 1, 1, tzinfo=timezone.utc).timestamp()
        os.utime(self.cache, (stamp, stamp))
        self.fetch.side_effect = [TimeoutError(), b'{}', b'{']
        await self.calendar.refresh(date(2028, 1, 2))
        self.fetch.assert_not_awaited()
        for day in (8, 9, 10):
            await self.calendar.refresh(date(2028, 1, day))
            self.assertEqual(self.cache.read_bytes(), feed(2028))
            self.assertIn(date(2028, 1, 3), self.provider.peak_exempt_dates_utc)
        self.assertEqual(self.fetch.await_count, 3)

    async def test_bad_cache_repaired_and_failed_write_is_safe(self):
        self.cache.write_bytes(b"bad")
        with patch.object(Path, "replace", side_effect=PermissionError()):
            await self.calendar.refresh(date(2028, 1, 1))
        self.assertEqual(self.cache.read_bytes(), b"bad")
        self.assertIn(date(2028, 1, 3), self.provider.peak_exempt_dates_utc)
        await self.calendar.refresh(date(2028, 1, 2))
        self.assertEqual(self.cache.read_bytes(), feed(2028))

    def test_reject_invalid_or_incomplete_schedules(self):
        valid = schedule(2028)
        rows = valid["days"]
        for change in (
            {"year": 2029}, {"papers": ["https://www.gov.cn.example.org/notice"]},
            {"days": []}, {"days": rows[:-3]}, {"days": rows + [rows[0]]},
            {"days": rows + [{"date": "2029-01-01", "isOffDay": True}]},
            {"days": rows + [{"date": "2028-02-30", "isOffDay": True}]},
            {"days": rows + [{"date": "2028-01-05", "isOffDay": "false"}]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Calendar._parse(json.dumps({**valid, **change}).encode(), 2028)

    async def test_background_task_only_for_metered_direct_api_and_stops_on_close(self):
        for changes in ({}, {"enabled": False}, {"backend": "fireworks"},
                        {"backend": "self_hosted"}, {"cost_mode": "plan"}, {"peak_windows_utc": ()}):
            with self.subTest(changes=changes):
                instance = Bot.__new__(Bot)
                instance.loop = asyncio.get_running_loop()
                instance.manager = Mock(needs_save=False)
                instance.providers = instance.usage_providers = []
                instance.allowed_channels = []
                instance.theme = Mock()
                instance._reconcile_gemini_caches = AsyncMock()
                instance._periodic_save = AsyncMock()
                instance.deepseek_provider = copy.deepcopy(self.provider)
                instance.deepseek_provider.enabled = True
                for name, value in changes.items():
                    setattr(instance.deepseek_provider, name, value)
                close = patch.object(bot.commands.Bot, "close", new_callable=AsyncMock) if hasattr(bot, "commands") else nullcontext()
                with close, patch.object(Calendar, "refresh", new_callable=AsyncMock) as refresh:
                    await instance.setup_hook()
                    await asyncio.sleep(0)
                    self.assertEqual(refresh.await_count, 0 if changes else 1)
                    await instance.close()
                    if not changes:
                        self.assertTrue(instance._holiday_task.cancelled())


if __name__ == "__main__":
    unittest.main()
