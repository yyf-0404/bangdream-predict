import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data import raw
from data.cutoff_sources import fetch_live_cutoffs
from data.event_sources import fetch_event_catalog
from utils.http_utils import get_json_with_retry

START = 1797224400000  # 332 CN public schedule, Dec 14 at 13:00 CST
END = 1797951599000
HOUR = 3600000
NOW = START + 12 * HOUR
URLS = {'SPEEDTRACKER_URLS': 'http://local.test/,http://local.test,https://second.test'}


def event(start=START, end=END, kind='versus'):
    return {'startAt': [None, None, None, str(start)], 'endAt': [None, None, None, str(end)],
            'eventType': kind, 'characters': [{'characterId': 1}]}


def reply(at, ep=100):
    return {'result': True, 'cutoffs': [{'time': at, 'ep': ep}]}


@patch.dict(os.environ, URLS)
class CalendarTests(unittest.TestCase):
    def test_complete_tracker_does_not_request_bestdori_and_keeps_other_servers(self):
        old = {'332': dict(event(), startAt=[START, None, None, None], endAt=[END, None, None, None])}
        calls = []
        def get(url, **kwargs):
            calls.append(url)
            self.assertFalse(kwargs['allow_redirects'])
            return {'332': event()}
        data = fetch_event_catalog(old, now_ms=NOW, fetch_json=get)
        self.assertEqual(calls, ['http://local.test/api/events'])
        self.assertEqual(data['332']['startAt'][0], START)
        self.assertEqual(raw.get_start_at(3, 332, metadata=data), START + 2 * HOUR)
        self.assertEqual(raw.get_end_at(3, 332, metadata=data), END + 1000)
        self.assertIsNone(old['332']['startAt'][3])

    def test_stale_calendar_continues_to_second_tracker(self):
        with patch('data.event_sources.get_json_with_retry', side_effect=[
            {'331': event(START - 10*24*HOUR, START - 2*24*HOUR)}, {'332': event()},
        ]) as fetch:
            data = fetch_event_catalog({}, now_ms=NOW)
        self.assertEqual(set(data), {'331', '332'})
        self.assertEqual(fetch.call_args.args[0], 'https://second.test/api/events')

    def test_partial_legacy_calendar_uses_fallback_features_but_keeps_collected_times(self):
        missing = dict(event(), startAt=[START, None, None, None], endAt=[END, None, None, None])
        sparse = {'332': dict(startAt=[None]*3+[START], endAt=[None]*3+[END])}
        with patch('data.event_sources.get_json_with_retry', side_effect=[sparse, None, {'332': missing}]) as fetch:
            data = fetch_event_catalog({}, now_ms=NOW)
        self.assertIn('bestdori.com/api/events/all.6.json', fetch.call_args.args[0])
        self.assertEqual(data['332']['eventType'], 'versus')
        self.assertEqual(data['332']['characters'], missing['characters'])
        self.assertEqual(data['332']['startAt'][3], START)
        self.assertEqual(data['332']['endAt'][3], END)

    def test_invalid_schedules_or_outage_cannot_erase_a_previous_calendar(self):
        old = {'332': event()}
        with patch('data.event_sources.get_json_with_retry', side_effect=[
            {'332': event(end=START-1)}, {'332': {'startAt': 'bad'}}, None,
        ]):
            self.assertEqual(fetch_event_catalog(old, now_ms=NOW), old)

    def test_raw_refresh_discovers_event_missing_in_cached_bestdori_and_uses_local_characters(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(raw.config, 'raw_dir', folder), \
             patch.object(raw, '_event_data_cache', None), patch.object(raw, '_char_data_cache', None), \
             patch('data.event_sources.time.time_ns', return_value=NOW*1_000_000), \
             patch('data.event_sources.get_json_with_retry', return_value={'332': event()}) as fetch, \
             patch('data.raw.get_json_with_retry', side_effect=AssertionError('unexpected Bestdori request')):
            path = Path(folder) / 'events_all.json'
            path.write_text(json.dumps({'332': dict(event(), startAt=[None]*5, endAt=[None]*5)}))
            (Path(folder) / 'characters_main.json').write_text('{"1":{"bandId":1}}')
            raw._cache_metadata(force=True)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(raw.get_active_events(3, NOW), [332])
            self.assertEqual(json.loads(path.read_text())['332']['startAt'][3], START)
            self.assertEqual(raw.get_start_at(3, 332), START+2*HOUR)


@patch.dict(os.environ, URLS)
class LiveCutoffTests(unittest.TestCase):
    def fetch(self, *responses, now=NOW):
        with patch('utils.http_utils.get_json_with_retry', side_effect=responses) as request:
            data, report = fetch_live_cutoffs(3, 332, 1000, start_at=START+2*HOUR,
                                              end_at=END+1000, now_ms=now)
        for args in request.call_args_list:
            self.assertFalse(args.kwargs['allow_redirects'])
        return data, report, [call.args[0] for call in request.call_args_list]

    def test_fresh_tracker_is_the_only_request(self):
        data, report, urls = self.fetch(reply(NOW))
        self.assertEqual(urls, ['http://local.test/api/tracker/data?server=3&event=332&tier=1000'])
        self.assertEqual(report['successful_sources'], ['speedtracker_1'])
        self.assertEqual(data, reply(NOW)['cutoffs'])

    def test_stale_invalid_redirect_and_empty_try_next_tracker_first(self):
        for first in (reply(NOW-HOUR), reply(NOW, -1), None, {'cutoffs': []}, RuntimeError('timeout')):
            with self.subTest(first=first):
                data, report, urls = self.fetch(first, reply(NOW))
                self.assertEqual(len(urls), 2)
                self.assertTrue(urls[-1].startswith('https://second.test/'))
                self.assertEqual(report['successful_sources'], ['speedtracker_2'])
                self.assertEqual(data[-1]['time'], NOW)

    def test_bestdori_only_after_trackers_and_newest_stale_snapshot_wins(self):
        _, report, urls = self.fetch(None, None, reply(NOW))
        self.assertEqual(len(urls), 3)
        self.assertIn('bestdori.com', urls[-1])
        self.assertEqual(report['successful_sources'], ['bestdori'])
        data, report, _ = self.fetch(reply(NOW-HOUR), None, reply(NOW-2*HOUR), {'cutoffs': []})
        self.assertEqual(report['successful_sources'], ['speedtracker_1'])
        self.assertEqual(data[-1]['time'], NOW-HOUR)

    def test_finished_event_accepts_game_end_one_second_before_the_model_grid(self):
        _, report, urls = self.fetch(reply(END), now=END+HOUR)
        self.assertEqual(len(urls), 1)
        self.assertEqual(report['successful_sources'], ['speedtracker_1'])

    def test_json_http_client_rejects_redirect_even_if_the_body_looks_valid(self):
        with patch('utils.http_utils.requests.get') as get:
            get.return_value.status_code = 302
            get.return_value.json.return_value = reply(NOW)
            self.assertIsNone(get_json_with_retry('http://local.test/api/events', allow_redirects=False))
            self.assertFalse(get.call_args.kwargs['allow_redirects'])
            get.return_value.json.assert_not_called()
