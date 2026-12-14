"""SpeedTracker calendars, with per-server fallbacks for older or sparse catalogs."""
import time

from data.constants import Bestdoriurl, eventTypeMap
from data.cutoff_sources import speedtracker_urls
from utils.http_utils import get_json_with_retry

CN = 3


def _dates(event, server):
    starts, ends = event.get('startAt'), event.get('endAt')
    if not isinstance(starts, list) or not isinstance(ends, list) or server >= min(len(starts), len(ends)):
        return None
    try:
        start, end = int(starts[server]), int(ends[server])
    except (ValueError, TypeError, OverflowError):
        return None
    if 10**12 <= start < end < 10**13:
        return start, end
    return None


def _active(event, now):
    dates = _dates(event, CN)
    return dates and dates[0] <= now < dates[1]


def _merge(base, updates, now):
    """Never combine a start and an end from different calendars."""
    result = dict(base)
    if not isinstance(updates, dict):
        return result
    for key, event in updates.items():
        if not str(key).isdecimal() or not isinstance(event, dict):
            continue
        old = result.get(key, {})
        dates = [_dates(event, i) for i in range(5)]
        if not any(dates):
            continue
        item = {**old, **{k: v for k, v in event.items() if v is not None}}
        if not isinstance(item.get('eventType'), str) or item['eventType'] not in eventTypeMap:
            item['eventType'] = old.get('eventType')
        characters = item.get('characters')
        if not isinstance(characters, list) or not all(isinstance(c, dict) and 'characterId' in c for c in characters):
            item.pop('characters', None)
            if old.get('characters'):
                item['characters'] = old['characters']
        if _active(old, now) and not _active(event, now):
            dates[CN] = None
        pairs = [pair or _dates(old, i) or (None, None) for i, pair in enumerate(dates)]
        item['startAt'] = [pair[0] for pair in pairs]
        item['endAt'] = [pair[1] for pair in pairs]
        result[key] = item
    return result


def fetch_event_catalog(previous, *, now_ms=None, fetch_json=None):
    now = time.time_ns() // 1_000_000 if now_ms is None else now_ms
    fetch = fetch_json or get_json_with_retry
    previous = {key: value for key, value in previous.items()
                if str(key).isdecimal() and isinstance(value, dict) and isinstance(value.get('eventType'), str)}
    trackers = {}
    for url in speedtracker_urls():
        data = fetch(f'{url}/api/events', max_retries=1, timeout=(2, 5), allow_redirects=False)
        # Keep the first valid schedule for each server. A later instance can fill missing dates.
        trackers = _merge(_merge({}, data, now), trackers, now)
        if any(_active(event, now) and event.get('eventType') for event in trackers.values()):
            break
    if not any(_active(event, now) and event.get('eventType') and 'characters' in event
               for event in trackers.values()):
        fallback = fetch(f'{Bestdoriurl}/api/events/all.6.json', max_retries=1, timeout=(2, 5))
        previous = _merge(previous, fallback, now)
    merged = _merge(previous, trackers, now)
    # A calendar with dates alone is not sufficient to construct the model input.
    return {key: item for key, item in merged.items() if item.get('eventType') in eventTypeMap}
