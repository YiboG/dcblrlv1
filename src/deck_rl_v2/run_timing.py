"""Nested, process-local wall-clock observations; never feasibility evidence."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from itertools import count
import json
from pathlib import Path
import time

_CURRENT = ContextVar('deck_run_timing', default=None)
_PARENT = ContextVar('deck_run_phase', default=None)
_COUNTERS = ContextVar('deck_counter_timing', default=None)


class CounterTiming:
    """Bounded-size counters for hot paths, with disjoint self-time accounting."""

    def __init__(self, counters, *, clock=None):
        self.counters = counters
        self.clock = clock or time.perf_counter_ns
        self.stack = []

    @contextmanager
    def activate(self):
        token = _COUNTERS.set(self)
        timing = current_timing()
        if timing is not None:
            timing.counter_sets.append(self.counters)
        try:
            yield
        finally:
            _COUNTERS.reset(token)

    @contextmanager
    def measure(self, name):
        frame = [self.clock(), 0]
        self.stack.append(frame)
        self.counters[name + '_calls'] += 1
        try:
            yield
        finally:
            elapsed = self.clock() - frame[0]
            self.stack.pop()
            if self.stack:
                self.stack[-1][1] += elapsed
            self.counters[name + '_nanoseconds'] += elapsed
            self.counters[name + '_self_nanoseconds'] += elapsed - frame[1]

    def timed(self, name):
        def decorate(function):
            @wraps(function)
            def wrapped(*args, **kwargs):
                with self.measure(name):
                    return function(*args, **kwargs)
            return wrapped
        return decorate

    def iterate(self, name):
        """Measure next() only, leaving consumer work outside the generator."""
        def decorate(function):
            @wraps(function)
            def wrapped(*args, **kwargs):
                iterator = function(*args, **kwargs)
                self.counters[name + '_calls'] += 1
                try:
                    while True:
                        with self.measure(name + '_advance'):
                            try:
                                item = next(iterator)
                            except StopIteration as done:
                                return done.value
                        self.counters[name + '_candidates'] += 1
                        yield item
                finally:
                    iterator.close()
            return wrapped
        return decorate


def _covered(intervals):
    total = 0.
    right = None
    for start, end in sorted(intervals):
        if right is None or start > right:
            total += end-start
        elif end > right:
            total += end-right
        right = end if right is None else max(right, end)
    return total


class RunTiming:
    def __init__(self, *, clock=None):
        self._clock = clock or time.perf_counter
        self.started = self._clock()
        self._ids = count(1)
        self._phases = []
        self.counter_sets = []

    @contextmanager
    def phase(self, name, **details):
        row = dict(id=next(self._ids), parent_id=_PARENT.get() if _CURRENT.get() is self else None,
                   name=name, start=self._clock(), end=None, status='running', details=details)
        self._phases.append(row)
        token = _PARENT.set(row['id'])
        try:
            yield
        except BaseException as error:
            row['status'] = 'error'
            row['error_type'] = type(error).__name__
            raise
        else:
            row['status'] = 'complete'
        finally:
            row['end'] = self._clock()
            _PARENT.reset(token)

    def snapshot(self):
        now = self._clock()
        rows = []
        summary = {}
        for original in self._phases:
            row = dict(original)
            start, end = row.pop('start'), row.pop('end')
            end = now if end is None else end
            children = [(max(start, c['start']), min(end, now if c['end'] is None else c['end']))
                        for c in self._phases if c['parent_id'] == row['id']
                        and c['start'] < end and (now if c['end'] is None else c['end']) > start]
            inclusive = end-start
            exclusive = max(0., inclusive-_covered(children))
            row.update(start_seconds=start-self.started, end_seconds=end-self.started,
                       inclusive_seconds=inclusive, exclusive_seconds=exclusive)
            rows.append(row)
            aggregate = summary.setdefault(row['name'], dict(calls=0, inclusive_seconds=0., exclusive_seconds=0.))
            aggregate['calls'] += 1
            aggregate['inclusive_seconds'] += inclusive
            aggregate['exclusive_seconds'] += exclusive
        roots = [(r['start_seconds'], r['end_seconds']) for r in rows if r['parent_id'] is None]
        total = now-self.started
        return dict(schema='deck-run-observability/1', clock='time.perf_counter',
                    total_seconds=total, unattributed_seconds=max(0., total-_covered(roots)),
                    phases=rows, summary=summary,
                    counter_sets=[dict(counters) for counters in self.counter_sets],
                    accounting='Inclusive values contain children; do not add parent and child. '
                               'Exclusive values include own work and unmeasured gaps. '
                               'Unattributed is wall time outside root phases; overlapping phases are not additive.')


def current_timing():
    return _CURRENT.get()


@contextmanager
def use_timing(timing):
    previous = _CURRENT.get()
    token = _CURRENT.set(timing)
    parent = _PARENT.set(None) if previous is not timing else None
    try:
        yield timing
    finally:
        if parent is not None:
            _PARENT.reset(parent)
        _CURRENT.reset(token)


@contextmanager
def phase(name, **details):
    counters = _COUNTERS.get()
    if counters is not None:
        with counters.measure(name):
            with _run_phase(name, **details):
                yield
    else:
        with _run_phase(name, **details):
            yield


@contextmanager
def _run_phase(name, **details):
    timing = current_timing()
    if timing is None:
        yield
    else:
        with timing.phase(name, **details):
            yield


def timed(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if current_timing() is None and _COUNTERS.get() is None:
                return function(*args, **kwargs)
            with phase(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def write_timing(path, timing=None):
    timing = timing if timing is not None else current_timing()
    if timing is None:
        return
    path = Path(path)
    payload = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    payload['observability'] = timing.snapshot()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
