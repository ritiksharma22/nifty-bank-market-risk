"""A stand-in for `streamlit` and `altair` used to drive the dashboard script in tests.

It executes every line of app/streamlit_app.py with realistic widget values, records what would be shown,
and flags problems Streamlit itself would raise: duplicate widget IDs, a progress value outside [0, 1],
non-DataFrame tables. It does NOT validate Streamlit's or Altair's real APIs or render anything.
"""
from __future__ import annotations

import pandas as pd


class StopApp(Exception):
    pass


class Anything:
    """Permissive object: any attribute, call or operator returns another Anything (used for altair)."""

    def __getattr__(self, _):
        return Anything()

    def __call__(self, *a, **k):
        return Anything()

    def __add__(self, o):
        return Anything()

    __or__ = __and__ = __radd__ = __add__


class FakeStreamlit:
    def __init__(self, overrides: dict | None = None):
        self.overrides = overrides or {}
        self.calls: list[tuple[str, tuple, dict]] = []
        self.widget_ids: set = set()
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.column_config = Anything()

    # --- containers
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def sidebar(self):
        return self

    def tabs(self, labels):
        self.calls.append(("tabs", (labels,), {}))
        return [self for _ in labels]

    def columns(self, spec, **_):
        return [self for _ in range(spec if isinstance(spec, int) else len(spec))]

    def expander(self, label, expanded=False):
        self.calls.append(("expander", (label,), {}))
        return self

    container = spinner = lambda self, *a, **k: self  # noqa: E731

    # --- caching
    def cache_data(self, func=None, **_):
        if func is None:
            return lambda f: f
        return func

    # --- widgets
    def _wid(self, kind, label, key):
        wid = (kind, label, key)
        if wid in self.widget_ids:
            raise AssertionError(f"duplicate widget {wid}")
        self.widget_ids.add(wid)

    def number_input(self, label, min_value=None, max_value=None, value=None, step=None, key=None, **_):
        self._wid("number_input", label, key)
        v = self.overrides.get(label, value)
        assert (min_value is None or v >= min_value) and (max_value is None or v <= max_value), label
        return v

    def radio(self, label, options, index=0, format_func=str, key=None, **_):
        self._wid("radio", label, key)
        [format_func(o) for o in options]
        v = self.overrides.get(label, options[index])
        assert v in options, (label, v)
        return v

    selectbox = radio

    def slider(self, label, min_value=None, max_value=None, value=None, step=None, key=None, **_):
        self._wid("slider", label, key)
        v = self.overrides.get(label, value)
        lo, hi = (v if isinstance(v, tuple) else (v, v))
        assert min_value <= lo <= hi <= max_value, (label, v)
        return v

    def toggle(self, label, value=False, key=None, **_):
        self._wid("toggle", label, key)
        return self.overrides.get(label, value)

    def multiselect(self, label, options, default=None, format_func=str, key=None, **_):
        self._wid("multiselect", label, key)
        [format_func(o) for o in options]
        return self.overrides.get(label, default or [])

    def text_input(self, label, value="", key=None, **_):
        self._wid("text_input", label, key)
        return self.overrides.get(label, value)

    def download_button(self, label, data, file_name=None, mime=None, key=None, **_):
        self._wid("download_button", label, key)
        assert isinstance(data, (bytes, str)) and file_name
        return False

    # --- display
    def dataframe(self, df, **kw):
        assert isinstance(df, pd.DataFrame), type(df)
        self.calls.append(("dataframe", (df,), kw))

    def altair_chart(self, chart, **kw):
        self.calls.append(("altair_chart", (chart,), kw))

    def progress(self, value, text=None):
        assert 0 <= value <= 1, value
        self.calls.append(("progress", (value,), {"text": text}))

    def metric(self, label, value, delta=None, **kw):
        assert isinstance(value, (str, int, float)), (label, value)
        self.calls.append(("metric", (label, value, delta), kw))

    def warning(self, msg, **_):
        self.warnings.append(str(msg))

    def error(self, msg, **_):
        self.errors.append(str(msg))

    def stop(self):
        raise StopApp

    def __getattr__(self, name):  # title, markdown, latex, caption, info, line_chart, graphviz_chart, ...
        def rec(*a, **k):
            self.calls.append((name, a, k))
        return rec
