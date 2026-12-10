"""Tests for abipy.tools.serialization module."""

from __future__ import annotations

import os
import pickle
import subprocess

import numpy as np
import pytest

from abipy.core.mixins import NotebookWriter
from abipy.tools.serialization import (
    HasPickleIO,
    Serializable,
    pmg_pickle_load,
    restricted_pickle_load,
)


class _DummySerializable(Serializable):
    def __init__(self, data):
        self.data = data


class _DummyPickleIO(HasPickleIO):
    def __init__(self, data):
        self.data = data


class _ExecPayload:
    def __init__(self, marker_path: str):
        self.marker_path = marker_path

    def __reduce__(self):
        return (exec, (f"open({self.marker_path!r}, 'w').write('pwned')",))


class _OsSystemPayload:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


class _SubprocessPayload:
    def __reduce__(self):
        return (subprocess.Popen, (["echo", "pwned"],))


def test_serializable_and_has_pickle_io_roundtrip(tmp_path):
    arr = np.array([1.0, 2.0, 3.0])

    s_obj = _DummySerializable({"arr": arr, "label": "si"})
    s_path = tmp_path / "dummy.pickle"
    s_obj.pickle_dump(s_path)
    loaded_s = _DummySerializable.pickle_load(s_path)
    assert isinstance(loaded_s, _DummySerializable)
    assert loaded_s.data["label"] == "si"
    np.testing.assert_array_equal(loaded_s.data["arr"], arr)

    io_obj = _DummyPickleIO({"arr": arr, "n": 42})
    io_obj.pickle_dump(tmp_path)
    loaded_io = _DummyPickleIO.pickle_load(tmp_path)
    assert isinstance(loaded_io, _DummyPickleIO)
    assert loaded_io.data["n"] == 42
    np.testing.assert_array_equal(loaded_io.data["arr"], arr)


@pytest.mark.parametrize("payload_cls", [_ExecPayload, _OsSystemPayload, _SubprocessPayload])
def test_restricted_pickle_load_blocks_arbitrary_code_execution(tmp_path, payload_cls):
    marker = tmp_path / "marker.txt"
    payload = payload_cls(str(marker)) if payload_cls is _ExecPayload else payload_cls()
    evil_path = tmp_path / "evil.pickle"
    with open(evil_path, "wb") as fh:
        pickle.dump(payload, fh)

    with open(evil_path, "rb") as fh, pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        restricted_pickle_load(fh)

    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        Serializable.pickle_load(evil_path)

    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        HasPickleIO.pickle_load(tmp_path, basename="evil.pickle")

    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        NotebookWriter.pickle_load(str(evil_path))

    with open(evil_path, "rb") as fh, pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        pmg_pickle_load(fh)

    assert not marker.exists()
