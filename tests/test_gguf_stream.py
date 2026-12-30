"""Streaming GGUF ASR (speech.cpp / CrispASR realtime WebSocket) unit tests.

No network, models, audio devices, or GPU: the WebSocket layer is exercised
through fake send-only connections and direct event dispatch, and the main.py
translation policy through a bare app instance.
"""

import asyncio
import json
import os
import queue
import sys
import threading
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import asr_gguf
from asr_gguf import resolve_streaming
from asr_gguf_stream import (
    BaseStreamSession,
    CrispasrStreamSession,
    SpeechStreamSession,
    _STREAM_RATE,
    _CRISPASR_STREAM_RATE,
    _CRISPASR_WS_PORT_OFFSET,
    _to_stream_pcm,
)

main = pytest.importorskip("main")


def _streaming_entry():
    return {"id": "gguf:x", "display": "speech.cpp:x", "use_stream": True}


def _plain_entry():
    return {"id": "gguf:y", "display": "speech.cpp:y"}


def test_resolve_streaming_follows_entry_capability():
    # Streaming is a per-model capability: only "use_stream": True entries stream.
    assert resolve_streaming(_streaming_entry()) is True
    assert resolve_streaming(_plain_entry()) is False


def test_to_stream_pcm_resamples_16k_to_24k():
    audio = np.sin(2 * np.pi * 440 * np.arange(400) / 16000).astype(np.float32)
    pcm = _to_stream_pcm(audio, 16000)
    assert pcm.dtype == np.dtype("<i2")
    assert len(pcm) == 600  # 25 ms at 16 kHz -> 25 ms at 24 kHz
    assert pcm.min() >= -32768 and pcm.max() <= 32767


def test_to_stream_pcm_passthrough_and_empty():
    audio = np.zeros(240, dtype=np.float32)
    assert len(_to_stream_pcm(audio, _STREAM_RATE)) == 240
    assert len(_to_stream_pcm(np.zeros(0, dtype=np.float32), 16000)) == 0
    # Out-of-range input is clipped, never wraps.
    loud = np.array([2.0, -2.0, 0.5], dtype=np.float32)
    pcm = _to_stream_pcm(loud, 16000)
    assert pcm.max() <= 32767 and pcm.min() >= -32768


class FakeWS:
    """Records sent frames; mirrors the parts of websockets.ClientConnection
    that the GGUF stream sessions use."""

    def __init__(self):
        self.sent = []

    async def send(self, data):
        self.sent.append(json.loads(data))

    async def close(self):
        pass


def _session(**kwargs):
    return SpeechStreamSession("127.0.0.1", 1, **kwargs)


def test_delta_events_accumulate_current_utterance_text():
    s = _session()
    deltas = []
    s.on_delta = deltas.append
    asyncio.run(s._handle_event({
        "type": "conversation.item.input_audio_transcription.delta",
        "delta": "今日は",
    }))
    asyncio.run(s._handle_event({
        "type": "conversation.item.input_audio_transcription.delta",
        "delta": "いい",
    }))
    assert deltas == ["今日は", "今日はいい"]
    assert s._text == "今日はいい"


def test_completed_event_reaches_callback():
    s = _session()
    got = []
    s.on_completed = got.append
    s._text = "今日はいい天気です。"
    asyncio.run(s._handle_event({
        "type": "conversation.item.input_audio_transcription.completed",
        "transcript": "今日はいい天気です。",
    }))
    assert got == ["今日はいい天気です。"]
    assert s._text == ""  # settled utterance text is dropped


def test_commit_while_not_ready_is_deferred_not_lost():
    """A commit requested during the handshake is remembered and sent right
    after the buffered appends flush, instead of being silently dropped."""
    s = _session()
    ws = FakeWS()
    s._ws = ws
    s._ready = False
    asyncio.run(s._send_commit())
    assert ws.sent == []
    assert s._commit_pending is True
    asyncio.run(s._send_append("AAA"))
    assert list(s._pending) == ["AAA"]
    s._ready = True
    asyncio.run(s._flush_pending())
    assert [m["type"] for m in ws.sent] == [
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
    ]
    assert s._commit_pending is False
    assert s._settling is True


def test_settle_timeout_settles_when_completed_never_arrives():
    s = _session()
    flushed = []
    s.on_flush = lambda: flushed.append(True)
    s._settling = True
    s._text = "まだ"
    s._settle_timeout()
    assert s._settling is False
    assert s._text == ""
    assert flushed == [True]
    # Not settling: the timeout is a no-op.
    s._settling = False
    flushed.clear()
    s._settle_timeout()
    assert flushed == []


def test_new_append_settles_stuck_utterance():
    """A new utterance beginning while the previous one never confirmed
    forces the settle so old text cannot leak into the new one."""
    s = _session()
    ws = FakeWS()
    s._ws = ws
    s._ready = True
    flushed = []
    s.on_flush = lambda: flushed.append(True)
    s._settling = True
    s._text = "前の話"
    asyncio.run(s._send_append("BBB"))
    assert flushed == [True]
    assert s._settling is False
    assert s._text == ""  # old text dropped; the append proceeds
    assert ws.sent == [{"type": "input_audio_buffer.append", "audio": "BBB"}]


def test_commit_keeps_text_until_completed_confirms():
    """Commit sends the event and marks the utterance settling, but the text
    is kept: trailing deltas of the settling utterance must not re-emit."""
    s = _session()
    ws = FakeWS()
    s._ws = ws
    s._ready = True
    deltas = []
    flushed = []
    s.on_delta = deltas.append
    s.on_flush = lambda: flushed.append(True)
    # Audio must be in the buffer for a commit to be sent: committing a clean
    # buffer is a server-side error (input_audio_buffer_commit_empty), so the
    # session skips clean commits.
    s._text = "明日は"
    asyncio.run(s._send_append("AAA"))
    asyncio.run(s._send_commit())
    assert ws.sent == [
        {"type": "input_audio_buffer.append", "audio": "AAA"},
        {"type": "input_audio_buffer.commit"},
    ]
    assert s._settling is True
    assert s._text == "明日は"  # kept until `completed` arrives
    assert flushed == []       # owner state settles on `completed`, not here
    # A late delta for the settling utterance is absorbed, not dispatched.
    asyncio.run(s._handle_event({
        "type": "conversation.item.input_audio_transcription.delta",
        "delta": "晴れ",
    }))
    assert s._text == "明日は晴れ"
    assert deltas == []
    # The confirmation settles the utterance: flush fires, text resets.
    asyncio.run(s._handle_event({
        "type": "conversation.item.input_audio_transcription.completed",
        "transcript": "明日は晴れ",
    }))
    assert s._settling is False
    assert s._text == ""
    assert flushed == [True]


def test_appends_buffer_until_session_ready_then_flush():
    s = _session()
    ws = FakeWS()
    s._ws = ws
    s._ready = False
    asyncio.run(s._send_append("AAA"))
    assert ws.sent == []
    assert list(s._pending) == ["AAA"]
    s._ready = True
    asyncio.run(s._flush_pending())
    assert ws.sent == [{"type": "input_audio_buffer.append", "audio": "AAA"}]
    assert not s._pending


def test_session_update_payload_with_language():
    s = _session()
    s.language = "ja"
    ws = FakeWS()
    s._ws = ws
    asyncio.run(s._send_session_update())
    msg = ws.sent[0]
    assert msg["type"] == "session.update"
    inp = msg["session"]["audio"]["input"]
    assert inp["format"] == {"type": "audio/pcm", "rate": _STREAM_RATE}
    assert inp["turn_detection"] is None
    assert inp["transcription"] == {"language": "ja"}


def test_session_update_omits_transcription_without_language():
    s = _session()
    ws = FakeWS()
    s._ws = ws
    asyncio.run(s._send_session_update())
    inp = ws.sent[0]["session"]["audio"]["input"]
    assert "transcription" not in inp


def test_buffer_full_error_triggers_commit_clear_and_flush():
    s = _session()
    ws = FakeWS()
    s._ws = ws
    s._text = "何か"
    flushed = []
    s.on_flush = lambda: flushed.append(True)
    asyncio.run(s._handle_event({
        "type": "error",
        "code": "input_audio_buffer_full",
        "message": "buffer full",
    }))
    assert [m["type"] for m in ws.sent] == [
        "input_audio_buffer.commit",
        "input_audio_buffer.clear",
    ]
    assert s._text == ""
    assert flushed == [True]


def test_other_error_events_are_logged_not_fatal():
    s = _session()
    ws = FakeWS()
    s._ws = ws
    asyncio.run(s._handle_event({
        "type": "error", "code": "something_else", "message": "oops",
    }))
    assert ws.sent == []


def _stream_app():
    """Bare LiveTranslateApp wired for the streaming handlers only."""
    app = main.LiveTranslateApp.__new__(main.LiveTranslateApp)
    app._asr = None  # _stream_lang() -> "auto"
    app._stream_done = ""
    app._stream_tail = ""
    app._stream_pending = ""
    app._stable_subtitles = False
    app._overlay = None
    app._subwin = None
    emitted = []
    app._process_segment_text = lambda text, lang, asr_ms=0: emitted.append(text)
    return app, emitted


def test_stream_delta_emits_each_sentence_once():
    """Deltas carry the full cumulative text; settled sentences must not
    be re-emitted as later deltas arrive."""
    app, emitted = _stream_app()
    app._handle_stream_delta("今日はいい天")
    app._handle_stream_delta("今日はいい天気です。")
    app._handle_stream_delta("今日はいい天気です。明日は")
    app._handle_stream_delta("今日はいい天気です。明日は会議があります。")
    assert emitted == ["今日はいい天気です。", "明日は会議があります。"]
    assert app._stream_tail == ""


def test_stream_short_sentence_buffers_until_next():
    app, emitted = _stream_app()
    app._handle_stream_delta("はい。")
    assert emitted == []
    assert app._stream_pending == "はい。"
    app._handle_stream_delta("はい。それでは、会議を始めましょう。")
    assert emitted == ["はい。それでは、会議を始めましょう。"]
    assert app._stream_pending == ""


def test_stream_unterminated_tail_is_held_then_forced():
    app, emitted = _stream_app()
    short_tail = "あい" * 30  # 60 chars without any terminator
    app._handle_stream_delta(short_tail)
    assert emitted == []  # held as tentative tail, below the force threshold
    assert app._stream_tail == short_tail
    long_tail = short_tail + "うえ" * 30  # 120 chars, past the guard
    app._handle_stream_delta(long_tail)
    assert emitted == [long_tail]  # translated as-is, not re-emitted later
    assert app._stream_tail == ""
    assert app._stream_done == long_tail


def test_stream_flush_settles_pending_and_tail():
    app, emitted = _stream_app()
    app._stream_pending = "はい。"
    app._stream_tail = "それでは"
    app._handle_stream_flush()
    assert emitted == ["はい。それでは"]
    assert app._stream_pending == ""
    assert app._stream_tail == ""
    assert app._stream_done == ""


def test_stream_delta_resyncs_after_utterance_reset():
    """After a commit the session restarts the utterance; the prefix mismatch
    must not corrupt the settled-prefix tracking."""
    app, emitted = _stream_app()
    app._handle_stream_delta("今日はいい天気です。")
    app._handle_stream_delta("明日は会議があります。")
    assert emitted == ["今日はいい天気です。", "明日は会議があります。"]


def test_stream_completed_redispatch_never_duplicates_tentative():
    """End-to-end regression for the rollup duplication bug.

    speech.cpp re-dispatches the canonical completed transcript - which carries
    the final punctuation the last partial lacked - as a delta while the
    unpunctuated partial is still on screen as the tentative. The tentative
    must settle before the finalized sentence is queued, so a rollup window
    never renders or stores the sentence joined with its own stale partial
    ("A。 | A")."""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from subtitle_window import SubtitleWindow

    qapp = QApplication.instance() or QApplication([])  # noqa: F841  (kept for the app it creates)
    win = SubtitleWindow({
        "auto_hide_timeout": 0,
        "sentences": 1,
        "window_width": 700,
        "layout_mode": "rollup",
        "max_lines": 3,
        "fixed_height": True,
    })
    win._min_display_ms = 0
    win._refresh_timer.setInterval(0)
    win.show()
    try:
        app, emitted = _stream_app()
        app._subwin = win
        app._asr = types.SimpleNamespace(language="ja")

        def emit(text, lang, asr_ms=0):
            text = (text or "").strip()
            if text:
                emitted.append(text)
                win.upsert_original(len(emitted), text)

        app._process_segment_text = emit
        tw = win._text_widgets[0]

        # Record every rollup render: the finalized sentence must never be
        # displayed next to its own stale partial (the duplication bug).
        rendered = []
        real_set_text = tw.set_text

        def record(text, animate=True, parts=None):
            rendered.append(text)
            real_set_text(text, animate, parts=parts)

        tw.set_text = record

        def pump():
            QTest.qWait(20)
            QCoreApplication.sendPostedEvents()

        # Utterance 1: partial deltas, then the canonical completed text
        # re-dispatched as a delta, then the VAD flush.
        u1 = "誰よ、あのエクセルのマクロ君のやつよ出てこいよ。またなってる。"
        for p in [
            "誰よ",
            "誰よ、あのエクセルのマクロ君の",
            "誰よ、あのエクセルのマクロ君のやつよ出てこいよ。またな",
            u1,  # completed re-dispatch
        ]:
            app._handle_stream_delta(p)
            pump()
        app._handle_stream_flush()
        pump()

        # Utterance 2: same shape, shorter.
        u2 = "おい、ブラック企業じゃねえか。"
        for p in ["おい", "おい、ブラック企業じゃねえか", u2]:
            app._handle_stream_delta(p)
            pump()
        app._handle_stream_flush()
        pump()

        assert emitted == [
            "誰よ、あのエクセルのマクロ君のやつよ出てこいよ。",
            "またなってる。",
            "おい、ブラック企業じゃねえか。",
        ]
        assert tw._history == emitted
        assert all(" | " not in h for h in tw._history)
        assert tw._text == ""
        # The last partial of utterance 1 lacked the final "。"; it must never
        # appear joined with its own finalized sentence.
        stale = "誰よ、あのエクセルのマクロ君の"
        assert not any(" | " + stale in t for t in rendered), rendered
    finally:
        win.close()


def test_append_resamples_and_sends_only_appends(monkeypatch):
    s = _session()
    ws = FakeWS()
    s._ws = ws
    s._ready = True
    s._loop = object()  # append/commit only check the loop exists; run it inline

    def fake_run(coro, loop):
        return asyncio.run(coro)

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", fake_run)

    chunk = np.zeros(400, dtype=np.float32)  # 25 ms at 16 kHz
    for _ in range(100):
        s.append(chunk)
    # Appends flow without any periodic commit cadence.
    assert [m["type"] for m in ws.sent] == ["input_audio_buffer.append"] * 100


def test_commit_settles_utterance_and_fires_flush(monkeypatch):
    s = _session()
    ws = FakeWS()
    s._ws = ws
    s._ready = True
    s._loop = object()
    flushed = []
    s.on_flush = lambda: flushed.append(True)

    def fake_run(coro, loop):
        return asyncio.run(coro)

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", fake_run)

    s.append(np.zeros(400, dtype=np.float32))
    s._text = "今日は"
    s.commit()  # VAD went quiet: send the commit
    assert [m["type"] for m in ws.sent] == [
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
    ]
    # The flush fires when the server confirms, not when the commit is sent.
    assert flushed == []
    assert s._settling is True
    asyncio.run(s._handle_event({
        "type": "conversation.item.input_audio_transcription.completed",
        "transcript": "今日は",
    }))
    assert s._text == ""
    assert flushed == [True]


def test_enqueue_asr_never_drops_flush_events():
    """On a full queue an ordinary segment is sacrificed; flush events
    (vad_flush/stream_flush) survive so per-utterance state stays consistent."""
    app = main.LiveTranslateApp.__new__(main.LiveTranslateApp)
    app._asr_queue = queue.Queue(maxsize=4)
    for i in range(4):
        app._asr_queue.put_nowait(("stream_delta", f"d{i}"))
    app._enqueue_asr("stream_flush", None)
    types = []
    while not app._asr_queue.empty():
        types.append(app._asr_queue.get_nowait()[0])
    assert "stream_flush" in types
    assert types.count("stream_delta") == 3  # one droppable got dropped

    # A flush already queued is preserved even when a droppable arrives after.
    app._asr_queue = queue.Queue(maxsize=4)
    for i in range(3):
        app._asr_queue.put_nowait(("stream_delta", f"d{i}"))
    app._asr_queue.put_nowait(("stream_flush", None))
    app._enqueue_asr("interim", None)
    types = []
    while not app._asr_queue.empty():
        types.append(app._asr_queue.get_nowait()[0])
    assert "stream_flush" in types


def test_start_stream_session_falls_back_without_websockets(monkeypatch):
    """Missing websockets must leave stream_session None so the capture loop
    uses the buffered path instead of streaming into a dead session."""
    monkeypatch.setitem(sys.modules, "websockets", None)
    engine = asr_gguf.GGUFEngine.__new__(asr_gguf.GGUFEngine)
    engine.stream_session = None
    engine.language = None
    engine._entry = {}
    asr_gguf.GGUFEngine._start_stream_session(engine)
    assert engine.stream_session is None


def test_append_and_commit_are_noops_without_loop():
    s = _session()
    s.append(np.zeros(400, dtype=np.float32))  # loop not up yet: dropped
    s.commit()
    assert s._text == ""


class FakeStream:
    """Records stream session calls for the VAD-gating tests."""

    def __init__(self):
        self.calls = []

    def append(self, audio):
        self.calls.append(("append", audio))

    def commit(self):
        self.calls.append(("commit", None))


def _gate(app, stream, was_speaking, pre_chunks, is_speaking, chunk="c"):
    app._feed_stream_gated(stream, chunk, was_speaking, pre_chunks, is_speaking)
    return stream.calls


def test_gate_appends_while_speaking_without_commit():
    app, _ = _stream_app()
    stream = FakeStream()
    calls = _gate(app, stream, True, None, True)
    assert calls == [("append", "c")]


def test_gate_commits_on_transition_to_silence():
    app, _ = _stream_app()
    stream = FakeStream()
    # The trailing chunk still reaches the stream (right context), then commit.
    calls = _gate(app, stream, True, None, False)
    assert calls == [("append", "c"), ("commit", None)]
    # Still quiet afterwards: nothing flows (no repeated commits).
    _gate(app, stream, False, None, False)
    assert stream.calls == [("append", "c"), ("commit", None)]


def test_gate_mirrors_pre_speech_chunks_at_onset():
    """Onset frames kept by the VAD pre-buffer (FireredVAD consonant padding)
    must reach the stream before the trigger chunk."""
    app, _ = _stream_app()
    stream = FakeStream()
    pre = ["p0", "p1", "p2"]
    calls = _gate(app, stream, False, pre, True)
    assert calls == [("append", "p0"), ("append", "p1"), ("append", "p2"), ("append", "c")]
    # Not at onset: no pre-chunks replayed.
    stream.calls.clear()
    _gate(app, stream, True, None, True)
    assert stream.calls == [("append", "c")]


class FakeVAD:
    """Minimal VAD stand-in for the pause-entry test."""

    def __init__(self, speaking):
        self._is_speaking = speaking
        self.flush_count = 0

    def flush(self):
        self.flush_count += 1
        return None


def test_pause_entry_settles_partial_utterance():
    """Pausing mid-speech: trailing chunk + commit, and the VAD buffer is
    discarded so the next onset starts fresh."""
    app, _ = _stream_app()
    app._vad_lock = threading.Lock()
    app._vad = FakeVAD(True)
    stream = FakeStream()
    app._settle_stream_on_pause(stream, "c")
    assert stream.calls == [("append", "c"), ("commit", None)]
    assert app._vad.flush_count == 1


def test_pause_entry_without_speech_does_nothing():
    app, _ = _stream_app()
    app._vad_lock = threading.Lock()
    app._vad = FakeVAD(False)
    stream = FakeStream()
    app._settle_stream_on_pause(stream, "c")
    assert stream.calls == []
    assert app._vad.flush_count == 0


def test_reset_interim_state_can_preserve_stream_fields():
    """pause() must keep the pending stream text so the commit's flush can
    settle it; the default reset still clears everything."""
    app, _ = _stream_app()
    app._stream_pending = "はい。"
    app._stream_tail = "それでは"
    app._stream_done = "今日は。"
    app._reset_interim_state(reset_stream=False)
    assert app._stream_pending == "はい。"
    assert app._stream_tail == "それでは"
    assert app._stream_done == "今日は。"
    app._reset_interim_state()
    assert app._stream_pending == ""
    assert app._stream_tail == ""
    assert app._stream_done == ""


# --- stale-utterance guards (item_id routing) ---------------------------

_DELTA = "conversation.item.input_audio_transcription.delta"
_DONE = "conversation.item.input_audio_transcription.completed"
_FAILED = "conversation.item.input_audio_transcription.failed"
_COMMITTED = "input_audio_buffer.committed"


def _recording_session():
    s = _session()
    ws = FakeWS()
    s._ws = ws
    s._ready = True
    log = {"delta": [], "completed": [], "flush": []}
    s.on_delta = log["delta"].append
    s.on_completed = log["completed"].append
    s.on_flush = lambda: log["flush"].append(True)
    return s, ws, log


def test_clean_commit_is_skipped():
    """Committing a buffer with no appended audio is a server-side error
    (input_audio_buffer_commit_empty): the session must not send it."""
    s, ws, _ = _recording_session()
    asyncio.run(s._send_commit())
    assert ws.sent == []
    assert s._settling is False


def test_stale_completed_after_settle_is_ignored():
    """A `completed` arriving after the utterance was settled anyway (settle
    timeout) must not re-dispatch the old transcript: that would duplicate the
    subtitle and prematurely settle whatever new utterance is accumulating."""
    s, _ws, log = _recording_session()
    asyncio.run(s._handle_event({"type": _DELTA, "item_id": "u1", "delta": "こんにちは"}))
    assert log["delta"] == ["こんにちは"]
    asyncio.run(s._send_append("AAA"))
    asyncio.run(s._send_commit())
    assert s._settling is True
    # The settle timeout fires without a `completed`.
    s._settle_timeout()
    assert log["flush"] == [True]
    # The late confirmation for the same utterance is stale: ignored entirely.
    asyncio.run(s._handle_event({"type": _DONE, "item_id": "u1", "transcript": "こんにちは"}))
    assert log["delta"] == ["こんにちは"]  # not re-dispatched
    assert log["completed"] == []
    assert log["flush"] == [True]  # no second flush


def test_late_completed_does_not_settle_new_utterance():
    """After a settle, a new utterance accumulates; the old utterance's late
    `completed` must neither flush nor settle the new one."""
    s, _ws, log = _recording_session()
    asyncio.run(s._handle_event({"type": _DELTA, "item_id": "u1", "delta": "はい"}))
    asyncio.run(s._send_append("AAA"))
    asyncio.run(s._send_commit())
    s._settle_timeout()
    assert log["flush"] == [True]
    # Utterance 2 starts accumulating (deltas are dispatched live).
    asyncio.run(s._handle_event({"type": _DELTA, "item_id": "u2", "delta": "いいえ"}))
    asyncio.run(s._handle_event({"type": _DELTA, "item_id": "u2", "delta": "ええ"}))
    assert s._text == "いいえええ"
    assert log["delta"] == ["はい", "いいえ", "いいえええ"]
    # The late confirmation for u1 arrives: stale, so u2 keeps accumulating.
    asyncio.run(s._handle_event({"type": _DONE, "item_id": "u1", "transcript": "はい"}))
    assert log["flush"] == [True]  # still only the first flush
    assert s._settling is False
    assert s._text == "いいえええ"
    # u2's own confirmation settles it normally.
    asyncio.run(s._handle_event({"type": _DONE, "item_id": "u2", "transcript": "いいえええ"}))
    assert log["flush"] == [True, True]
    assert s._text == ""


def test_interleaved_deltas_of_other_utterance_are_dropped():
    """The server may interleave the transcription of a committed (settling)
    utterance with a newer one. Deltas of the other item must not be mixed
    into the tracked utterance's text; its `completed` still recovers them."""
    s, _ws, log = _recording_session()
    asyncio.run(s._handle_event({"type": _DELTA, "item_id": "u1", "delta": "一"}))
    asyncio.run(s._send_append("AAA"))
    asyncio.run(s._send_commit())
    # u2's deltas arrive while u1 is settling: dropped, not appended.
    asyncio.run(s._handle_event({"type": _DELTA, "item_id": "u2", "delta": "二"}))
    assert s._text == "一"
    # u1 confirms; its canonical transcript extends the dispatched text.
    asyncio.run(s._handle_event({"type": _DONE, "item_id": "u1", "transcript": "一です"}))
    assert log["delta"] == ["一", "一です"]
    assert s._text == ""
    # u2's confirmation carries the full transcript: the dropped deltas were
    # never lost.
    asyncio.run(s._handle_event({"type": _DONE, "item_id": "u2", "transcript": "二です"}))
    assert log["delta"] == ["一", "一です", "二です"]
    assert log["flush"] == [True, True]


def test_committed_event_binds_item_for_deltaless_utterance():
    """An utterance whose deltas never arrived is still tracked via the
    `input_audio_buffer.committed` item_id, so its `completed` is accepted
    and a later replay of the same `completed` is rejected."""
    s, _ws, log = _recording_session()
    asyncio.run(s._send_append("AAA"))
    asyncio.run(s._send_commit())
    asyncio.run(s._handle_event({"type": _COMMITTED, "item_id": "u1"}))
    assert s._item == "u1"
    asyncio.run(s._handle_event({"type": _DONE, "item_id": "u1", "transcript": "テキスト"}))
    assert log["delta"] == ["テキスト"]  # canonical transcript recovered
    assert log["completed"] == ["テキスト"]
    assert log["flush"] == [True]
    # A replay of the same confirmation is stale.
    asyncio.run(s._handle_event({"type": _DONE, "item_id": "u1", "transcript": "テキスト"}))
    assert log["delta"] == ["テキスト"]
    assert log["flush"] == [True]


def test_failed_event_settles_utterance():
    """A `failed` event for the tracked utterance settles it so per-utterance
    state cannot leak into the next one."""
    s, _ws, log = _recording_session()
    asyncio.run(s._handle_event({"type": _DELTA, "item_id": "u1", "delta": "あ"}))
    asyncio.run(s._send_append("AAA"))
    asyncio.run(s._send_commit())
    asyncio.run(s._handle_event({"type": _FAILED, "item_id": "u1"}))
    assert s._settling is False
    assert s._text == ""
    assert log["flush"] == [True]
    # The next utterance is tracked afresh.
    asyncio.run(s._handle_event({"type": _DELTA, "item_id": "u2", "delta": "い"}))
    assert log["delta"] == ["あ", "い"]


def test_stop_flushes_unsettled_state():
    """Tearing the session down mid-utterance (reload_speech / engine unload)
    must notify the owner, like a dropped link, so stale pending/tail text
    cannot be glued onto the next utterance's first sentence."""
    s = _session()
    flushed = []
    s.on_flush = lambda: flushed.append(True)
    s._text = "途中"
    s._settling = True
    s.stop()  # no loop/thread: lifecycle branches are skipped
    assert flushed == [True]


def test_stop_without_unsettled_state_does_not_flush():
    s = _session()
    flushed = []
    s.on_flush = lambda: flushed.append(True)
    s.stop()
    assert flushed == []


# --- CrispASR flavor (vLLM Realtime API) ---------------------------------
#
# CrispASR serves /v1/realtime on ws-port + 1 (launched with --ws-port 0 that
# is the HTTP port + 2), expects 16 kHz PCM, announces `session.created` on
# connect instead of answering a session.update, and sends no `item_id`. The
# haas backend has no native realtime session, so its transcripts arrive with
# the commit (commit-only fallback).

def test_to_stream_pcm_at_crispasr_rate():
    # 16 kHz capture -> 16 kHz endpoint: no resampling, samples pass through.
    audio = np.zeros(400, dtype=np.float32)
    pcm = _to_stream_pcm(audio, 16000, _CRISPASR_STREAM_RATE)
    assert len(pcm) == 400
    # The default stays the speech.cpp rate (24 kHz).
    assert len(_to_stream_pcm(audio, 16000)) == 600


def test_crispasr_session_url_and_rate():
    s = CrispasrStreamSession("127.0.0.1", 1)
    assert s._url == (
        f"ws://127.0.0.1:{1 + _CRISPASR_WS_PORT_OFFSET}/v1/realtime"
    )
    assert s._stream_rate == _CRISPASR_STREAM_RATE
    default = _session()
    assert default._url == "ws://127.0.0.1:1/v1/realtime"
    assert default._stream_rate == _STREAM_RATE


def test_crispasr_session_created_marks_ready_and_flushes():
    """CrispASR announces session.created on connect: it readies the session
    and flushes the appends buffered during the (requestless) handshake."""
    s = CrispasrStreamSession("127.0.0.1", 1)
    ws = FakeWS()
    s._ws = ws
    s._ready = False
    asyncio.run(s._send_append("AAA"))
    assert ws.sent == []
    assert list(s._pending) == ["AAA"]
    asyncio.run(s._handle_event({
        "type": "session.created", "turn_detection": "client_commit",
        "partial_transcription": False,
    }))
    assert s._ready is True
    assert ws.sent == [{"type": "input_audio_buffer.append", "audio": "AAA"}]
    assert not s._pending


def test_session_created_does_not_ready_speechcpp_session():
    s = _session()
    s._ready = False
    asyncio.run(s._handle_event({"type": "session.created"}))
    assert s._ready is False  # only session.updated readies a speech.cpp session


def test_crispasr_set_language_is_not_pushed():
    """CrispASR fixes the language at server start; set_language must not queue
    a session.update the server would ignore."""
    s = CrispasrStreamSession("127.0.0.1", 1)
    s.set_language("ja")
    assert s.language == "ja"
    assert s._lang_dirty is False
    s2 = _session()
    s2.set_language("ja")
    assert s2._lang_dirty is True


def test_crispasr_commit_only_flow_without_item_ids():
    """haas has no native realtime session: the commit decodes the utterance,
    deltas arrive while settling, and the canonical completed transcript
    settles it. No event carries an item_id."""
    s = CrispasrStreamSession("127.0.0.1", 1)
    ws = FakeWS()
    s._ws = ws
    s._ready = True
    deltas, completed, flushed = [], [], []
    s.on_delta = deltas.append
    s.on_completed = completed.append
    s.on_flush = lambda: flushed.append(True)
    asyncio.run(s._send_append("AAA"))
    asyncio.run(s._send_commit())
    assert [m["type"] for m in ws.sent] == [
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
    ]
    assert s._settling is True
    asyncio.run(s._handle_event({"type": _DELTA, "delta": "今日は"}))
    asyncio.run(s._handle_event({"type": _DELTA, "delta": "いい天気です。"}))
    assert deltas == []  # absorbed while settling
    assert s._text == "今日はいい天気です。"
    asyncio.run(s._handle_event({"type": _DONE, "transcript": "今日はいい天気です。"}))
    assert deltas == ["今日はいい天気です。"]  # recovered canonically
    assert completed == ["今日はいい天気です。"]
    assert flushed == [True]
    assert s._text == ""


def test_crispasr_late_completed_after_settle_timeout_is_absorbed():
    """Without item_id a late completed cannot be identified by id: after a
    settle timeout it must be consumed, not re-dispatched (that would duplicate
    the subtitle and prematurely settle a newer utterance)."""
    s = CrispasrStreamSession("127.0.0.1", 1)
    ws = FakeWS()
    s._ws = ws
    s._ready = True
    deltas, completed, flushed = [], [], []
    s.on_delta = deltas.append
    s.on_completed = completed.append
    s.on_flush = lambda: flushed.append(True)
    asyncio.run(s._send_append("AAA"))
    asyncio.run(s._send_commit())
    s._settle_timeout()
    assert s._stale_completed is True
    assert flushed == [True]
    # The late confirmation of the timed-out turn is absorbed.
    asyncio.run(s._handle_event({"type": _DONE, "transcript": "こんにちは"}))
    assert s._stale_completed is False
    assert deltas == []
    assert completed == []
    assert flushed == [True]  # no second flush
    # The next utterance settles normally.
    asyncio.run(s._send_append("BBB"))
    asyncio.run(s._send_commit())
    asyncio.run(s._handle_event({"type": _DONE, "transcript": "さようなら"}))
    assert deltas == ["さようなら"]
    assert completed == ["さようなら"]
    assert flushed == [True, True]


def test_stale_completed_guard_is_crispasr_only():
    """speech.cpp routes stragglers by item_id; the absorb guard must not
    interfere with that path."""
    s = _session()
    s._stale_completed = True
    flushed = []
    s.on_flush = lambda: flushed.append(True)
    asyncio.run(s._handle_event({"type": _DONE, "item_id": "u1", "transcript": "文本"}))
    # Unknown item_id: processed normally, and the flag stays untouched.
    assert flushed == [True]
    assert s._stale_completed is True


# --- engine-side wiring (serve args, session endpoint) --------------------

def _bare_engine(entry, **attrs):
    engine = asr_gguf.GGUFEngine.__new__(asr_gguf.GGUFEngine)
    engine.stream_session = None
    engine.language = None
    engine._sample_rate = 16000
    engine._port = 30000
    engine._stream_callbacks = (None, None, None)
    engine._entry = entry
    for key, value in attrs.items():
        setattr(engine, key, value)
    return engine


def _fake_websockets(monkeypatch):
    monkeypatch.setitem(sys.modules, "websockets", types.ModuleType("websockets"))
    # Never let a test session spawn its connection thread.
    monkeypatch.setattr(BaseStreamSession, "start", lambda self: None)


def test_crispasr_stream_session_targets_realtime_port(monkeypatch):
    _fake_websockets(monkeypatch)
    engine = _bare_engine({
        "id": "gguf:crispasr:haas1.0:q8_0:stream", "display": "x",
        "bin_exe": "crispasr.exe", "use_stream": True,
    })
    asr_gguf.GGUFEngine._start_stream_session(engine)
    s = engine.stream_session
    assert s is not None
    assert s._url == (
        f"ws://127.0.0.1:{30000 + _CRISPASR_WS_PORT_OFFSET}/v1/realtime"
    )
    assert s._stream_rate == _CRISPASR_STREAM_RATE
    assert isinstance(s, CrispasrStreamSession)
    assert s._input_rate == 16000


def test_speechcpp_stream_session_stays_on_http_port(monkeypatch):
    _fake_websockets(monkeypatch)
    engine = _bare_engine({
        "id": "gguf:speech.cpp:haas1.5:q8_0:stream", "display": "x",
        "bin_exe": "speech.exe", "use_stream": True,
    })
    asr_gguf.GGUFEngine._start_stream_session(engine)
    s = engine.stream_session
    assert s._url == "ws://127.0.0.1:30000/v1/realtime"
    assert s._stream_rate == _STREAM_RATE
    assert isinstance(s, SpeechStreamSession)


def test_stream_language_change_crispasr_does_not_touch_session():
    engine = _bare_engine({"bin_exe": "crispasr.exe", "use_stream": True})
    engine._streaming = True
    s = CrispasrStreamSession("127.0.0.1", 1)
    engine.stream_session = s
    engine.set_language("ja")
    assert engine.language == "ja"
    assert s.language is None  # the session was never asked to update
    assert s._lang_dirty is False


def test_stream_language_change_speechcpp_reaches_session():
    engine = _bare_engine({"bin_exe": "speech.exe", "use_stream": True})
    engine._streaming = True
    s = _session()
    engine.stream_session = s
    engine.set_language("ja")
    assert s.language == "ja"
    assert s._lang_dirty is True


def _capture_backend_start(monkeypatch, exe):
    captured = {}

    monkeypatch.setattr(asr_gguf, "_ensure_gguf_bin", lambda entry, **kw: exe)

    class FakeProc:
        def poll(self):
            return None

    def fake_popen(args, **kwargs):
        captured["args"] = list(args)
        return FakeProc()

    monkeypatch.setattr(asr_gguf.subprocess, "Popen", fake_popen)
    return captured


def test_crispasr_stream_backend_opens_realtime_ws_port(monkeypatch):
    captured = _capture_backend_start(monkeypatch, "crispasr.exe")
    engine = _bare_engine({
        "id": "gguf:crispasr:haas1.0:q8_0:stream", "display": "x",
        "bin_exe": "crispasr.exe", "backend": "haas", "model": "m",
        "diarize": "", "use_stream": True,
    })
    engine._streaming = True
    engine._wait_ready = lambda timeout=1800.0: None
    engine._start_backend()
    args = captured["args"]
    assert args[args.index("--ws-port") + 1] == "0"
    # Language unknown at first start: no --language flag (server auto-detects).
    assert "--language" not in args


def test_crispasr_stream_backend_passes_start_language(monkeypatch):
    captured = _capture_backend_start(monkeypatch, "crispasr.exe")
    engine = _bare_engine({
        "id": "gguf:crispasr:haas1.0:q8_0:stream", "display": "x",
        "bin_exe": "crispasr.exe", "backend": "haas", "model": "m",
        "diarize": "", "use_stream": True,
    })
    engine._streaming = True
    engine.language = "ja"
    engine._wait_ready = lambda timeout=1800.0: None
    engine._start_backend()
    args = captured["args"]
    assert args[args.index("--language") + 1] == "ja"


def test_crispasr_buffered_backend_opens_no_ws_port(monkeypatch):
    captured = _capture_backend_start(monkeypatch, "crispasr.exe")
    engine = _bare_engine({
        "id": "gguf:crispasr:haas1.0:q8_0", "display": "x",
        "bin_exe": "crispasr.exe", "backend": "haas", "model": "m",
        "diarize": "",
    })
    engine._streaming = False
    engine._wait_ready = lambda timeout=1800.0: None
    engine._start_backend()
    assert "--ws-port" not in captured["args"]


def test_speechcpp_stream_backend_keeps_chunk_args(monkeypatch):
    captured = _capture_backend_start(monkeypatch, "speech.exe")
    engine = _bare_engine({
        "id": "gguf:speech.cpp:haas1.5:q8_0:stream", "display": "x",
        "bin_exe": "speech.exe", "model": "m", "diarize": "",
        "use_stream": True, "stream_chunk_ms": 160,
        "stream_right_context_ms": 640,
    })
    engine._streaming = True
    engine._wait_ready = lambda timeout=1800.0: None
    engine._start_backend()
    args = captured["args"]
    assert args[args.index("--chunk-size-ms") + 1] == "160"
    assert args[args.index("--right-context-ms") + 1] == "640"
    assert "--ws-port" not in args
