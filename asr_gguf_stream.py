"""Realtime WebSocket streaming sessions for the GGUF ASR backends.

Two server flavors share the OpenAI-style realtime protocol; each is a class:

  SpeechStreamSession   — speech.cpp: /v1/realtime on the HTTP port, a
                          ``session.update`` -> ``session.updated`` handshake,
                          24 kHz PCM, events tagged with an ``item_id``.
  CrispasrStreamSession — CrispASR: the vLLM Realtime API on ws-port + 1
                          (launched with ``--ws-port 0`` => HTTP port + 2),
                          the server announces ``session.created`` by itself
                          (no handshake request; ``session.update`` is ignored
                          and the language is fixed at server start), 16 kHz
                          PCM, events carry no ``item_id``. Backends without a
                          native realtime session (e.g. haas) use the
                          commit-only fallback: appends buffer and the
                          utterance is decoded on commit.

Audio reaches a session gated by the LiveTranslate VAD: the owner calls
``append()`` while the VAD says "speaking" and ``commit()`` when it goes
quiet, so each commit is a real utterance boundary and no periodic commit
cadence is needed. The backend server VAD stays off; the server settles each
committed utterance with a ``completed`` event.

The WebSocket lives on a private asyncio loop in its own thread; every public
method is safe to call from other threads. Callbacks are plain attributes
assigned by the owner (any may be None):

  on_delta(text)     full text of the current utterance; grows monotonically
  on_completed(text) settled transcript of the last committed utterance
  on_flush()         the utterance settled (the server confirmed the commit
                     with `completed`) or the link dropped; the owner should
                     reset its per-utterance state
"""

import asyncio
import base64
import collections
import json
import logging
import threading

import numpy as np

log = logging.getLogger("LiveTranslate.ASR.GGUF")

# speech.cpp's /v1/realtime only accepts 16-bit LE mono PCM at 24 kHz; the
# CrispASR vLLM Realtime endpoint is fixed at 16 kHz (both int16 LE mono).
_STREAM_RATE = 24000
_CRISPASR_STREAM_RATE = 16000
# CrispASR exposes the raw streaming WS on ws-port (whisper only) and the
# vLLM Realtime API on ws-port + 1. Launched with --ws-port 0, the realtime
# WS therefore lives on HTTP port + 2.
_CRISPASR_WS_PORT_OFFSET = 2
# Appends buffered while the session handshake is still in flight (~10 s at
# 25 ms capture chunks); the oldest chunk is dropped when it overflows.
_STREAM_MAX_PENDING = 400
# Safety net: if the server never confirms a commit with `completed`, settle
# the utterance anyway after this many seconds so state cannot leak.
_SETTLE_TIMEOUT_S = 5.0
# Safety net: if the handshake event never arrives after connect, close the
# socket and reconnect instead of buffering audio into the session forever.
_HANDSHAKE_TIMEOUT_S = 10.0


def _resample_to_rate(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Rational resample with a polyphase FIR when scipy is available."""
    if src_rate == dst_rate or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    from math import gcd

    g = gcd(int(src_rate), int(dst_rate))
    up, down = dst_rate // g, src_rate // g
    try:
        from scipy.signal import resample_poly

        return resample_poly(audio.astype(np.float64), up, down).astype(np.float32)
    except ImportError:
        n = max(1, int(round(len(audio) * dst_rate / src_rate)))
        return np.interp(
            np.linspace(0, len(audio) - 1, n),
            np.arange(len(audio)),
            audio.astype(np.float64),
        ).astype(np.float32)


def _to_stream_pcm(audio: np.ndarray, input_rate: int,
                   stream_rate: int = _STREAM_RATE) -> np.ndarray:
    """float32 [-1, 1] mono -> int16 PCM resampled to the endpoint's rate."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.reshape(-1)
    if x.size == 0:
        return x.astype("<i2")
    x = _resample_to_rate(x, input_rate, stream_rate)
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")


class BaseStreamSession:
    """Common realtime-WebSocket plumbing shared by the GGUF stream flavors.

    Subclasses pin the flavor's protocol (endpoint rate, port offset, which
    event readies the session) and override the small hooks marked below;
    everything else -- the thread/loop lifecycle, reconnect backoff, append
    buffering, the settle/flush state machine and event dispatch -- is shared.
    """

    # PCM rate the endpoint expects (int16 LE mono); pinned per flavor.
    stream_rate = _STREAM_RATE
    # Offset added to the HTTP port for the realtime endpoint (0 = same port).
    ws_port_offset = 0
    # Event name quoted in the handshake-timeout warning.
    handshake_event = "session.updated"
    # Events that transition the session to ready (handled by
    # _handle_ready_event). speech.cpp readies on session.updated; CrispASR
    # announces session.created and also tolerates a mid-stream session.updated.
    ready_events = ("session.updated",)

    def __init__(
        self,
        host: str,
        port: int,
        language: str | None = None,
        input_rate: int = 16000,
    ):
        self._url = f"ws://{host}:{port + self.ws_port_offset}/v1/realtime"
        self.language = language
        self._input_rate = int(input_rate)
        # PCM rate the endpoint expects (int16 LE mono).
        self._stream_rate = int(self.stream_rate)
        self.on_delta = None
        self.on_completed = None
        self.on_flush = None
        self._loop = None
        self._thread = None
        self._ws = None
        self._closed = False
        self._ready = False
        self._text = ""
        # Last full text handed to on_delta. The canonical `completed`
        # transcript is compared against it so undelivered trailing deltas
        # (suppressed while settling) can be recovered on confirmation.
        self._dispatched = ""
        # Language changed while the session was not ready: the session.update
        # is re-sent once it becomes ready, so the setting is never dropped.
        self._lang_dirty = False
        # Set by stop() (from the owner thread) via the loop; wakes the
        # reconnect backoff and unblocks a silent-socket session promptly.
        self._closed_event = None
        # Pending loop.call_later handles, by name ("handshake"/"settle").
        self._timers = {}
        # A commit was sent and we are waiting for the server's `completed`
        # confirmation; deltas in between belong to the settling utterance
        # and must not be dispatched.
        self._settling = False
        # A commit was requested while the session was not ready yet; it is
        # sent as soon as the buffered appends flush (never lost).
        self._commit_pending = False
        # speech.cpp tags every utterance event with an `item_id`, and it may
        # interleave the transcription of a committed (still settling)
        # utterance with a newer one. `_item` is the id currently tracked;
        # deltas/completed of any other id are stale or belong to another
        # utterance and must not be mixed into `_text`. (CrispASR sends no
        # item_id, so these guards are inert there.)
        self._item = None
        # Ids of recently settled utterances. Their late deltas/`completed`
        # (after a settle timeout or a new-utterance settle) are stale: a
        # `completed` replayed here would re-dispatch the whole old transcript
        # and duplicate subtitles in the owner.
        self._settled_items = collections.deque(maxlen=_STREAM_MAX_PENDING)
        # True while audio has been queued or sent since the last commit/clear.
        # Committing a clean buffer is a server-side error
        # (`input_audio_buffer_commit_empty`), so clean commits are skipped.
        self._dirty_buffer = False
        self._pending = collections.deque(maxlen=_STREAM_MAX_PENDING)
        self._reconnect_delay = 1.0
        # Set after a settle timeout (CrispASR only): its events carry no
        # item_id, so the timed-out turn's late `completed` (full transcript)
        # cannot be identified by id and must be absorbed instead of
        # re-dispatched. The server settles turns strictly in order, so the
        # next `completed` is that late one; consuming it keeps a newer
        # utterance from being settled by a straggler.
        self._stale_completed = False

    # --- lifecycle ---------------------------------------------------------

    def start(self):
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="gguf-stream"
        )
        self._thread.start()

    def stop(self):
        self._closed = True
        loop, ws, event = self._loop, self._ws, self._closed_event
        if loop is not None:
            # Wake a pending reconnect backoff immediately: without this the
            # thread could sit in asyncio.sleep(up to 8s) and keep probing a
            # backend that unload() is about to kill.
            if event is not None:
                try:
                    loop.call_soon_threadsafe(event.set)
                except RuntimeError:
                    pass
            if ws is not None:
                try:
                    asyncio.run_coroutine_threadsafe(ws.close(), loop)
                except RuntimeError:
                    pass
        # Let the session thread finish its close/reconnect-exit promptly so a
        # fast engine switch cannot leave it sending on a dying backend.
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        # An unsettled utterance cannot settle on a session that is being torn
        # down (reload_speech / engine unload mid-utterance): notify the owner
        # like a dropped link, so the stale pending/tail text cannot be glued
        # onto the next utterance's first sentence. (A dropped-link exit path
        # already flushes; this covers the intentional-close path, and the
        # two never double-fire because the exit path skips closed sessions.)
        if self._text or self._settling or self._commit_pending or self._pending:
            self._dispatch(self.on_flush)

    def set_language(self, language: str | None):
        # Record only; flavors that can push a language update override this.
        self.language = language

    def append(self, audio: np.ndarray):
        """Queue one VAD-gated capture chunk (float32 mono at ``input_rate``)."""
        if self._closed or audio is None or len(audio) == 0:
            return
        pcm = _to_stream_pcm(audio, self._input_rate, self._stream_rate)
        payload = base64.b64encode(pcm.tobytes()).decode("ascii")
        loop = self._loop
        if loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send_append(payload), loop)
        except RuntimeError:
            pass

    def commit(self):
        """Settle the current utterance (the LiveTranslate VAD went quiet).

        Buffered appends still in flight are ordered ahead of the commit on
        the session loop, so the server settles everything that was appended.
        """
        loop = self._loop
        if loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send_commit(), loop)
        except RuntimeError:
            pass

    def _run(self):
        try:
            import websockets  # noqa: F401  (lazy: only streaming needs it)
        except ImportError:
            log.error(
                "websockets is not installed; GGUF streaming is unavailable "
                "(pip install websockets)"
            )
            self._closed = True
            return
        self._loop = asyncio.new_event_loop()
        self._closed_event = asyncio.Event()
        try:
            self._loop.run_until_complete(self._main())
        finally:
            try:
                self._loop.close()
            except Exception:
                pass

    async def _main(self):
        import websockets

        while not self._closed:
            try:
                await self._connect_and_run(websockets)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if self._closed:
                    break
                log.warning(
                    f"GGUF stream session lost ({e}); "
                    f"reconnecting in {self._reconnect_delay:.1f}s"
                )
                await self._wait_or_closed(self._reconnect_delay)
                self._reconnect_delay = min(self._reconnect_delay * 2, 8.0)
            else:
                self._reconnect_delay = 1.0

    async def _wait_or_closed(self, delay: float):
        """Sleep between reconnects, but wake immediately if stop() is called."""
        event = self._closed_event
        if event is None:
            await asyncio.sleep(delay)
            return
        sleep_task = asyncio.ensure_future(asyncio.sleep(delay))
        closed_task = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait(
                {sleep_task, closed_task}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for task in (sleep_task, closed_task):
                if not task.done():
                    task.cancel()

    async def _connect_and_run(self, websockets):
        async with websockets.connect(self._url, max_size=2**24) as ws:
            self._ws = ws
            # stop() may have landed while connect() was in flight (ws was not
            # yet visible to it): close immediately instead of streaming on a
            # dying backend, and never block in `async for` on a silent server.
            if self._closed:
                self._ws = None
                return
            self._ready = False
            self._text = ""
            self._dispatched = ""
            self._settling = False
            self._commit_pending = False
            self._item = None
            self._settled_items.clear()
            self._dirty_buffer = False
            self._stale_completed = False
            log.info(f"GGUF stream session connected to {self._url}")
            await self._on_connected()
            self._arm_timer("handshake", _HANDSHAKE_TIMEOUT_S, self._handshake_timeout)
            async for msg in ws:
                if self._closed:
                    break
                # One malformed frame must not tear down a healthy session.
                try:
                    ev = json.loads(msg)
                except Exception:
                    log.debug("GGUF stream: ignoring non-JSON frame")
                    continue
                try:
                    await self._handle_event(ev)
                except Exception:
                    log.error("GGUF stream event handling failed", exc_info=True)
        self._ws = None
        self._ready = False
        self._settling = False
        # Unsettled audio will not settle on this connection; drop the pending
        # commit (a fresh connection starts with an empty buffer) and let the
        # owner flush what it already has.
        self._commit_pending = False
        self._cancel_timer("settle")
        self._cancel_timer("handshake")
        if not self._closed:
            self._dispatch(self.on_flush)

    async def _on_connected(self):
        """Hook run right after the socket connects, before the handshake
        timer arms. speech.cpp sends its session.update here; CrispASR
        announces session.created by itself and sends nothing."""
        return

    # --- protocol ----------------------------------------------------------

    async def _send_append(self, payload: str):
        self._dirty_buffer = True
        if self._settling:
            # A new utterance began while the previous one was still settling.
            # If its `completed` confirmation never arrived, settle now so the
            # old text cannot leak into the new utterance.
            self._settle()
        if not self._ready:
            self._pending.append(payload)  # deque drops the oldest on overflow
            return
        ws = self._ws
        if ws is None:
            return
        try:
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append", "audio": payload,
            }))
        except Exception:
            log.debug("GGUF stream append failed; connection is gone")

    async def _send_commit(self):
        ws = self._ws
        if ws is None or not self._ready:
            # Handshake still in flight: remember the intent so the commit is
            # sent right after the buffered appends flush (never lost).
            self._commit_pending = True
            return
        if not self._dirty_buffer:
            # Nothing was appended since the last commit: committing a clean
            # buffer is a server-side error (`input_audio_buffer_commit_empty`
            # -> warning spam, no state change), so there is nothing to do.
            log.debug("GGUF stream: commit skipped, buffer is clean")
            return
        try:
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        except Exception:
            return
        self._dirty_buffer = False
        # The accumulated text is kept until the server confirms with
        # `completed`: trailing deltas of the settling utterance may still
        # arrive after the commit, and re-dispatching them would duplicate
        # text the owner already settled.
        self._settling = True
        self._arm_timer("settle", _SETTLE_TIMEOUT_S, self._settle_timeout)

    def _arm_timer(self, name: str, delay: float, callback):
        """Schedule a one-shot callback on the session loop (by name)."""
        self._cancel_timer(name)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._timers[name] = loop.call_later(delay, callback)

    def _cancel_timer(self, name: str):
        timer = self._timers.pop(name, None)
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _handshake_timeout(self):
        if self._ready:
            return
        log.warning(
            f"GGUF stream: no '{self.handshake_event}' after connect; "
            "closing the socket and reconnecting"
        )
        ws = self._ws
        if ws is not None:
            asyncio.ensure_future(ws.close())

    def _settle_timeout(self):
        if not self._settling:
            return
        log.warning(
            "GGUF stream: no 'completed' confirmation after commit; "
            "settling the utterance anyway"
        )
        self._settle()
        self._on_settle_timeout()

    def _on_settle_timeout(self):
        """Hook run after a settle timeout; the CrispASR flavor marks the
        next `completed` stale there."""
        return

    def _settle(self, item_id=None):
        """Close the current utterance: drop its text and notify the owner.

        The utterance's `item_id` is remembered so its late events (a delayed
        `completed`, trailing deltas) are recognised as stale and ignored.
        """
        item_id = item_id or self._item
        if item_id is not None:
            self._settled_items.append(item_id)
        self._settling = False
        self._cancel_timer("settle")
        self._item = None
        self._text = ""
        self._dispatched = ""
        self._dispatch(self.on_flush)

    async def _flush_pending(self):
        ws = self._ws
        if ws is None:
            return
        sent_any = False
        while self._pending:
            payload = self._pending.popleft()
            try:
                await ws.send(json.dumps({
                    "type": "input_audio_buffer.append", "audio": payload,
                }))
                sent_any = True
            except Exception:
                break
        if sent_any:
            self._dirty_buffer = True
        # A commit requested during the handshake goes out now, after the
        # appends it belongs to (keeps appends/commit ordering intact).
        if self._commit_pending:
            self._commit_pending = False
            await self._send_commit()

    async def _handle_event(self, ev: dict):
        ty = ev.get("type", "")
        if ty in self.ready_events:
            await self._handle_ready_event(ev)
        elif ty == "conversation.item.input_audio_transcription.delta":
            item_id = ev.get("item_id")
            if self._stale_item(item_id):
                # Late delta of a settled utterance, or of an older utterance
                # interleaved with the current one: mixing it into `_text`
                # would corrupt the current utterance's transcript.
                log.debug("GGUF stream: dropping stale delta (item %s)", item_id)
                return
            if item_id is not None and self._item is None:
                self._item = item_id
            delta = ev.get("delta") or ""
            if delta:
                self._text += delta
                # Deltas that arrive while an utterance is settling belong to
                # it; dispatching them would re-emit already-settled text.
                # They are recovered from the canonical `completed` transcript.
                if not self._settling:
                    self._dispatched = self._text
                    self._dispatch(self.on_delta, self._text)
        elif ty == "input_audio_buffer.committed":
            # The commit was accepted. Bind its `item_id` when no utterance is
            # tracked yet, so this utterance's deltas/`completed` can be told
            # apart from stragglers of an older one.
            item_id = ev.get("item_id")
            if (
                item_id is not None
                and self._item is None
                and item_id not in self._settled_items
            ):
                self._item = item_id
        elif ty == "conversation.item.input_audio_transcription.failed":
            item_id = ev.get("item_id")
            if self._stale_item(item_id):
                return
            log.warning("GGUF stream: utterance failed to transcribe; settling")
            # Settle so the per-utterance state cannot leak into the next one.
            self._settle(item_id)
        elif ty == "conversation.item.input_audio_transcription.completed":
            if self._absorb_completed():
                return
            item_id = ev.get("item_id")
            if item_id is not None and item_id in self._settled_items:
                # Late confirmation of an already-settled utterance (settle
                # timeout or a new-utterance settle): re-dispatching its
                # transcript would duplicate the subtitle and prematurely
                # settle whatever new utterance is accumulating.
                log.debug("GGUF stream: ignoring stale completed (item %s)", item_id)
                return
            if item_id is not None and self._item is not None and item_id != self._item:
                # Completed for an utterance older than the tracked one. The
                # server settles utterances in commit order, so this is a
                # straggler whose text was already dispatched or settled.
                log.debug("GGUF stream: ignoring completed of older utterance")
                return
            transcript = ev.get("transcript") or ""
            # The transcript is canonical: trailing deltas suppressed while
            # settling may carry text the owner never saw. Re-dispatch the
            # full cumulative text when it extends what was dispatched last;
            # the owner dedupes on its own settled prefix, so this recovers
            # the undelivered tail without duplicating anything.
            if transcript:
                if not self._dispatched or transcript.startswith(self._dispatched):
                    self._dispatched = transcript
                    self._dispatch(self.on_delta, transcript)
                else:
                    log.debug(
                        "GGUF stream: completed transcript diverges from "
                        "dispatched deltas; keeping the dispatched text"
                    )
            self._dispatch(self.on_completed, transcript)
            self._settle(item_id)
        elif ty == "error":
            code = ev.get("code") or ""
            if not code and isinstance(ev.get("error"), dict):
                code = ev["error"].get("code") or ""
            message = ev.get("message") or json.dumps(ev, ensure_ascii=False)[:200]
            log.warning(f"GGUF stream error {code}: {message}")
            if code == "input_audio_buffer_full":
                await self._recover_full_buffer()

    async def _handle_ready_event(self, ev):
        """Transition to ready on a handshake event. Subclasses pin the flavor
        (which event readies, and any flavor-specific extra step)."""
        self._ready = True
        self._cancel_timer("handshake")
        await self._flush_pending()

    def _absorb_completed(self):
        """True when a `completed` event should be swallowed instead of
        dispatched. The CrispASR flavor absorbs the late confirmation of a
        turn the settle timeout already closed."""
        return False

    async def _recover_full_buffer(self):
        """The server rejected appends: settle and clear what it still holds."""
        ws = self._ws
        if ws is None:
            return
        try:
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            await ws.send(json.dumps({"type": "input_audio_buffer.clear"}))
        except Exception:
            return
        self._dirty_buffer = False
        # The buffer was force-cleared; settle immediately rather than wait
        # for a `completed` that may never describe the cleared audio.
        self._settle()

    def _stale_item(self, item_id) -> bool:
        """True when an event's `item_id` belongs to no current utterance.

        Covers (a) utterances already settled — their late events must not
        re-enter the stream — and (b) utterances older than the one tracked
        in `_item` (the server may interleave the transcription of a still
        settling utterance with a newer one).
        """
        if item_id is None:
            return False
        if item_id in self._settled_items:
            return True
        return self._item is not None and item_id != self._item

    def _dispatch(self, callback, *args):
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            log.error("GGUF stream callback failed", exc_info=True)


class SpeechStreamSession(BaseStreamSession):
    """speech.cpp realtime session: session.update handshake, 24 kHz, item_id
    events, language pushed via session.update."""

    stream_rate = _STREAM_RATE
    ws_port_offset = 0
    handshake_event = "session.updated"
    ready_events = ("session.updated",)

    def set_language(self, language: str | None):
        self.language = language
        self._lang_dirty = True
        loop, ws = self._loop, self._ws
        if loop is None or ws is None or not self._ready:
            # Not ready yet: the update is re-sent when `session.updated`
            # arrives (and the connect-time update reads self.language), so
            # a language set during the handshake is never silently dropped.
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send_session_update(), loop)
        except RuntimeError:
            pass

    async def _on_connected(self):
        await self._send_session_update()

    async def _handle_ready_event(self, ev):
        self._ready = True
        self._cancel_timer("handshake")
        if self._lang_dirty:
            # The language changed while the handshake was in flight, so
            # the connect-time session.update carried the old value.
            await self._send_session_update()
        await self._flush_pending()

    async def _send_session_update(self):
        ws = self._ws
        if ws is None:
            return
        input_cfg = {
            "format": {"type": "audio/pcm", "rate": self._stream_rate},
            "turn_detection": None,
        }
        if self.language:
            input_cfg["transcription"] = {"language": self.language}
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {"input": input_cfg},
            },
        }))
        self._lang_dirty = False


class CrispasrStreamSession(BaseStreamSession):
    """CrispASR vLLM Realtime session: server-announced session.created, no
    handshake request, 16 kHz, no item_id, language fixed at server start."""

    stream_rate = _CRISPASR_STREAM_RATE
    ws_port_offset = _CRISPASR_WS_PORT_OFFSET
    handshake_event = "session.created"
    ready_events = ("session.created", "session.updated")

    def _on_settle_timeout(self):
        # The timed-out turn's late `completed` will still arrive; the
        # completed handler absorbs it (no item_id to mark it stale).
        self._stale_completed = True

    async def _handle_ready_event(self, ev):
        self._ready = True
        self._cancel_timer("handshake")
        if ev.get("type") == "session.created" and not ev.get(
            "partial_transcription", True
        ):
            # No native realtime session (e.g. haas): the server buffers
            # the appends and decodes the utterance on commit, so no
            # pre-commit deltas arrive.
            log.info(
                "GGUF stream: commit-only contract; the transcript "
                "arrives on commit (no pre-commit deltas)"
            )
        await self._flush_pending()

    def _absorb_completed(self):
        if self._stale_completed:
            # Late confirmation of a turn the settle timeout already
            # closed: re-dispatching its transcript would duplicate the
            # subtitle. Consume it; the server settles turns in order.
            self._stale_completed = False
            log.debug("GGUF stream: absorbing late completed after settle timeout")
            return True
        return False
