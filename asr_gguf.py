import io
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
import wave
import zipfile
from pathlib import Path, PurePosixPath

import httpx
import numpy as np

from asr_gguf_stream import (
    CrispasrStreamSession,
    SpeechStreamSession,
    _CRISPASR_WS_PORT_OFFSET,
)

log = logging.getLogger("LiveTranslate.ASR.GGUF")

_BIN_ROOT = Path(__file__).resolve().parent

# Per-backend binaries / release sources (referenced by GGUF_MODELS below).
_CRISPASR_BIN_FOLDER     = _BIN_ROOT / "crispasr"
_CRISPASR_BIN_EXE        = "crispasr.exe"
_CRISPASR_GITHUB_API     = "https://api.github.com/repos/CrispStrobe/CrispASR/releases/latest"
_CRISPASR_GITHUB_PATTERN = "crispasr-windows-x86_64-vulkan.zip"
_SPEECHCPP_BIN_FOLDER     = _BIN_ROOT / "speech.cpp"
_SPEECHCPP_BIN_EXE        = "speech.exe"
_SPEECHCPP_GITHUB_API     = "https://api.github.com/repos/nyosegawa/speech.cpp/releases/latest"
_SPEECHCPP_GITHUB_PATTERN = "-windows-x64-vulkan.zip"

# The backend binds an OS-assigned free port on 127.0.0.1 (no fixed port: a
# stale backend or another instance squatting a fixed port would silently
# serve the wrong model while the health probe still answered 200).
_BACKEND_HOST = "127.0.0.1"

# Written only after a backend install has fully extracted. A missing marker
# means a previous download/extract was interrupted, so the binaries cannot
# be trusted even if the exe itself exists.
_COMPLETION_MARKER = ".gguf-backend-complete"


def _pick_free_port(host: str = _BACKEND_HOST) -> int:
    """Bind port 0 to get an OS-assigned free port for the backend server."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


# Fork: selectable GGUF models. Each entry pins the backend binary
# (crispasr.exe / speech.exe), the backend variant (crispasr only), the model
# argument passed to the server and the diarization model. "id" is what gets
# stored in user_settings.json (asr_engine); "display" is what the engine
# list shows. The per-backend download fields are shared via the presets
# below; `backend` is the crispasr --backend variant (None for speech.cpp),
# `diarize` names the diarization model ("" disables it; crispasr accepts
# foxnose / pyannote / sortformer / ..., speech.cpp nemotron-3-diarization).
_CRISPASR_PRESET = {
    "bin_folder": _CRISPASR_BIN_FOLDER,
    "bin_exe": _CRISPASR_BIN_EXE,
    "github_api": _CRISPASR_GITHUB_API,
    "github_pattern": _CRISPASR_GITHUB_PATTERN,
}
_SPEECHCPP_PRESET = {
    "bin_folder": _SPEECHCPP_BIN_FOLDER,
    "bin_exe": _SPEECHCPP_BIN_EXE,
    "github_api": _SPEECHCPP_GITHUB_API,
    "github_pattern": _SPEECHCPP_GITHUB_PATTERN,
}


def _gguf_model(id_: str, preset: dict, model: str, backend=None, **extra) -> dict:
    entry = dict(preset)
    # "display" is what the engine list shows: the id without the "gguf:" prefix.
    entry.update({
        "id": id_,
        "display": id_.removeprefix("gguf:"),
        "backend": backend,
        "model": model,
        "diarize": "",
    })
    entry.update(extra)
    return entry


GGUF_MODELS = [
    _gguf_model(
        "gguf:crispasr:cohere2:q6_k", _CRISPASR_PRESET,
        model="cstr/cohere-transcribe-2.0-GGUF:cohere-transcribe-2-q6_k.gguf",
        backend="cohere_v2",
    ),
    _gguf_model(
        "gguf:crispasr:haas1.0:q8_0", _CRISPASR_PRESET,
        model="cstr/Haas-ja-v1.0-GGUF:haas-ja-v1.0-q8_0.gguf",
        backend="haas",
    ),
    _gguf_model(
        "gguf:speech.cpp:cohere2:q6_k", _SPEECHCPP_PRESET,
        model="cohere-transcribe-2.0:q6_k",
    ),
    _gguf_model("gguf:speech.cpp:haas1.0:q8_0", _SPEECHCPP_PRESET, model="haas-ja-v1.0:q8_0"),
    _gguf_model("gguf:speech.cpp:klab:q8_0", _SPEECHCPP_PRESET, model="klab-asr-v1.0:q8_0"),
    _gguf_model("gguf:speech.cpp:haas1.5:q8_0", _SPEECHCPP_PRESET, model="haas-ja-v1.5:q8_0"),
    # Speech.cpp streams this model over its realtime WebSocket. The audio
    # is gated by the LiveTranslate VAD: chunks are appended while it says
    # "speaking" and the utterance is committed on the pause. The backend
    # server VAD (turn_detection) stays off.
    _gguf_model(
        "gguf:speech.cpp:haas1.5:q8_0:stream", _SPEECHCPP_PRESET,
        model="haas-ja-v1.5:q8_0",
        use_stream=True,
        stream_chunk_ms=160,
        stream_right_context_ms=640,
    ),
]


def is_gguf_engine(engine: str | None) -> bool:
    """True for the legacy plain "gguf" id and any GGUF model selection."""
    return engine == "gguf" or str(engine or "").startswith("gguf:")


def gguf_engine_options() -> list:
    """(engine-id, display-name) pairs for the ASR engine selection list."""
    return [(m["id"], m["display"]) for m in GGUF_MODELS]


def gguf_model_entry(model_id: str | None) -> dict:
    """Look up a GGUF model entry; unknown/legacy ids fall back to the first."""
    if model_id and model_id != "gguf":
        for m in GGUF_MODELS:
            if m["id"] == model_id:
                return m
    return GGUF_MODELS[0]


def resolve_streaming(entry: dict) -> bool:
    """True when the model entry runs in streaming (realtime WebSocket) mode.

    Streaming is a per-model capability: only entries that declare
    ``"use_stream": True`` stream (speech.cpp haas-ja-v1.5, crispasr
    haas-ja-v1.0); everything else uses buffered transcription.
    """
    return bool(entry.get("use_stream", False))


def _ensure_gguf_bin(
    entry: dict,
    force_dl: bool = False,
    progress=None,
) -> Path:
    """Make sure the model entry's backend binaries exist.

    ``progress`` is an optional callable invoked with dicts describing the
    current stage, so UI callers can show live progress instead of freezing:

        {"phase": "resolve"}                     -- fetching release info
        {"phase": "download", "done": n, "total": N}   -- bytes downloaded
        {"phase": "extract", "done": n, "total": N}    -- files extracted
    """
    bin_folder = entry["bin_folder"]
    bin_exe = entry["bin_exe"]
    exe = bin_folder / bin_exe
    marker = bin_folder / _COMPLETION_MARKER
    # Gate on the completion marker, not just the exe: an interrupted
    # download/extract can leave the exe present but the install broken
    # (missing DLLs/models). Such an install is re-fetched once; the marker
    # is only written after every member has been published.
    if exe.exists() and marker.exists() and not force_dl:
        return exe

    def _report(info: dict):
        if progress is None:
            return
        try:
            progress(info)
        except Exception:
            log.debug("GGUF progress callback failed", exc_info=True)

    bin_folder.mkdir(parents=True, exist_ok=True)
    log.info(f"GGUF: downloading latest release into {bin_folder}")

    tmp_dir = None
    try:
        from model_manager import apply_cache_env

        apply_cache_env()
        import urllib.request

        tmp_dir = tempfile.mkdtemp(prefix="gguf-bin-dl-")
        zip_path = Path(tmp_dir) / "release.zip"

        # Fetch the release asset URL (skips the JSON body).
        _report({"phase": "resolve"})
        req = urllib.request.Request(
            entry["github_api"], headers={"Accept": "application/vnd.github+json"}
        )
        download_url = None
        asset_size = None
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for asset in data.get("assets", []):
                if entry["github_pattern"] in asset["browser_download_url"]:
                    download_url = asset["browser_download_url"]
                    asset_size = asset.get("size")
                    break
        if not download_url:
            raise FileNotFoundError(
                f"Release asset '{entry['github_pattern']}' not found in latest release"
            )

        # Chunked copy so download progress can be reported.
        with urllib.request.urlopen(download_url, timeout=600) as src:
            total = src.headers.get("Content-Length")
            total = int(total) if total and total.isdigit() else asset_size
            with open(zip_path, "wb") as dst:
                done = 0
                while True:
                    chunk = src.read(256 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
                    done += len(chunk)
                    _report({"phase": "download", "done": done, "total": total})

        exe_parent = exe.parent
        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError(f"Unsupported archive format: {zip_path.suffix}")

        # Extract into a staging directory first; files are published into
        # place only after the whole archive has been extracted. An
        # interrupted extract therefore leaves no completion marker and the
        # install is re-fetched, never trusted.
        staging = bin_folder / ".gguf-staging"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                names = zf.namelist()
                exe_name = next(
                    (name for name in names if PurePosixPath(name).name.lower() == bin_exe),
                    None,
                )
                if exe_name is None:
                    raise FileNotFoundError(f"{bin_exe} was not found in the ZIP file")
                folder = PurePosixPath(exe_name).parent
                # Select files and subfolders inside that folder, excluding the
                # folder itself. Keep the original name so directory entries
                # (trailing "/") survive PurePosixPath normalization. A ZIP
                # with the exe at its root (folder == ".") has no parents to
                # match, so every root-level entry is selected instead.
                if folder == PurePosixPath("."):
                    members = [
                        (name, PurePosixPath(name))
                        for name in names
                        if PurePosixPath(name).parts
                    ]
                else:
                    members = [
                        (name, PurePosixPath(name))
                        for name in names
                        if folder in PurePosixPath(name).parents
                        and PurePosixPath(name).relative_to(folder).parts
                    ]
                total_files = len(members)
                extracted = 0
                for name, member in members:
                    # Keep only the path relative to the folder containing the exe.
                    relative = member.relative_to(folder)
                    # Prevent paths in the ZIP from escaping the staging directory.
                    target = (staging / Path(*relative.parts)).resolve()
                    if not target.is_relative_to(staging.resolve()):
                        raise ValueError(f"Unsafe path in ZIP: {name}")
                    if name.endswith("/"):
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        # Stream the member instead of loading it whole into
                        # RAM (Vulkan release DLLs can be hundreds of MB).
                        with zf.open(name) as source, target.open("wb") as output:
                            shutil.copyfileobj(source, output)
                    extracted += 1
                    _report({"phase": "extract", "done": extracted, "total": total_files})

            # Publish: move every staged file into its final location, then
            # write the completion marker. Anything before the marker means
            # the install is incomplete and will be re-fetched.
            for name, member in members:
                if name.endswith("/"):
                    continue
                relative = member.relative_to(folder)
                target = exe_parent / Path(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging / Path(*relative.parts), target)
            marker.write_text("", encoding="utf-8")
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        log.info(f"Extracted to {exe}")
        return exe
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class GGUFEngine:
    def __init__(
        self,
        timeout=15.0,
        model_id: str | None = None,
        sample_rate: int = 16000,
    ):
        self._entry = gguf_model_entry(model_id)
        log.info(f"GGUF model: {self._entry['display']} ({self._entry['model']})")
        # The capture pipeline's sample rate; the WAV container and the
        # streaming session must both be told the real rate, not a hardcoded
        # 16 kHz, or audio at any other rate gets wrong speed/pitch.
        self._sample_rate = int(sample_rate) or 16000
        # An OS-assigned free port: a fixed port can be squatted by a stale
        # backend or another instance, and the health probe would then answer
        # 200 against the wrong server.
        self._port = _pick_free_port()
        base = f"http://{_BACKEND_HOST}:{self._port}"
        self._url = base + "/v1/audio/transcriptions"
        self._health_url = base + "/health"
        # trust_env=False bypasses the system / HTTP(S)_PROXY: the URL points
        # straight at a localhost backend, and routing localhost through a proxy
        # returns a non-JSON error page instead of connecting.
        self._timeout = timeout
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=5.0), trust_env=False
        )
        self.language = None
        self._proc = None
        self.stream_session = None
        self._streaming = resolve_streaming(self._entry)
        # Realtime-stream callbacks registered by the owner; re-applied to
        # every stream session the engine starts, including after reload_speech().
        self._stream_callbacks = (None, None, None)
        # True while reload_speech() is tearing the backend down and rebuilding
        # it: buffered requests must not hammer a dead server meanwhile.
        self._reloading = False
        try:
            self._start_backend()
        except Exception:
            # A failed start must not leak the HTTP client or the child process.
            self._cleanup_failed_start()
            raise
        if self._streaming:
            try:
                self._start_stream_session()
            except Exception:
                # A stream session that fails to start (WS handshake error,
                # port+2 squatted, ...) must not leak the backend process:
                # tear the whole start down cleanly before re-raising.
                self._stop_stream_session_quietly()
                self._cleanup_failed_start()
                raise

    def _stop_stream_session_quietly(self):
        """Stop and detach the stream session, ignoring shutdown errors.

        Used on failure paths where the session may be half-started (its
        ``start()`` raised after construction), so ``stop()`` must never
        mask the original error.
        """
        session = self.stream_session
        self.stream_session = None
        if session is not None:
            try:
                session.stop()
            except Exception:
                log.debug("GGUF stream session stop failed", exc_info=True)

    def _cleanup_failed_start(self):
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            self._client.close()
        except Exception:
            pass

    def _start_backend(self):
        entry = self._entry
        exe = _ensure_gguf_bin(entry)
        env = os.environ.copy()
        log.info(f"Starting backend: {exe}")
        if entry["bin_exe"] == "speech.exe":
            serve_args = [
                str(exe),
                "serve",
                str(entry["model"]),
                "--host",
                _BACKEND_HOST,
                "--port",
                str(self._port),
            ]
            if entry["diarize"]:
                serve_args += ["silero-vad", str(entry["diarize"])]
                log.info(f"Speaker diarization: {entry['diarize']}.")
            if self._streaming:
                chunk_ms = entry.get("stream_chunk_ms", 160)
                ctx_ms = entry.get("stream_right_context_ms", 640)
                serve_args += [
                    "--chunk-size-ms", str(chunk_ms),
                    "--right-context-ms", str(ctx_ms),
                ]
                log.info(
                    f"Streaming mode: chunk_size_ms={chunk_ms}, "
                    f"right_context_ms={ctx_ms}"
                )
        elif entry["bin_exe"] == "crispasr.exe":
            serve_args = [
                str(exe),
                "--server",
                "--backend",
                str(entry["backend"]),
                "-hfr",
                str(entry["model"]),
                "--host",
                _BACKEND_HOST,
                "--port",
                str(self._port),
            ]
            if entry["diarize"]:
                serve_args += ["--diarize",
                               "--diarize-method", str(entry["diarize"]),
                               "--diarize-embedder", "auto",
                               "--sherpa-segment-model", "auto"]
                log.info(f"Speaker diarization: {entry['diarize']}.")
            if self._streaming:
                # --ws-port 0: raw streaming WS on port+1 (unused, whisper
                # only), vLLM Realtime API (/v1/realtime) on port+2. The
                # stream language is fixed at server start; a later
                # set_language() cannot change it.
                serve_args += ["--ws-port", "0"]
                if self.language:
                    serve_args += ["--language", self.language]
                log.info(
                    f"Streaming mode: vLLM Realtime WebSocket at port "
                    f"{self._port + _CRISPASR_WS_PORT_OFFSET}"
                )
        else:
            raise RuntimeError(f"Unsupported bin_exe: {entry['bin_exe']}")
        self._proc = subprocess.Popen(
            serve_args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        self._wait_ready()

    def _wait_ready(self, timeout=1800.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise ConnectionError(
                    "GGUF backend exited during startup "
                    f"(code={self._proc.returncode})"
                )
            try:
                r = self._client.get(self._health_url, timeout=2.0)
            except Exception:
                r = None
            if r is not None and r.status_code == 200:
                # Ownership check: a 200 must come from *our* process. If the
                # child already exited (e.g. it failed to bind and a stale
                # server answered), do not claim readiness.
                if self._proc.poll() is None:
                    log.info("GGUF backend is ready")
                    return
                raise ConnectionError(
                    "GGUF backend exited during startup "
                    f"(code={self._proc.returncode})"
                )
            # Sleep on every non-ready iteration (error or non-200): a server
            # answering 503 while loading the model must not turn this into a
            # tight request loop for up to the full timeout.
            time.sleep(1.0)
        raise ConnectionError(
            f"GGUF backend did not become ready at {self._health_url} within "
            f"{timeout:g}s"
        )

    # --- ASRClient-compatible shim ----------------------------------------
    # The pipeline drives the active ASR backend through the ASRClient interface
    # (a worker-process proxy). This engine runs in-process like RemoteASREngine,
    # so it presents the same surface to slot into _switch_asr_engine.

    @property
    def status(self) -> str:
        # A dead backend process must not report "ready": callers gate on
        # this before dispatching audio.
        if self._reloading:
            return "loading"
        if self._proc is not None and self._proc.poll() is None:
            return "ready"
        return "error"

    @property
    def pid(self):
        # pid=None makes the memory monitor and worker-recycle logic skip it.
        return None

    def shutdown(self):
        self.unload()

    def terminate(self):
        self.unload()

    def set_input_padding(self, pad_seconds):
        pass

    def set_stream_callbacks(self, on_delta=None, on_completed=None, on_flush=None):
        """Register the realtime-stream callbacks on the engine.

        They are re-applied to every stream session the engine starts,
        including the fresh one created by reload_speech(), so the owner only
        ever registers them once.
        """
        self._stream_callbacks = (on_delta, on_completed, on_flush)
        self._apply_stream_callbacks()

    def _apply_stream_callbacks(self):
        session = self.stream_session
        if session is None:
            return
        on_delta, on_completed, on_flush = self._stream_callbacks
        session.on_delta = on_delta
        session.on_completed = on_completed
        session.on_flush = on_flush

    def _start_stream_session(self):
        try:
            import websockets  # noqa: F401
        except ImportError:
            # Without the WebSocket library the stream could never deliver a
            # single frame; keep stream_session None so the capture loop falls
            # back to buffered VAD-segment transcription instead of silently
            # producing nothing.
            log.error(
                "websockets is not installed; GGUF streaming is unavailable, "
                "falling back to buffered transcription (pip install websockets)"
            )
            return
        # The protocol flavor follows the backend binary: CrispASR serves the
        # vLLM Realtime API on ws-port + 1 (--ws-port 0 => HTTP port + 2) at
        # a fixed 16 kHz; speech.cpp serves it on the HTTP port at 24 kHz.
        session_cls = (
            CrispasrStreamSession
            if self._entry["bin_exe"] == "crispasr.exe"
            else SpeechStreamSession
        )
        self.stream_session = session_cls(
            host=_BACKEND_HOST,
            port=self._port,
            language=self.language,
            input_rate=self._sample_rate,  # the capture pipeline's real rate
        )
        self.stream_session.start()
        # Re-attach the owner's callbacks: a fresh session (initial start or
        # after reload_speech) would otherwise stream into nobody.
        self._apply_stream_callbacks()
        log.info(
            "GGUF streaming session started (realtime WebSocket; "
            "LiveTranslate VAD gates the audio, backend server VAD off)"
        )

    def set_language(self, language: str):
        old = self.language
        self.language = language if language != "auto" else None
        log.info(f"GGUF ASR language: {old} -> {self.language}")
        if self.stream_session is None:
            return
        if self._streaming and self._entry["bin_exe"] == "crispasr.exe":
            # CrispASR fixes the stream language at server start (--language);
            # the buffered path still honours the new language per request.
            log.info(
                "GGUF stream language is fixed at backend start (crispasr); "
                "it applies on the next restart"
            )
            return
        self.stream_session.set_language(self.language)

    def to_device(self, device: str):
        # The backend handles device management.
        log.info(f"GGUF ASR ignores device change (backend-side): {device}")
        return True

    def unload(self):
        if self.stream_session is not None:
            self.stream_session.stop()
            self.stream_session = None
        if self._proc is not None and self._proc.poll() is None:
            try:
                log.info("Stopping GGUF backend")
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                    # Always reap: an unreaped child can keep holding the port
                    # while the next server starts, and the health probe would
                    # then answer against the dying process.
                    self._proc.wait(timeout=5)
                except Exception:
                    pass
        self._proc = None
        self._client.close()
        log.info("GGUF backend connection closed")

    def reload_speech(self, progress=None):
        """Force-redownload and restart the backend (update flow).

        ``progress`` is forwarded to :func:`_ensure_gguf_bin` for live
        download progress reporting (see its docstring).

        Runs on the caller's thread (the control panel's download worker) while
        the capture loop is live: ``_reloading`` keeps buffered transcribe()
        calls from hammering the torn-down backend, and the fresh stream
        session re-uses the callbacks registered via set_stream_callbacks().

        Failure handling: any error leaves the engine in a defined stopped
        state (proc=None, closed client) so the owner's status/recycle logic
        sees "error" instead of a zombie backend or a half-dead client. A
        failed stream-session start after a successful backend start is not
        fatal: the engine keeps running in buffered mode.
        """
        self._reloading = True
        try:
            self.unload()
            log.info("GGUF: force re-download binaries for update")
            try:
                _ensure_gguf_bin(self._entry, force_dl=True, progress=progress)
            except Exception as e:
                # A failed download (offline, GitHub unreachable) must not
                # brick the engine: the binaries already on disk are still
                # valid, so restart with them instead of leaving the engine
                # dead (proc=None, closed client) with nothing to recycle it.
                log.warning(
                    f"GGUF: force re-download failed ({e}); "
                    "restarting with the existing binaries"
                )
                # If the binaries on disk are unusable too, this raises; the
                # outer handler below leaves the engine in a stopped state.
                _ensure_gguf_bin(self._entry)
            self._port = _pick_free_port()
            base = f"http://{_BACKEND_HOST}:{self._port}"
            self._url = base + "/v1/audio/transcriptions"
            self._health_url = base + "/health"
            self._client = httpx.Client(
                timeout=httpx.Timeout(self._timeout, connect=5.0), trust_env=False
            )
            try:
                self._start_backend()
            except Exception:
                # Reap the dead/failed child and close the half-built HTTP
                # client; otherwise reload leaves a zombie process holding
                # the GPU/port and a leaked connection behind.
                self._cleanup_failed_start()
                raise
            if self._streaming:
                try:
                    self._start_stream_session()
                except Exception as e:
                    # The backend itself started fine; degrade to buffered
                    # transcription instead of killing the freshly rebuilt
                    # engine over a stream-session problem.
                    log.error(
                        f"GGUF stream session failed to start after reload "
                        f"({e}); falling back to buffered transcription"
                    )
                    self._stop_stream_session_quietly()
        finally:
            self._reloading = False

    def transcribe(
        self, audio: np.ndarray, word_timestamps: bool = False, **kwargs
    ) -> dict | None:
        """Send audio to the backend and return transcription."""
        if self._reloading:
            # The backend is being torn down and rebuilt; dropping the
            # segment is correct (it cannot be transcribed) and avoids error
            # spam against a dead server during the reload window.
            log.debug("GGUF backend is reloading; dropping buffered segment")
            return None
        if self._proc is None:
            # The backend is dead (failed start or failed reload): fail fast
            # instead of posting to a closed HTTP client for every segment.
            log.debug("GGUF backend is not running; dropping buffered segment")
            return None
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # float32 [-1, 1] -> int16 PCM; the WAV header must carry the real
        # capture rate, not a hardcoded 16 kHz.
        rate = int(kwargs.get("sample_rate") or self._sample_rate)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
        payload = {"file": ("audio.wav", _encode_pcm_wav(pcm, rate), "audio/wav")}

        if self.language and self.language != "auto":
            payload["language"] = self.language

        # Use diarized_json when diarization is enabled so per-speaker turns are
        # returned; fall back to plain json otherwise. `chunking_strategy` is
        # required by the backend whenever `response_format=diarized_json`.
        entry = self._entry
        if entry["bin_exe"] not in ("speech.exe", "crispasr.exe"):
            raise RuntimeError(f"Unsupported bin_exe: {entry['bin_exe']}")
        if not entry["diarize"]:
            payload["response_format"] = "json"
        elif entry["bin_exe"] == "speech.exe":
            payload.update(response_format="diarized_json", chunking_strategy="auto")
        else:  # crispasr.exe
            payload.update(
                response_format="diarized_json",
                diarize="true",
                diarize_method=str(entry["diarize"]),
                diarize_embedder="auto",
            )

        try:
            r = self._client.post(self._url, files=payload)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            log.error(f"GGUF ASR request failed: {e}")
            return None

        turns = data.get("segments")
        if turns:
            # `segments` is a list of per-speaker turns, each with a dominant
            # `speaker` label (A, B, ...) and its `text`. Concatenate them into a
            # single transcript, prefixing each turn with its speaker label.
            parts = []
            labels = []
            for turn in turns:
                t = (turn.get("text") or "").strip()
                if t:
                    speaker = turn.get("speaker", "") or ""
                    if speaker:
                        parts.append(f"[{speaker}] {t}")
                        labels.append(speaker)
                    else:
                        parts.append(t)
            text = " ".join(p for p in parts if p).strip()
            if not text:
                return None
            log.debug(f"GGUF ASR diarized -> {labels}")
            # When the backend returns only diarized segments without a
            # top-level language, keep the language the client was asked to use.
            detected_lang = self.language or "auto"
        else:
            text = (data.get("text") or "").strip()
            if not text:
                return None
            detected_lang = (
                data.get("language") or data.get("detected_language") or self.language or "auto"
            )
        log.debug(f"GGUF ASR -> {text[:60]} ({detected_lang})")
        return {
            "text": self.limit_repeated_substrings(text),
            "language": detected_lang,
            "language_name": detected_lang,
        }

    def limit_repeated_substrings(self, text: str, trigger_len: int = 128,
                                  substr_cap_len: int = 32) -> str:
        """Temporarily dedupe cohere_v2"""
        if len(text) < trigger_len:
            return text
        entry = self._entry
        if entry["bin_exe"] == "crispasr.exe" and entry["backend"] != "cohere_v2":
            return text
        if entry["bin_exe"] == "speech.exe" and "cohere-transcribe-2.0" not in entry["model"]:
            return text
        result = []
        i = 0
        n = len(text)
        while i < n:
            for size in range(1, min((n - i) // 3 + 1,substr_cap_len)):
                unit = text[i:i + size]
                # Need at least 3 consecutive copies to reduce anything.
                if text.startswith(unit, i + size) and text.startswith(unit, i + 2 * size):
                    count = 3
                    while text.startswith(unit, i + count * size):
                        count += 1
                    result.append(unit * 2)
                    i += count * size
                    break
            else:
                result.append(text[i])
                i += 1
        return "".join(result)

def _encode_pcm_wav(pcm: np.ndarray, rate: int = 16000) -> bytes:
    """Encode int16 PCM to a minimal WAV container in memory."""
    n_channels = 1
    sampwidth = 2
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(n_channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()
