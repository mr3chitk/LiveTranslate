"""LiveTranslate entry point: loopback capture -> VAD -> ASR worker -> LLM translation -> overlay."""

import atexit
import sys
import signal
import logging
import threading
import queue
import gc
from concurrent.futures import ThreadPoolExecutor
import yaml
import time
import numpy as np
from pathlib import Path
from datetime import datetime

from model_manager import (
    DEFAULT_ASR_ENGINE,
    DEFAULT_FUNASR_MODEL,
    DEFAULT_SHERPA_MODEL,
    apply_cache_env,
    asr_cache_model,
    engine_available,
    funasr_display_name,
    funasr_supports_padding,
    get_missing_models,
    is_asr_cached,
    sherpa_display_name,
    suggest_fallback_asr_engine,
    ASR_DISPLAY_NAMES,
    local_faster_whisper_display_name,
    migrate_to_sherpa,
    ASR_MIGRATION_VERSION,
    normalize_asr_engine_selection,
    normalize_funasr_model_key,
    normalize_sherpa_model_key,
    resolve_custom_whisper_model,
)

# Set cache env BEFORE importing torch so TORCH_HOME is respected
apply_cache_env()
import asr_runtime

asr_runtime.activate()

import os

# torch must be imported before Qt to avoid DLL conflicts on Windows.
# A torch-free install skips it and runs the sherpa-onnx engine.
try:
    import torch  # noqa: F401
except ImportError:
    torch = None

import openai

from audio_capture import AudioCapture
from vad_processor import VADProcessor
from asr_client import ASRClient, ASRWorkerError, ASRWorkerExited, ASRWorkerTimeout
import local_mt
from translator import (
    migrate_deepseek_models,
    Translator,
    RepetitionError,
    ThinkingBudgetError,
    format_translate_error,
)
from transcript_writer import TranscriptWriter

from PySide6.QtWidgets import QApplication, QSystemTrayIcon, QDialog
from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal, Slot

from app_icon import create_app_icon

from local_agreement import HypothesisBuffer, detokenize, prefix_token_count, tokenize
from subtitle_overlay import SubtitleOverlay
from subtitle_window import DEFAULT_SUBTITLE_WIN_SETTINGS, TENTATIVE_SENTENCE_ID, SubtitleWindow, _merge_settings
from tray_menu import TrayIcon
import web_subtitles
from log_window import LogWindow, RedactFilter
from control_panel import (
    ControlPanel,
    SETTINGS_FILE,
    _load_saved_settings,
    _save_settings,
)
from dialogs import (
    SetupWizardDialog,
    ModelDownloadDialog,
    _ModelLoadDialog,
)
from i18n import t, set_lang
import ui_kit
from paths import bundle_dir, logs_dir, transcripts_dir

_NO_PENDING = object()

# Streaming ASR (speech.cpp realtime WebSocket): terminators that mark the end
# of a settled sentence in the current utterance, and a length guard so an
# unterminated tail is still translated before the VAD commit flush.
_STREAM_SENTENCE_ENDS = ("。", ".", "！", "!", "？", "?", "、", "，", ",", "；", ";")
_STREAM_FORCE_CHARS = 100

_EXPECTED_TRANSLATE_ERRORS = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.AuthenticationError,
    openai.APIStatusError,
    TimeoutError,
    ConnectionError,
)


def setup_logging():
    log_dir = logs_dir()
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"livetrans_{datetime.now():%Y%m%d_%H%M%S}.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler.setFormatter(fmt)
    handlers = [file_handler]
    if sys.stdout is not None:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(fmt)
        handlers.append(console_handler)
    for handler in handlers:
        handler.addFilter(RedactFilter())

    logging.basicConfig(level=logging.DEBUG, handlers=handlers)

    for noisy in (
        "httpcore",
        "httpx",
        "openai",
        "filelock",
        "huggingface_hub",
        "funasr",
        "modelscope",
        "onnxruntime",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.info(f"Log file: {log_file}")

    # FunASR/ModelScope spam the root logger; suppress after our own init log
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("LiveTranslate").setLevel(logging.DEBUG)

    _logger = logging.getLogger("LiveTranslate")

    def _excepthook(exc_type, exc_value, exc_tb):
        _logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook

    def _thread_excepthook(args):
        _logger.critical(
            f"Uncaught exception in thread {args.thread}",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    threading.excepthook = _thread_excepthook

    return _logger


log = logging.getLogger("LiveTranslate")


def load_config():
    config_path = bundle_dir() / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


FINAL_COMMA_SPLIT_CHARS = 150


_ASR_SETTING_KEYS = (
    "asr_engine",
    "asr_device",
    "whisper_model_size",
    "funasr_model",
    "sherpa_model",
    "remote_asr_url",
    "hub",
)


def _is_noise_segment(seg_seconds: float, text: str) -> bool:
    if seg_seconds >= 2.0 and sum(1 for c in text if c.isalnum()) <= 3:
        log.debug(f"Noise filter: {seg_seconds:.1f}s segment produced only '{text}', skipping")
        return True
    return False


class _MemoryWarningRelay(QObject):
    """Delivers the memory warning on the GUI thread; it fires from the ASR thread."""

    fired = Signal(float)

    def __init__(self, callback):
        super().__init__()
        self._callback = callback
        self.fired.connect(self._deliver)

    @Slot(float)
    def _deliver(self, rss_mb):
        self._callback(rss_mb)


class LiveTranslateApp:
    @property
    def _audio_rate(self) -> int:
        """Capture pipeline sample rate.

        Every sample-count <-> seconds conversion must use this, not a
        hardcoded 16 kHz: AudioCapture resamples to config audio.sample_rate,
        so durations/trim math would be wrong at any other rate.
        """
        try:
            return int(self._config["audio"]["sample_rate"]) or 16000
        except (AttributeError, KeyError, TypeError, ValueError):
            return 16000

    def __init__(self, config):
        self._config = config
        self._running = False
        self._paused = False
        self._asr_ready = False

        self._audio = AudioCapture(
            device=config["audio"].get("device"),
            sample_rate=config["audio"]["sample_rate"],
            chunk_duration=config["audio"]["chunk_duration"],
        )
        self._vad = VADProcessor(
            sample_rate=config["audio"]["sample_rate"],
            threshold=config["asr"]["vad_threshold"],
            min_speech_duration=config["asr"]["min_speech_duration"],
            max_speech_duration=config["asr"]["max_speech_duration"],
            chunk_duration=config["audio"]["chunk_duration"],
        )
        self._asr_type = None
        self._asr = None
        self._asr_signature = None
        self._asr_request = None
        self._asr_switching = False
        self._asr_config = None
        self._asr_error_count = 0
        self._asr_device = config["asr"]["device"]
        self._whisper_model_size = config["asr"]["model_size"]
        self._funasr_model_key = normalize_funasr_model_key(
            config["asr"].get("funasr_model", DEFAULT_FUNASR_MODEL)
        )
        self._asr_lock = threading.RLock()
        self._vad_lock = threading.Lock()
        # Qt-thread setting changes are applied by the ASR thread before its next
        # transcribe so the UI never blocks on a busy worker pipe. Padding is keyed by
        # engine type because one save updates funasr and whisper padding together.
        self._asr_pending_lock = threading.Lock()
        self._asr_pending_language = _NO_PENDING
        self._asr_pending_padding = {}
        # Bumped on every (de)activation so a slow background restart can tell a newer
        # engine switch superseded it.
        self._asr_restart_state = None
        self._asr_restart_count = 0
        self._asr_restart_max = 3
        self._asr_generation = 0
        self._asr_recycling = False
        # Recycle the worker once its RSS grows this far past the post-load baseline,
        # bounding native-side leaks in the long-lived worker process.
        self._asr_worker_baseline_mb = None
        self._asr_recycle_delta_mb = 2048
        self._target_language = config["translation"]["target_language"]
        # ASR can emit during the nested Qt startup loop. No implicit provider.
        self._translator = None
        self._model_lock = threading.Lock()
        self._overlay = None
        self._local_server = local_mt.LocalServer()
        self._model_gen = 0
        self._active_local = None
        self._stable_subtitles = False
        self._subwin = None
        self._obs = web_subtitles.SubtitleServer()
        self._panel = None
        self._capture_thread = None
        self._asr_thread = None
        self._asr_queue = queue.Queue(maxsize=16)
        self._tl_executor = ThreadPoolExecutor(max_workers=8)

        self._transcript = TranscriptWriter(transcripts_dir())

        import psutil
        self._mem_proc = psutil.Process(os.getpid())
        self._worker_proc = None
        self._mem_baseline_mb = self._mem_proc.memory_info().rss / 1024 / 1024
        self._mem_last_mb = self._mem_baseline_mb
        self._mem_asr_call_count = 0
        self._mem_periodic_timer = None
        # Warn once when main + ASR worker RSS exceeds this; native caches in the
        # worker are not reclaimable by Python GC.
        self._mem_threshold_mb = 4096
        self._mem_warned = False
        self._mem_warning_callback = None

        self._asr_count = 0
        self._translate_count = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._input_price = 0.0
        self._output_price = 0.0
        self._msg_id = 0

        self._incremental_enabled = False
        self._interim_interval = 2.0
        self._asr_stabilization = "agreement"
        self._reset_interim_state()

    def set_overlay(self, overlay: SubtitleOverlay):
        self._overlay = overlay

    def set_subtitle_window(self, subwin: SubtitleWindow):
        self._subwin = subwin

    def _publish_obs(self, event: dict):
        server = getattr(self, "_obs", None)
        if server is None or not getattr(server, "running", False):
            return
        try:
            server.publish(event)
        except Exception:
            log.debug("OBS publish failed", exc_info=True)

    def clear_subtitles(self):
        if self._subwin:
            self._subwin.clear()
        self._publish_obs({"type": "clear"})

    def apply_obs_settings(self, settings):
        settings = dict(settings or {})
        enabled = bool(settings.get("obs_enabled"))
        try:
            port = int(settings.get("obs_port") or web_subtitles.DEFAULT_PORT)
        except (TypeError, ValueError):
            port = web_subtitles.DEFAULT_PORT
        port = max(1, min(65535, port))
        host = "0.0.0.0" if settings.get("obs_lan") else "127.0.0.1"
        server = self._obs
        if not enabled:
            server.stop()
        else:
            restart = (not server.running) or server.host != host or server.port != port
            if restart and not server.start(host, port):
                log.warning(
                    f"OBS browser source did not start ({server.status}) on {host}:{port}"
                )
        server.set_style(_merge_settings(DEFAULT_SUBTITLE_WIN_SETTINGS, settings))
        self._report_obs_status()

    def _report_obs_status(self):
        panel = self._panel
        if panel is None:
            return
        server = self._obs
        panel.set_obs_status(server.status, server.url, server.port)

    def _shutdown_obs(self):
        server = getattr(self, "_obs", None)
        if server is None:
            return
        try:
            server.stop()
        except Exception:
            log.debug("OBS stop failed", exc_info=True)

    def set_panel(self, panel: ControlPanel):
        self._panel = panel
        panel._app = self
        panel.settings_changed.connect(self._on_settings_changed)
        panel.model_changed.connect(self._on_model_changed)
        panel.models_list_changed.connect(self._on_models_list_changed)

    def _on_models_list_changed(self, models: list, active_idx: int):
        if self._overlay:
            self._overlay.set_models(models, active_idx)

    def _on_settings_changed(self, settings):
        with self._vad_lock:
            self._vad.update_settings(settings)
        if "subtitle_stability" in settings:
            self._stable_subtitles = settings["subtitle_stability"] == "stable"
        if "style" in settings and self._overlay:
            self._overlay.apply_style(settings["style"])
        if "asr_language" in settings:
            self._set_asr_language(settings["asr_language"])
        if "sensevoice_pad_seconds" in settings:
            self._set_asr_padding("funasr", settings["sensevoice_pad_seconds"])
        if "whisper_pad_seconds" in settings:
            self._set_asr_padding("whisper", settings["whisper_pad_seconds"])
        asr_request = tuple(settings.get(key) for key in _ASR_SETTING_KEYS)
        if any(key in settings for key in _ASR_SETTING_KEYS) and asr_request != self._asr_request:
            self._asr_request = asr_request
            self._switch_asr_engine(
                settings.get(
                    "asr_engine",
                    self._asr_type or self._config["asr"].get("asr_engine", DEFAULT_ASR_ENGINE),
                )
            )
        if "audio_device" in settings:
            old_device = self._audio._device_name
            self._audio.set_device(settings["audio_device"])
            if old_device != settings.get("audio_device"):
                with self._vad_lock:
                    self._vad.flush()
                    self._vad._reset()
                if self._overlay:
                    self._overlay.update_monitor(0.0, 0.0)
        if "mic_device" in settings:
            self._audio.set_mic_device(settings["mic_device"])
        if "incremental_asr" in settings:
            self._incremental_enabled = settings["incremental_asr"]
        if "interim_interval" in settings:
            self._interim_interval = settings["interim_interval"]
        if "asr_stabilization" in settings:
            mode = settings.get("asr_stabilization") or "agreement"
            if mode != self._asr_stabilization:
                self._asr_stabilization = mode
                self._agreement = HypothesisBuffer()
                self._prompt_context = ""
                self._clear_tentative_display()
        if "target_language" in settings:
            self._target_language = settings["target_language"]
            if self._overlay:
                self._overlay.set_target_language(self._target_language)
        if "timeout" in settings and (translator := self._translator):
            translator.set_timeout(settings["timeout"])
        if any(k.startswith("transcript_") or k == "auto_save_transcript" for k in settings):
            self._transcript.configure(settings)

    def _mark_asr_unavailable(self, reason: str, client=None):
        with self._asr_lock:
            current = client or self._asr
            if client is not None and self._asr is not client:
                return
            self._asr_ready = False
            self._asr = None
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_restart_state = None
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
        if current is not None:
            try:
                current.shutdown()
            except Exception:
                try:
                    current.terminate()
                except Exception:
                    pass
        log.warning(f"ASR worker unavailable: {reason}")
        if self._overlay:
            self._overlay.update_asr_device("ASR unavailable")

    def _shutdown_asr_worker(self):
        with self._asr_lock:
            client = self._asr
            self._asr = None
            self._asr_ready = False
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_restart_state = None
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
        if client is not None:
            log.info(f"Shutting down ASR worker: pid={client.pid}")
            client.shutdown()

    def _set_asr_language(self, language: str):
        with self._asr_pending_lock:
            self._asr_pending_language = language

    def _set_asr_padding(self, engine_type: str, pad_seconds):
        with self._asr_pending_lock:
            self._asr_pending_padding[engine_type] = pad_seconds

    def _apply_pending_asr_settings(self, client, asr_type, funasr_key):
        """Apply deferred language/padding on the ASR thread, just before a transcribe.
        A pending value is cleared only once delivered; worker-death exceptions
        propagate with the pending intact so the restarted worker re-applies it. The
        applied value is written back into the restart config so an auto-restart or
        recycle does not revert a runtime override to the engine-switch-time value."""
        with self._asr_pending_lock:
            language = self._asr_pending_language
            pad_seconds = self._asr_pending_padding.get(asr_type, _NO_PENDING)
        if language is not _NO_PENDING:
            try:
                client.set_language(language)
            except ASRWorkerError as exc:
                log.warning(f"ASR language update failed: {exc}")
            self._update_restart_config(language=language)
            self._clear_pending_language(language)
        if pad_seconds is not _NO_PENDING:
            if not (asr_type == "funasr" and not funasr_supports_padding(funasr_key)):
                try:
                    client.set_input_padding(pad_seconds)
                except ASRWorkerError as exc:
                    log.warning(f"ASR padding update failed: {exc}")
                self._update_restart_config(pad_seconds=pad_seconds)
            self._clear_pending_padding(asr_type, pad_seconds)

    def _clear_pending_language(self, language):
        with self._asr_pending_lock:
            if self._asr_pending_language is language:
                self._asr_pending_language = _NO_PENDING

    def _clear_pending_padding(self, asr_type, pad_seconds):
        with self._asr_pending_lock:
            if self._asr_pending_padding.get(asr_type) == pad_seconds:
                del self._asr_pending_padding[asr_type]

    def _update_restart_config(self, **kwargs):
        with self._asr_lock:
            if self._asr_restart_state and self._asr_restart_state.get("config"):
                self._asr_restart_state["config"].update(kwargs)

    def _load_engine_client(self, config: dict):
        """Build the ASR backend for a worker config. Local engines run in an isolated
        worker subprocess (ASRClient); remote-whisper is a thin in-process HTTP client
        that needs no subprocess isolation (no native deps, no GPU model to load)."""
        if config.get("engine_type") == "remote-whisper":
            from asr_remote import RemoteASREngine

            url = config.get("remote_asr_url") or "http://127.0.0.1:8765"
            engine = RemoteASREngine(server_url=url)
            language = config.get("language")
            if language:
                engine.set_language(language)
            return engine
        if str(config.get("engine_type") or "").startswith("gguf"):
            from asr_gguf import GGUFEngine

            # engine_type carries the selected GGUF model id (or legacy "gguf")
            engine = GGUFEngine(
                model_id=config.get("engine_type"),
                sample_rate=config.get("sample_rate", 16000),
            )
            language = config.get("language")
            if language:
                engine.set_language(language)
            self._attach_stream_callbacks(engine)
            return engine
        return self._load_asr_client(config)

    def _attach_stream_callbacks(self, engine):
        """Route realtime-stream events into the ASR queue (single-threaded state).

        Registered on the engine (not just the current session) so the
        callbacks survive reload_speech(), which starts a fresh stream session.
        """
        engine.set_stream_callbacks(
            on_delta=self._stream_on_delta,
            on_completed=self._stream_on_completed,
            on_flush=self._stream_on_flush,
        )

    def _stream_on_delta(self, text):
        self._enqueue_asr("stream_delta", text)

    def _stream_on_completed(self, text):
        self._enqueue_asr("stream_completed", text)

    def _stream_on_flush(self):
        self._enqueue_asr("stream_flush", None)

    def _stream_lang(self):
        lang = getattr(self._asr, "language", None) if self._asr is not None else None
        return lang or "auto"

    def _load_asr_client(self, worker_config: dict) -> ASRClient:
        # Bounds how long a hung worker can stall the realtime path before it is
        # killed and restarted; VAD segments are short, so 60s is generous.
        client = ASRClient(worker_config, request_timeout=60.0)
        try:
            client.start()
            client.ready_info = client.wait_ready() or {}
            return client
        except Exception:
            client.shutdown()
            raise

    def _on_target_language_changed(self, lang: str):
        self._target_language = lang
        log.info(f"Target language: {lang}")
        translator = self._translator
        if translator:
            translator.set_target_language(lang)
        if self._panel:
            self._panel.set_target_language(lang)

    def _on_model_changed(self, model_config: dict):
        local_id = model_config.get("local")
        with self._model_lock:
            old, self._translator = self._translator, None
            self._model_gen += 1
            gen = self._model_gen
            self._active_local = local_id
            if old is not None:
                old.close()
            if not local_id:
                self._local_server.stop()
                self._apply_model(model_config)
                return
        if self._overlay:
            self._overlay.notify(t("local_mt_starting"), model_config.get("name", local_id), True)

        def work():
            try:
                self._local_server.start(local_id)
                cfg = dict(model_config, api_base=self._local_server.base_url)
                with self._model_lock:
                    if gen != self._model_gen:
                        if not self._active_local:
                            self._local_server.stop()
                        return
                    self._apply_model(cfg)
            except Exception as e:
                if gen != self._model_gen:
                    return
                log.error(f"Local model failed to start: {e}")
                if self._overlay:
                    self._overlay.notify(t("local_mt_failed"), str(e)[-300:], False)
                return
            if self._overlay:
                self._overlay.notify(t("local_mt_ready"), model_config.get("name", local_id), True)

        threading.Thread(target=work, daemon=True).start()

    def _apply_model(self, model_config: dict):
        log.info(
            f"Switching translator: {model_config['name']} ({model_config['model']})"
        )
        panel = self._panel.get_settings() if self._panel else {}
        prompt = panel.get("system_prompt") or self._config["translation"].get("system_prompt")
        old = self._translator
        self._translator = Translator.from_model(
            model_config,
            target_language=self._target_language,
            system_prompt=prompt,
            timeout=panel.get("timeout", 10),
            max_tokens=self._config["translation"]["max_tokens"],
            temperature=self._config["translation"]["temperature"],
            context_turns=self._config["translation"].get("context_window", 0),
        )
        if old is not None:
            old.close()
        self._input_price = model_config.get("input_price", 0)
        self._output_price = model_config.get("output_price", 0)

    def _restore_asr_engine_after_failed_download(
        self, requested_engine: str, settings: dict, hub: str, cache_model_key
    ):
        previous = self._asr_type
        if previous:
            funasr_model = self._funasr_model_key if previous == "funasr" else None
            self._write_asr_engine_setting(previous, funasr_model)
            log.info(f"Restored ASR engine setting to {previous}")
            return
        whisper_model = settings.get("whisper_model_size", cache_model_key)
        funasr_model = settings.get("funasr_model", self._funasr_model_key)
        patch = suggest_fallback_asr_engine(
            requested_engine,
            hub=hub,
            whisper_model=whisper_model,
            funasr_model=funasr_model,
        )
        if not patch:
            log.info("No cached ASR engine to fall back to")
            return
        self._write_asr_engine_setting(patch["asr_engine"], patch.get("funasr_model"))
        log.info(f"Falling back to cached ASR engine {patch['asr_engine']}")

    def _write_asr_engine_setting(self, engine: str, funasr_model: str | None = None):
        if self._panel is not None:
            self._panel.set_asr_engine(engine, funasr_model)

    def _switch_asr_engine(self, engine_type: str):
        if self._asr_switching:
            # A switch is waiting in a nested event loop; retry once it returns.
            QTimer.singleShot(300, lambda: self._switch_asr_engine(
                (self._panel.get_settings() if self._panel else {}).get("asr_engine", engine_type)
            ))
            return
        self._asr_switching = True
        try:
            self._switch_asr_engine_now(engine_type)
        finally:
            self._asr_switching = False

    def _switch_asr_engine_now(self, engine_type: str):
        settings = self._panel.get_settings() if self._panel else {}
        engine_type, funasr_model = normalize_asr_engine_selection(
            engine_type, settings.get("funasr_model", self._funasr_model_key)
        )
        device = settings.get("asr_device", self._asr_device)
        hub = "ms"
        download_proxy = "system"
        if self._panel:
            hub = settings.get("hub", "ms")
            download_proxy = settings.get("download_proxy", "system")

        model_size = self._config["asr"]["model_size"]
        if self._panel:
            model_size = settings.get("whisper_model_size", model_size)
        model_path = None
        cache_model_key = model_size
        if engine_type == "whisper":
            model_path = resolve_custom_whisper_model(model_size)
            if model_path:
                cache_model_key = model_path
        elif engine_type == "funasr":
            cache_model_key = funasr_model
        elif engine_type == "sherpa":
            cache_model_key = normalize_sherpa_model_key(
                settings.get(
                    "sherpa_model",
                    self._config["asr"].get("sherpa_model", DEFAULT_SHERPA_MODEL),
                )
            )

        remote_asr_url = settings.get(
            "remote_asr_url",
            self._config["asr"].get("remote_asr_url", "http://127.0.0.1:8765"),
        )

        compute = self._config["asr"]["compute_type"]
        if engine_type == "whisper":
            signature_model = cache_model_key
        elif engine_type == "funasr":
            signature_model = funasr_model
        elif engine_type == "sherpa":
            signature_model = cache_model_key
        elif engine_type == "remote-whisper":
            # URL is part of the identity so editing it triggers a reconnect.
            signature_model = remote_asr_url
        else:
            signature_model = engine_type
        signature = (engine_type, signature_model, device, hub, compute)

        with self._asr_lock:
            current_asr = self._asr
            current_ready = (
                self._asr_ready
                and current_asr is not None
                and current_asr.status == "ready"
            )
            if current_ready and self._asr_signature == signature:
                return
            if not current_ready:
                self._asr_ready = False

        log.info(f"Switching ASR worker: {self._asr_type} -> {engine_type}")
        self._reset_interim_state()
        with self._vad_lock:
            self._vad.flush()
            self._vad._reset()

        cached = is_asr_cached(engine_type, cache_model_key, hub)
        display_name = ASR_DISPLAY_NAMES.get(engine_type, engine_type)
        if engine_type == "whisper":
            display_model = (
                local_faster_whisper_display_name(model_size)
                if model_path
                else model_size
            ) or Path(model_size).name
            display_name = f"Whisper {display_model}"
        elif engine_type == "funasr":
            display_name = funasr_display_name(funasr_model)
        elif engine_type == "sherpa":
            display_name = sherpa_display_name(cache_model_key)

        parent = (
            self._panel if self._panel and self._panel.isVisible() else self._overlay
        )

        worker_config = {
            "engine_type": engine_type,
            "funasr_model": funasr_model,
            "sherpa_model": cache_model_key
            if engine_type == "sherpa"
            else settings.get("sherpa_model", DEFAULT_SHERPA_MODEL),
            "model_size": cache_model_key,
            "device": device,
            "compute_type": compute,
            "hub": hub,
            "language": settings.get(
                "asr_language", self._config["asr"].get("language", "auto")
            ),
            "pad_seconds": (
                settings.get(
                    "sensevoice_pad_seconds",
                    self._config["asr"].get("sensevoice_pad_seconds", 0.5),
                )
                if engine_type == "funasr"
                else settings.get(
                    "whisper_pad_seconds",
                    self._config["asr"].get("whisper_pad_seconds", 0.5),
                )
                if engine_type == "whisper"
                else None
            ),
            "display_name": display_name,
            "remote_asr_url": remote_asr_url,
            # The capture pipeline's real sample rate: in-process engines
            # (GGUF) encode WAV/streams with it instead of assuming 16 kHz.
            "sample_rate": self._config["audio"]["sample_rate"],
        }
        target_state = {
            "type": engine_type,
            "signature": signature,
            "device": device,
            "funasr_model_key": funasr_model
            if engine_type == "funasr"
            else self._funasr_model_key,
            "whisper_model_size": model_size
            if engine_type == "whisper"
            else self._whisper_model_size,
            "config": worker_config,
            "display_name": display_name,
            "device_label": (
                remote_asr_url
                if engine_type == "remote-whisper"
                # GGUF backends run on Vulkan regardless of the selected device.
                else "gpu" if str(engine_type or "").startswith("gguf")
                else device
            ),
        }

        if not cached:
            missing = get_missing_models(engine_type, cache_model_key, hub)
            missing = [m for m in missing if m["type"] != "silero-vad"]
            if missing:
                dlg = ModelDownloadDialog(
                    missing, hub=hub, proxy=download_proxy, parent=parent
                )
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    log.info(f"Download cancelled/failed: {engine_type}")
                    self._restore_asr_engine_after_failed_download(
                        engine_type, settings, hub, cache_model_key
                    )
                    with self._asr_lock:
                        self._asr_ready = (
                            self._asr is not None and self._asr.status == "ready"
                        )
                    return

        with self._asr_lock:
            old_asr = self._asr
            old_config = dict(self._asr_config) if self._asr_config else None
            old_state = {
                "type": self._asr_type,
                "signature": self._asr_signature,
                "device": self._asr_device,
                "funasr_model_key": self._funasr_model_key,
                "whisper_model_size": self._whisper_model_size,
                "config": old_config,
                "display_name": (old_config or {}).get("display_name"),
                "device_label": (
                    (old_config or {}).get("remote_asr_url")
                    if self._asr_type == "remote-whisper"
                    else "gpu" if str(self._asr_type or "").startswith("gguf")
                    else self._asr_device
                ),
            }
            self._asr = None
            self._asr_ready = False
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_restart_state = None
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1

        loading_text = t("loading_model").format(name=display_name)
        # The first load at startup waits silently; later switches block input with a dialog.
        quiet = old_asr is None and not (self._panel and self._panel.isVisible())
        if quiet:
            dlg = QEventLoop()
            if self._overlay:
                self._overlay.update_asr_device(loading_text.splitlines()[0])
        else:
            dlg = _ModelLoadDialog(loading_text, parent=parent)

        new_asr = [None]
        restored_asr = [None]
        load_error = [None]
        restore_error = [None]

        def _load():
            if old_asr is not None:
                log.info(f"Stopping old ASR worker before switch: pid={old_asr.pid}")
                old_asr.shutdown()
                self._release_memory_caches()
            try:
                new_asr[0] = self._load_engine_client(worker_config)
            except Exception as e:
                load_error[0] = str(e)
                # A remote server that is down is user-actionable, not a bug.
                expected = isinstance(e, ConnectionError)
                log.error(
                    f"Failed to load ASR worker: {e}", exc_info=not expected
                )
                if old_config:
                    try:
                        log.info("Restoring previous ASR worker after switch failure")
                        restored_asr[0] = self._load_engine_client(old_config)
                    except Exception as restore_exc:
                        restore_error[0] = str(restore_exc)
                        log.error(
                            f"Failed to restore previous ASR worker: {restore_exc}",
                            exc_info=True,
                        )

        thread = threading.Thread(target=_load, daemon=True)
        thread.start()

        poll_timer = QTimer()

        def _check():
            if not thread.is_alive():
                poll_timer.stop()
                dlg.quit() if quiet else dlg.accept()

        poll_timer.setInterval(100)
        poll_timer.timeout.connect(_check)
        poll_timer.start()

        dlg.exec()
        poll_timer.stop()

        def _activate_asr(client, state):
            with self._asr_lock:
                self._asr = client
                self._asr_type = state["type"]
                self._asr_signature = state["signature"]
                self._asr_device = state["device"]
                self._asr_config = dict(state["config"]) if state["config"] else None
                self._funasr_model_key = state["funasr_model_key"]
                self._whisper_model_size = state["whisper_model_size"]
                self._asr_ready = True
                self._asr_error_count = 0
                self._asr_restart_state = dict(state)
                self._asr_restart_count = 0
                self._asr_worker_baseline_mb = None
                self._asr_generation += 1

        if new_asr[0] is not None:
            actual = (getattr(new_asr[0], "ready_info", None) or {}).get("device")
            if actual and actual != device:
                target_state["device"] = actual
                target_state["device_label"] = actual
            _activate_asr(new_asr[0], target_state)
            if self._overlay:
                self._overlay.update_asr_device(
                    f"{display_name} [{target_state['device_label']}]"
                )
            log.info(f"ASR worker ready: {engine_type} on {target_state['device']}")
            return

        if restored_asr[0] is not None:
            _activate_asr(restored_asr[0], old_state)
            restored_name = old_state.get("display_name") or old_state.get("type")
            if self._overlay:
                self._overlay.update_asr_device(
                    f"{restored_name} [{old_state.get('device_label', old_state['device'])}]"
                )
            ui_kit.message(
                parent,
                t("error_title"),
                t("error_load_asr").format(
                    error=(
                        f"{load_error[0] or 'unknown error'}\n"
                        f"{t('asr_restore_succeeded')}"
                    )
                ),
                t("btn_ok"),
            )
            log.info(
                f"Previous ASR worker restored: "
                f"{old_state.get('type')} on {old_state.get('device')}"
            )
            return

        error = load_error[0] or "unknown error"
        if restore_error[0]:
            error = (
                f"{error}\n"
                f"{t('asr_restore_failed').format(error=restore_error[0])}"
            )
        ui_kit.message(parent, t("error_title"), t("error_load_asr").format(error=error), t("btn_ok"))

        if self._overlay:
            self._overlay.update_asr_device("ASR unavailable")

    def _worker_rss_mb(self, pid: int) -> float:
        proc = self._worker_proc
        if proc is None or proc.pid != pid:
            import psutil

            proc = psutil.Process(pid)
            self._worker_proc = proc
        return proc.memory_info().rss / 1024 / 1024

    def _mem_snapshot(self) -> dict:
        rss_mb = self._mem_proc.memory_info().rss / 1024 / 1024
        worker_rss_mb = 0.0
        client = self._asr
        if client is not None and client.pid is not None:
            try:
                worker_rss_mb = self._worker_rss_mb(client.pid)
            except Exception:
                worker_rss_mb = 0.0
        gpu_alloc_mb = 0.0
        gpu_reserved_mb = 0.0
        try:
            if torch.cuda.is_available():
                gpu_alloc_mb = torch.cuda.memory_allocated() / 1024 / 1024
                gpu_reserved_mb = torch.cuda.memory_reserved() / 1024 / 1024
        except Exception:
            pass
        msgs = len(self._overlay._messages) if self._overlay else 0
        vad_buf = len(self._vad._speech_buffer)
        return {
            "rss": rss_mb,
            "worker_rss": worker_rss_mb,
            "total_rss": rss_mb + worker_rss_mb,
            "gpu_alloc": gpu_alloc_mb,
            "gpu_reserved": gpu_reserved_mb,
            "msgs": msgs,
            "vad_buf": vad_buf,
        }

    def _log_mem_after_asr(self, kind: str, audio_seconds: float, asr_ms: float):
        self._mem_asr_call_count += 1
        snap = self._mem_snapshot()
        delta = snap["rss"] - self._mem_last_mb
        total_delta = snap["rss"] - self._mem_baseline_mb
        self._mem_last_mb = snap["rss"]
        log.debug(
            f"MEM[asr#{self._mem_asr_call_count}:{kind}] RSS={snap['rss']:.1f}MB "
            f"(Δ{delta:+.2f} since last, {total_delta:+.1f} since start) "
            f"worker_rss={snap['worker_rss']:.0f}MB "
            f"GPU(main alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"audio={audio_seconds:.1f}s asr={asr_ms:.0f}ms "
            f"outputs={self._asr_count} msgs={snap['msgs']} vad_buf={snap['vad_buf']}"
        )
        self._check_memory_threshold(snap["total_rss"])

    def _release_memory_caches(self):
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _run_asr(self, audio: np.ndarray, kind: str, **kwargs):
        audio_seconds = len(audio) / self._audio_rate
        asr_start = time.perf_counter()
        # Transcribe outside _asr_lock so a hung worker cannot freeze the Qt thread;
        # ASRClient serializes its own pipe and only the ASR thread transcribes.
        with self._asr_lock:
            if not self._asr_ready or self._asr is None:
                return None, 0.0
            client = self._asr
            asr_type = self._asr_type
            funasr_key = self._funasr_model_key
        try:
            self._apply_pending_asr_settings(client, asr_type, funasr_key)
            result = client.transcribe(audio, **kwargs)
        except (ASRWorkerExited, ASRWorkerTimeout) as exc:
            asr_ms = (time.perf_counter() - asr_start) * 1000
            self._log_mem_after_asr(f"{kind}:error", audio_seconds, asr_ms)
            if self._asr is not client:
                log.info(f"ASR {kind} dropped: worker was replaced mid-request ({exc})")
                return None, 0.0
            self._recover_asr_worker(client, str(exc))
            raise
        except ASRWorkerError as exc:
            asr_ms = (time.perf_counter() - asr_start) * 1000
            self._log_mem_after_asr(f"{kind}:error", audio_seconds, asr_ms)
            fatal = False
            with self._asr_lock:
                if self._asr is client:
                    self._asr_error_count += 1
                    fatal = not exc.recoverable or self._asr_error_count >= 3
            if fatal:
                self._mark_asr_unavailable(str(exc), client)
            raise
        except Exception:
            asr_ms = (time.perf_counter() - asr_start) * 1000
            self._log_mem_after_asr(f"{kind}:error", audio_seconds, asr_ms)
            raise
        with self._asr_lock:
            current = self._asr is client
            if current:
                self._asr_error_count = 0
                self._asr_restart_count = 0
        asr_ms = (time.perf_counter() - asr_start) * 1000
        self._log_mem_after_asr(kind, audio_seconds, asr_ms)
        if not current:
            log.info(f"ASR {kind} result dropped: worker was replaced mid-request")
            return None, 0.0
        return result, asr_ms

    def _start_worker_from_state(self, state: dict, expected_gen: int) -> bool:
        """Load a worker from a saved state and activate it only if no newer engine
        switch happened in the meantime (generation guard). Runs on the ASR thread;
        the load is intentionally done outside _asr_lock. Returns True on activation."""
        try:
            client = self._load_engine_client(state["config"])
        except Exception as e:
            log.error(f"ASR worker (re)start failed: {e}", exc_info=True)
            return False
        stale = None
        with self._asr_lock:
            if self._asr_generation != expected_gen or not self._running:
                stale = client
            else:
                self._asr = client
                self._asr_type = state["type"]
                self._asr_signature = state["signature"]
                self._asr_device = state["device"]
                self._asr_config = dict(state["config"]) if state["config"] else None
                self._funasr_model_key = state["funasr_model_key"]
                self._whisper_model_size = state["whisper_model_size"]
                self._asr_ready = True
                self._asr_error_count = 0
                self._asr_restart_state = dict(state)
                self._asr_worker_baseline_mb = None
                self._asr_generation += 1
        if stale is not None:
            log.info("Discarding superseded ASR worker (newer switch won the race)")
            try:
                stale.shutdown()
            except Exception:
                pass
            return False
        name = state.get("display_name") or state.get("type")
        if self._overlay:
            self._overlay.update_asr_device(
                f"{name} [{state.get('device_label', state['device'])}]"
            )
        return True

    def _recover_asr_worker(self, dead_client, reason: str):
        """Auto-restart a worker that died mid-session. Without this, a single crash
        or transcribe timeout would leave ASR permanently silent for the session."""
        with self._asr_lock:
            if self._asr is not dead_client:
                return  # an engine switch already replaced/cleared it
            state = dict(self._asr_restart_state) if self._asr_restart_state else None
            attempt = self._asr_restart_count + 1
            give_up = (
                state is None
                or not state.get("config")
                or attempt > self._asr_restart_max
            )
            self._asr_restart_count = attempt
            self._asr = None
            self._asr_ready = False
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
            gen = self._asr_generation
        try:
            dead_client.shutdown()
        except Exception:
            try:
                dead_client.terminate()
            except Exception:
                pass
        if not self._running:
            return
        if give_up:
            log.error(
                f"ASR worker died and auto-restart gave up after "
                f"{self._asr_restart_max} attempts: {reason}"
            )
            if self._overlay:
                self._overlay.update_asr_device("ASR unavailable")
            return
        log.warning(
            f"ASR worker died ({reason}); auto-restart attempt "
            f"{attempt}/{self._asr_restart_max}"
        )
        self._release_memory_caches()
        if self._start_worker_from_state(state, gen):
            log.info(
                f"ASR worker auto-restarted: {state.get('type')} on "
                f"{state.get('device')}"
            )
        elif self._asr is None and self._overlay:
            self._overlay.update_asr_device("ASR unavailable")

    def _maybe_recycle_asr_worker(self):
        """Recycle the worker once its RSS grows well past the post-load baseline, to
        bound native-side leaks that accumulate in the long-lived worker process.
        Called from the ASR thread between segments so the reload gap costs no audio
        beyond what arrives during it."""
        if not self._running:
            return
        with self._asr_lock:
            client = self._asr
            if not self._asr_ready or client is None or self._asr_recycling:
                return
            state = dict(self._asr_restart_state) if self._asr_restart_state else None
        if state is None or not state.get("config") or client.pid is None:
            return
        try:
            rss = self._worker_rss_mb(client.pid)
        except Exception:
            return
        if self._asr_worker_baseline_mb is None:
            self._asr_worker_baseline_mb = rss
            return
        if rss < self._asr_worker_baseline_mb + self._asr_recycle_delta_mb:
            return
        log.warning(
            f"ASR worker RSS={rss:.0f}MB grew "
            f"{rss - self._asr_worker_baseline_mb:.0f}MB over baseline; recycling"
        )
        self._recycle_asr_worker(client, state)

    def _recycle_asr_worker(self, old_client, state: dict):
        # Graceful stop-then-start (no VRAM doubling). The generation guard makes a
        # concurrent engine switch win over this recycle.
        with self._asr_lock:
            if self._asr is not old_client:
                return
            self._asr = None
            self._asr_ready = False
            self._asr_recycling = True
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
            gen = self._asr_generation
        try:
            old_client.shutdown()
        except Exception:
            try:
                old_client.terminate()
            except Exception:
                pass
        self._release_memory_caches()
        if not self._running:
            with self._asr_lock:
                self._asr_recycling = False
            return
        try:
            started = self._start_worker_from_state(state, gen)
        finally:
            with self._asr_lock:
                self._asr_recycling = False
        if started:
            log.info(f"ASR worker recycled: {state.get('type')} on {state.get('device')}")
        else:
            log.error("ASR worker recycle failed to restart")
            if self._asr is None and self._overlay:
                self._overlay.update_asr_device("ASR unavailable")

    def _check_memory_threshold(self, rss_mb: float):
        if self._mem_warned or rss_mb < self._mem_threshold_mb:
            return
        self._mem_warned = True
        log.warning(
            f"Memory ceiling reached: combined RSS (main+worker)={rss_mb:.0f}MB "
            f"(threshold {self._mem_threshold_mb}MB). "
            f"Recommend restarting LiveTranslate to free C-side allocator caches."
        )
        if self._mem_warning_callback is not None:
            try:
                self._mem_warning_callback(rss_mb)
            except Exception as e:
                log.warning(f"Memory warning callback failed: {e}")

    def set_memory_warning_callback(self, callback):
        self._mem_warning_callback = callback

    def _log_mem_periodic(self):
        snap = self._mem_snapshot()
        total_delta = snap["rss"] - self._mem_baseline_mb
        log.debug(
            f"MEM[tick] RSS={snap['rss']:.1f}MB ({total_delta:+.1f} since start) "
            f"worker_rss={snap['worker_rss']:.0f}MB "
            f"GPU(main alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"msgs={snap['msgs']} asr_calls={self._mem_asr_call_count} "
            f"asr_count={self._asr_count} tl_count={self._translate_count}"
        )
        self._check_memory_threshold(snap["total_rss"])

    def _compute_cost(self):
        if self._input_price > 0 or self._output_price > 0:
            return (self._total_prompt_tokens * self._input_price +
                    self._total_completion_tokens * self._output_price) / 1_000_000
        return 0.0

    def _push_stats(self):
        if self._overlay:
            self._overlay.update_stats(
                self._asr_count,
                self._translate_count,
                self._total_prompt_tokens,
                self._total_completion_tokens,
                self._compute_cost(),
            )

    def _translate_async(self, msg_id, text, source_lang, extra_langs=None, translator=_NO_PENDING):
        if translator is _NO_PENDING:
            translator = self._translator
        if translator is None or translator is not self._translator:
            self._show_translate_error(msg_id, "", text)
            return
        try:
            tl_start = time.perf_counter()
            translated = None
            stable = self._stable_subtitles
            for partial in translator.translate_iter(text, source_lang):
                translated = partial
                if stable:
                    continue
                if self._overlay:
                    self._overlay.update_streaming(msg_id, partial)
                if self._subwin and self._subwin.isVisible() and partial:
                    self._subwin.update_translation(
                        msg_id, self._target_language, partial
                    )
                if partial:
                    self._publish_obs({
                        "type": "upsert",
                        "id": msg_id,
                        "translation": partial,
                        "partial": True,
                    })
            tl_ms = (time.perf_counter() - tl_start) * 1000
            self._translate_count += 1
            pt, ct = translator.last_usage
            self._total_prompt_tokens += pt
            self._total_completion_tokens += ct
            log.info(f"Translate ({tl_ms:.0f}ms): {translated}")
            if translated:
                self._transcript.write_translation(msg_id, translated)
            else:
                self._transcript.finalize_no_translation(msg_id)
            if self._overlay:
                self._overlay.update_translation(msg_id, translated, tl_ms)
            self._push_stats()
            if self._subwin and self._subwin.isVisible():
                if translated:
                    self._subwin.update_translation(
                        msg_id, self._target_language, translated
                    )
                if extra_langs:
                    self._translate_extra_langs(msg_id, text, source_lang, extra_langs, translator)
                if stable:
                    self._subwin.upsert_original(msg_id, text)
            if translated:
                self._publish_obs({
                    "type": "upsert",
                    "id": msg_id,
                    "translation": translated,
                    "partial": False,
                })
            if stable:
                self._publish_obs({"type": "upsert", "id": msg_id, "original": text})
        except RepetitionError:
            log.warning("Repetition loop detected, model may not support structured output well")
            self._show_translate_error(msg_id, f"[{t('error_repetition')}]", text)
        except ThinkingBudgetError as e:
            log.warning(str(e))
            self._show_translate_error(msg_id, str(e), text)
        except Exception as e:
            if isinstance(e, _EXPECTED_TRANSLATE_ERRORS):
                log.warning(f"Translate error: {e}")
            else:
                log.error(f"Translate error: {e}", exc_info=True)
            self._show_translate_error(msg_id, self._format_translate_error(e), text)

    def _format_translate_error(self, exc) -> str:
        translator = self._translator
        return format_translate_error(
            exc,
            model=getattr(translator, "_model", "") if translator else "",
            api_base=getattr(translator, "_api_base", "") if translator else "",
            timeout=getattr(translator, "_timeout", None) if translator else None,
        )

    def _show_translate_error(self, msg_id, text: str, original: str = ""):
        self._transcript.finalize_no_translation(msg_id)
        if self._overlay:
            self._overlay.update_translation(msg_id, text, 0)
        if self._subwin and self._subwin.isVisible():
            self._subwin.update_translation(msg_id, self._target_language, text)
            if self._stable_subtitles and original:
                self._subwin.upsert_original(msg_id, original)
        self._publish_obs({
            "type": "upsert",
            "id": msg_id,
            "translation": text,
            "partial": False,
        })
        if self._stable_subtitles and original:
            self._publish_obs({"type": "upsert", "id": msg_id, "original": original})

    def _translate_extra_langs(self, msg_id, text, source_lang, extra_langs, selected):
        from concurrent.futures import as_completed

        if selected is not self._translator:
            return

        def _do_translate(lang):
            if selected is not self._translator:
                return lang, None
            translator = selected.with_target_language(lang)
            return lang, translator.translate(text, source_lang)

        futures = []
        for lang in extra_langs:
            futures.append(self._tl_executor.submit(_do_translate, lang))

        for future in as_completed(futures):
            try:
                lang, result = future.result()
                log.info(f"Extra translate [{lang}]: {result}")
                if result and self._subwin and self._subwin.isVisible():
                    self._subwin.update_translation(msg_id, lang, result)
                if result:
                    self._publish_obs({
                        "type": "upsert",
                        "id": msg_id,
                        "translation": result,
                        "lang": lang,
                    })
            except Exception as e:
                if isinstance(e, _EXPECTED_TRANSLATE_ERRORS):
                    log.warning(f"Extra translate error: {e}")
                else:
                    log.error(f"Extra translate error: {e}", exc_info=True)

    def start(self):
        if self._running:
            return
        n = len(self._subwin.get_target_languages()) if self._subwin else 1
        self._tl_executor = ThreadPoolExecutor(max_workers=max(8, n + 1))
        self._asr_queue = queue.Queue(maxsize=16)
        self._running = True
        self._paused = False
        self._audio.start()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True
        )
        self._asr_thread = threading.Thread(
            target=self._asr_loop, daemon=True
        )
        self._capture_thread.start()
        self._asr_thread.start()
        if self._mem_periodic_timer is None:
            self._mem_periodic_timer = QTimer()
            self._mem_periodic_timer.timeout.connect(self._log_mem_periodic)
            self._mem_periodic_timer.start(30000)
        snap = self._mem_snapshot()
        log.info(
            f"MEM[start] RSS={snap['rss']:.1f}MB "
            f"GPU(alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"(baseline for delta tracking)"
        )
        log.info("Pipeline started (capture + ASR threads)")

    def stop(self):
        self._shutdown_obs()
        self._running = False
        self._audio.stop()
        if self._capture_thread:
            self._capture_thread.join(timeout=3)
            self._capture_thread = None
        try:
            # _running is already False, so the ASR loop exits within its 1 s poll anyway.
            self._asr_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._asr_thread:
            self._asr_thread.join(timeout=10)
            if self._asr_thread.is_alive():
                log.warning("ASR thread still running after timeout, proceeding with cleanup")
            self._asr_thread = None
        # Flush only after the threads are joined so segments never process concurrently.
        if self._interim_active:
            remaining = self._vad.force_flush()
            if remaining is not None and self._asr_ready:
                self._process_interim_final(remaining)
        else:
            remaining = self._vad.flush()
            if remaining is not None and self._asr_ready:
                self._process_segment(remaining)
        self._reset_interim_state()
        self._tl_executor.shutdown(wait=True)
        self._transcript.close()
        if self._mem_periodic_timer is not None:
            try:
                self._mem_periodic_timer.stop()
            except Exception:
                pass
            self._mem_periodic_timer = None
        snap = self._mem_snapshot()
        total_delta = snap["rss"] - self._mem_baseline_mb
        log.info(
            f"MEM[stop] RSS={snap['rss']:.1f}MB ({total_delta:+.1f} since start) "
            f"GPU(alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"asr_calls={self._mem_asr_call_count} outputs={self._asr_count}"
        )
        self._shutdown_asr_worker()
        with self._model_lock:
            self._model_gen += 1
            self._active_local = None
            if self._translator is not None:
                self._translator.close()
                self._translator = None
            self._local_server.stop()
        log.info("Pipeline stopped")

    def pause(self):
        self._paused = True
        # Streaming: the capture loop settles the in-flight utterance (append
        # + commit) on the transition into paused, and that commit's flush
        # settles the stream state asynchronously — so the pending tail must
        # survive this reset or it would be wiped before it is translated.
        streaming = (
            self._asr is not None
            and self._asr_ready
            and getattr(self._asr, "stream_session", None) is not None
        )
        self._reset_interim_state(reset_stream=not streaming)
        if self._overlay:
            self._overlay.update_monitor(0.0, 0.0)
        log.info("Pipeline paused")

    def resume(self):
        self._paused = False
        log.info("Pipeline resumed")

    def _process_segment(self, speech_segment):
        seg_len = len(speech_segment) / self._audio_rate
        log.info(f"Speech segment: {seg_len:.1f}s")

        try:
            result, asr_ms = self._run_asr(speech_segment, "segment")
        except Exception as e:
            log.error(f"ASR error: {e}", exc_info=True)
            return
        if asr_ms == 0:
            return
        if asr_ms > 10000:
            log.warning(f"ASR took {asr_ms:.0f}ms, possible hang")
        if result is None:
            return

        original_text = result["text"].strip()
        if not original_text or not any(c.isalnum() for c in original_text):
            log.debug(
                f"ASR returned empty/punctuation-only, skipping: '{result['text']}'"
            )
            return
        if _is_noise_segment(seg_len, original_text):
            return

        self._emit_message(original_text, result["language"], asr_ms, duration=seg_len)

    def _emit_message(self, original_text: str, source_lang: str, asr_ms: float, interim: bool = False,
                      duration: float = 0.0):
        # Bind all languages to the provider selected at recognition time.
        translator = self._translator
        asr_lang_setting = self._panel.get_settings().get("asr_language", "auto") if self._panel else "auto"
        # "auto" as a source language always passes: diarized GGUF results (and
        # some backends) report it when no detected language is available, and
        # dropping them would silently lose every diarized segment under a
        # language filter.
        if (asr_lang_setting != "auto" and source_lang != "auto"
                and source_lang != asr_lang_setting):
            log.info(
                f"Language filter: expected '{asr_lang_setting}' but got '{source_lang}', "
                f"discarding: {original_text[:60]}"
            )
            return

        self._asr_count += 1
        self._msg_id += 1
        msg_id = self._msg_id
        timestamp = datetime.now().strftime("%H:%M:%S")
        log.info(f"ASR [{source_lang}] ({asr_ms:.0f}ms{', interim' if interim else ''}): {original_text}")

        if self._overlay:
            self._overlay.add_message(msg_id, timestamp, original_text, source_lang, asr_ms)
        self._transcript.write_original(msg_id, timestamp, original_text, source_lang, duration)

        target_lang = self._target_language
        subwin = self._subwin if self._subwin and self._subwin.isVisible() else None
        if not (self._stable_subtitles and source_lang != target_lang):
            if subwin:
                subwin.upsert_original(msg_id, original_text)
            self._publish_obs({"type": "upsert", "id": msg_id, "original": original_text})

        extra_langs = subwin.get_target_languages() - {target_lang, source_lang} if subwin else set()

        if source_lang != target_lang:
            if translator is None:
                self._show_translate_error(msg_id, "", original_text)
                self._push_stats()
                return
            try:
                self._tl_executor.submit(
                    self._translate_async, msg_id, original_text, source_lang, extra_langs or None, translator
                )
            except RuntimeError:
                log.warning("Translation executor shut down, skipping")
            return

        log.info(f"Same language ({source_lang}), no translation")
        self._transcript.finalize_no_translation(msg_id)
        if self._overlay:
            self._overlay.update_translation(msg_id, "", 0)
        self._push_stats()
        if subwin and not subwin.shows_original():
            subwin.update_translation(msg_id, source_lang, original_text)
        if subwin and extra_langs and translator is not None:
            try:
                self._tl_executor.submit(
                    self._translate_extra_langs, msg_id, original_text, source_lang, extra_langs, translator
                )
            except RuntimeError:
                pass

    _segmenter_cache = {}

    @staticmethod
    def _get_segmenter(lang: str):
        from yasbd import get_supported_langs, pysbd_adapter
        if lang not in LiveTranslateApp._segmenter_cache:
            seg_lang = lang if lang in get_supported_langs() else "en"
            LiveTranslateApp._segmenter_cache[lang] = pysbd_adapter.Segmenter(
                language=seg_lang, clean=False
            )
        return LiveTranslateApp._segmenter_cache[lang]

    def _split_sentences(self, text: str, lang: str = "en", comma_fallback: bool = True) -> list[str]:
        seg = self._get_segmenter(lang)
        parts = [p for p in seg.segment(text) if p.strip()]
        if len(parts) > 1 or not comma_fallback:
            return parts

        # Long unsplit text splits at its last usable comma to cut latency:
        # 25 chars when it has a Japanese enumeration comma or lang == "ja", else 60.
        # 10 chars when it has a Japanese enumeration EOS (better for streaming)
        min_len = 25 if any(c == '、' for c in text) or lang == "ja" else 60
        if any(c == '。' for c in text):
            min_len = 10
        if len(text) > min_len:
            for i in range(len(text) - 8, 5, -1):
                if text[i] in _STREAM_SENTENCE_ENDS:
                    before = text[:i + 1].strip()
                    after = text[i + 1:].strip()
                    if before and after and len(before) > 15 and len(after) > 3:
                        return [before, after]

        return parts

    @staticmethod
    def _is_short_utterance(text: str) -> bool:
        alnum = sum(1 for c in text if c.isalnum())
        return alnum <= 8

    @staticmethod
    def _tolerant_prefix_len(done: str, text: str):
        """Index in ``text`` at which ``done`` has been fully consumed, allowing
        whitespace inserted or removed between the two strings.

        Returns None when the texts genuinely diverge (a real revision or a new
        utterance), so the caller can fall back to a full resync.
        """
        i = j = 0
        while i < len(done):
            if j >= len(text):
                return None
            if done[i] == text[j]:
                i += 1
                j += 1
            elif text[j].isspace():
                j += 1
            elif done[i].isspace():
                i += 1
            else:
                return None
        return j

    def _uses_agreement(self) -> bool:
        return self._asr_stabilization != "legacy"

    def _reset_interim_state(self, reset_stream: bool = True):
        self._interim_pending = ""
        self._interim_active = False
        self._last_interim_samples = 0
        self._last_interim_check_time = 0.0
        self._interim_committed_tail = ""
        self._agreement = HypothesisBuffer()
        self._prompt_context = ""
        self._speech_started_at = None
        self._tentative_shown = False
        if reset_stream:
            self._stream_tail = ""
            self._stream_pending = ""
            self._stream_done = ""
        self._clear_tentative_display()

    def _clear_tentative_display(self):
        if self._overlay is not None:
            self._overlay.update_tentative("")
        if (
            self._subwin is not None
            and self._subwin.isVisible()
            and not self._stable_subtitles
        ):
            self._subwin.upsert_original(TENTATIVE_SENTENCE_ID, "")

    def _log_speech_latency(self, kind: str):
        started = self._speech_started_at
        if started is None:
            return
        log.info(f"INTERIM {kind} latency_s={time.perf_counter() - started:.2f}")

    def _agreement_prompt(self) -> str:
        text = f"{self._prompt_context} {self._agreement.confirmed_text()}".strip()
        return text[-200:]

    def _show_agreement_tentative(self):
        if not self._uses_agreement() or self._stable_subtitles:
            self._clear_tentative_display()
            return
        text = self._agreement.pending_text().strip()
        if self._interim_pending:
            text = f"{self._interim_pending}{text}".strip()
        if not text:
            self._clear_tentative_display()
            return
        if not self._tentative_shown:
            self._log_speech_latency("first_tentative")
            self._tentative_shown = True
        if self._overlay is not None:
            self._overlay.update_tentative(text)
        if self._subwin is not None and self._subwin.isVisible():
            self._subwin.upsert_original(TENTATIVE_SENTENCE_ID, text)

    def _agreement_taken_text(self, source: str, parts: list[str]) -> str:
        cursor = 0
        for part in parts:
            piece = part.strip()
            if not piece:
                continue
            idx = source.find(piece, cursor)
            if idx < 0:
                idx = source.find(piece)
            if idx < 0:
                continue
            cursor = max(cursor, idx + len(piece))
        return source[:cursor]

    def _commit_agreement_hold(self, lang: str, asr_ms: float, audio, final: bool) -> bool:
        lang = lang or "en"
        tokens = [tok.text for tok in self._agreement.confirmed]
        source = detokenize(tokens)
        text = source.strip()
        if not text and not (final and self._interim_pending):
            return False
        if not text and final:
            pending = self._interim_pending
            self._interim_pending = ""
            self._process_segment_text(pending, lang, asr_ms)
            self._prompt_context = (self._prompt_context + " " + pending).strip()[-400:]
            self._log_speech_latency("commit")
            log.info("AGREE commit sentences=1 trim_s=0.00")
            return True

        if final and audio is not None and not self._interim_pending:
            if _is_noise_segment(len(audio) / self._audio_rate, text):
                return False

        # A finished segment is translated whole; comma splits only help latency mid-segment.
        comma = not final or len(text) > FINAL_COMMA_SPLIT_CHARS
        parts = self._split_sentences(text, lang, comma) if text else []
        if final:
            complete = [p.strip() for p in parts if p.strip()] or ([text] if text else [])
            if self._interim_pending:
                if complete:
                    complete[0] = self._interim_pending + complete[0]
                else:
                    complete = [self._interim_pending]
                self._interim_pending = ""
        else:
            if len(parts) <= 1:
                return False
            complete = [p.strip() for p in parts[:-1] if p.strip()]
        if not complete:
            return False

        to_send = []
        consumed_parts = []
        for sent in complete:
            if final:
                to_send.append(sent)
                continue
            consumed_parts.append(sent)
            if self._is_short_utterance(sent):
                self._interim_pending += sent
                log.debug(
                    f"Interim short utterance buffered: '{sent}', pending='{self._interim_pending}'"
                )
                continue
            if self._interim_pending:
                sent = self._interim_pending + sent
                self._interim_pending = ""
            to_send.append(sent)

        if final:
            n = len(tokens)
        else:
            taken = self._agreement_taken_text(source, consumed_parts)
            n = prefix_token_count(tokens, taken) or prefix_token_count(tokens, "".join(consumed_parts))
        if n <= 0:
            log.debug("AGREE could not align committed text to tokens")
            return False

        trim_samples = 0
        if not final and audio is not None:
            total = len(audio)
            span = self._agreement.confirmed[:n]
            end = span[-1].end if span and all(tok.end is not None for tok in span) else None
            rate = self._audio_rate
            duration = total / rate if total else 0
            if end is not None and 0 < end <= duration + 0.05:
                trim_samples = int(round(end * rate))
                trim_samples = max(0, min(trim_samples, total))
                if total > 0 and trim_samples >= total:
                    trim_samples = max(0, total - int(0.2 * rate))
            else:
                taken = self._agreement_taken_text(source, consumed_parts) or "".join(consumed_parts)
                ratio = len(taken) / max(len(source), 1)
                margin = int(0.3 * rate)
                trim_samples = int(ratio * total) + margin
                max_trim = total - int(0.5 * rate)
                trim_samples = min(trim_samples, max(max_trim, 0))
                min_trim = int(0.3 * rate)
                if 0 < trim_samples < min_trim:
                    trim_samples = min(min_trim, total // 2)
        self._agreement.consume(n)
        if trim_samples > 0:
            self._agreement.shift(trim_samples / self._audio_rate)
            with self._vad_lock:
                self._vad.trim_front(trim_samples)

        if not to_send:
            if trim_samples > 0:
                log.info(f"AGREE commit sentences=0 trim_s={trim_samples / self._audio_rate:.2f}")
            return False
        for sent in to_send:
            self._process_segment_text(sent, lang, asr_ms)
            self._prompt_context = (self._prompt_context + " " + sent).strip()[-400:]
        self._log_speech_latency("commit")
        log.info(f"AGREE commit sentences={len(to_send)} trim_s={trim_samples / self._audio_rate:.2f}")
        return True

    def _do_interim_agreement(self) -> bool:
        with self._vad_lock:
            peek = self._vad.peek_buffer()
        if peek is None:
            return False
        audio, duration = peek
        if duration < 1.5:
            return False

        kwargs = {"word_timestamps": True}
        prompt = self._agreement_prompt()
        if prompt:
            kwargs["prompt"] = prompt
        try:
            result, asr_ms = self._run_asr(audio, "interim", **kwargs)
        except Exception as e:
            log.error(f"Interim ASR error: {e}", exc_info=True)
            return False
        if asr_ms == 0 or result is None:
            return False
        full_text = (result.get("text") or "").strip()
        if not full_text or not any(c.isalnum() for c in full_text):
            return False

        before = len(self._agreement.previous)
        new_tokens = self._agreement.insert(tokenize(full_text), result.get("words"))
        revised = max(0, before - len(new_tokens))
        log.info(
            f"AGREE pass buffer={duration:.2f}s asr={asr_ms:.0f}ms "
            f"new={len(new_tokens)} revised={revised} "
            f"tentative_chars={len(self._agreement.pending_text())}"
        )
        committed = self._commit_agreement_hold(result.get("language") or "en", asr_ms, audio, False)
        self._interim_active = True
        self._show_agreement_tentative()
        return committed

    def _process_agreement_final(self, speech_segment):
        seg_len = len(speech_segment) / self._audio_rate
        log.info(f"Interim final segment: {seg_len:.1f}s")
        kwargs = {"word_timestamps": True}
        prompt = self._agreement_prompt()
        if prompt:
            kwargs["prompt"] = prompt
        result = None
        asr_ms = 0.0
        try:
            result, asr_ms = self._run_asr(speech_segment, "interim_final", **kwargs)
        except Exception as e:
            log.error(f"Interim final ASR error: {e}", exc_info=True)
        if result and asr_ms:
            text = (result.get("text") or "").strip()
            if text and any(c.isalnum() for c in text):
                self._agreement.insert(tokenize(text), result.get("words"))
            lang = result.get("language") or "en"
        else:
            lang = "en"
            if self._panel:
                saved = self._panel.get_settings().get("asr_language", "auto")
                if saved and saved != "auto":
                    lang = saved
        self._agreement.flush()
        self._commit_agreement_hold(lang, asr_ms or 0, speech_segment, True)
        self._clear_tentative_display()

    def _strip_committed_overlap(self, text: str) -> str:
        if not self._interim_committed_tail:
            return text
        tail = self._interim_committed_tail.lower().rstrip()
        text_lower = text.lower()
        max_check = min(len(tail), len(text_lower))
        for overlap_len in range(max_check, 2, -1):
            if text_lower[:overlap_len] == tail[-overlap_len:]:
                stripped = text[overlap_len:].strip()
                if stripped:
                    log.debug(f"Stripped echo overlap ({overlap_len} chars): '{text[:overlap_len]}...'")
                    return stripped
                return ""
        return text

    def _do_interim_asr(self) -> bool:
        """Run ASR on the current VAD buffer. Returns True if any sentence was committed."""
        if self._uses_agreement():
            return self._do_interim_agreement()
        return self._do_interim_legacy()

    def _do_interim_legacy(self) -> bool:
        """Single-pass interim ASR. Commits every sentence except the last."""
        with self._vad_lock:
            peek = self._vad.peek_buffer()
        if peek is None:
            return False
        audio, duration = peek
        if duration < 1.5:
            return False

        try:
            result, asr_ms = self._run_asr(audio, "interim")
        except Exception as e:
            log.error(f"Interim ASR error: {e}", exc_info=True)
            return False
        if asr_ms == 0 or result is None:
            return False

        full_text = result["text"].strip()
        if not full_text or not any(c.isalnum() for c in full_text):
            return False

        full_text = self._strip_committed_overlap(full_text)
        if not full_text:
            return False

        split_start = time.perf_counter()
        sentences = self._split_sentences(full_text, result["language"])
        split_ms = (time.perf_counter() - split_start) * 1000
        if len(sentences) <= 1:
            return False
        log.debug(f"Interim split [{result['language']}] ({split_ms:.1f}ms): {len(sentences)} parts -> {sentences}")

        complete = sentences[:-1]
        committed_text = "".join(complete)
        if not committed_text.strip():
            return False

        # Over-trim by 0.3s so committed words are not re-recognized, but keep at
        # least 0.5s for the sentence still being spoken.
        total_samples = len(audio)
        ratio = len(committed_text) / max(len(full_text), 1)
        rate = self._audio_rate
        trim_samples = int(ratio * total_samples) + int(0.3 * rate)
        max_trim = total_samples - int(0.5 * rate)
        trim_samples = min(trim_samples, max(max_trim, 0))
        min_trim = int(0.3 * rate)
        if 0 < trim_samples < min_trim:
            trim_samples = min(min_trim, total_samples // 2)

        actually_committed = False
        for sent in complete:
            text = sent.strip()
            if not text:
                continue
            if self._is_short_utterance(text):
                self._interim_pending += text
                log.debug(f"Interim short utterance buffered: '{text}', pending='{self._interim_pending}'")
                continue

            if self._interim_pending:
                text = self._interim_pending + text
                self._interim_pending = ""

            self._process_segment_text(text, result["language"], asr_ms)
            actually_committed = True

        if not actually_committed:
            return False

        if trim_samples > 0:
            with self._vad_lock:
                self._vad.trim_front(trim_samples)

        self._interim_committed_tail = committed_text[-50:] if len(committed_text) > 50 else committed_text
        self._log_speech_latency("commit")

        self._interim_active = True
        log.info(f"Interim ASR: committed {len(complete)} sentence(s), trimmed {trim_samples / self._audio_rate:.2f}s")
        return True

    def _process_segment_text(self, text: str, source_lang: str, asr_ms: float = 0):
        original_text = text.strip()
        if not original_text or not any(c.isalnum() for c in original_text):
            return

        self._emit_message(original_text, source_lang, asr_ms, interim=True)

    def _process_interim_final(self, speech_segment):
        """Handle VAD flush after interim outputs were already made."""
        if self._uses_agreement():
            self._process_agreement_final(speech_segment)
            return
        seg_len = len(speech_segment) / self._audio_rate
        log.info(f"Interim final segment: {seg_len:.1f}s")

        try:
            result, asr_ms = self._run_asr(speech_segment, "interim_final")
        except Exception as e:
            log.error(f"Interim final ASR error: {e}", exc_info=True)
            return
        if asr_ms == 0:
            return

        if result is None:
            if self._interim_pending:
                text = self._interim_pending
                self._interim_pending = ""
                lang = self._panel.get_settings().get("asr_language", "auto") if self._panel else "auto"
                if lang == "auto":
                    lang = "unknown"
                self._process_segment_text(text, lang)
            return

        original_text = self._strip_committed_overlap(result["text"].strip())
        if self._interim_pending:
            original_text = self._interim_pending + original_text
            self._interim_pending = ""

        if not original_text or not any(c.isalnum() for c in original_text):
            return
        if _is_noise_segment(seg_len, original_text):
            return

        self._process_segment_text(original_text, result["language"], asr_ms)

    def _capture_loop(self):
        silence_chunk = np.zeros(
            int(
                self._config["audio"]["sample_rate"]
                * self._config["audio"]["chunk_duration"]
            ),
            dtype=np.float32,
        )
        was_paused = False
        while self._running:
            item = self._audio.get_audio(timeout=1.0)
            # Snapshot the engine under its lock: the switch thread can unload
            # it concurrently, and appending to a session whose backend is
            # already gone would silently drop audio.
            with self._asr_lock:
                asr = self._asr if self._asr_ready else None
            stream = getattr(asr, "stream_session", None) if asr is not None else None
            stream_on = stream is not None

            if item is None:
                if self._vad._is_speaking and not self._paused:
                    with self._vad_lock:
                        n = self._vad._get_effective_silence_limit() + 1
                    for _ in range(n):
                        with self._vad_lock:
                            was = self._vad._is_speaking
                            seg = self._vad.process_chunk(silence_chunk)
                            speaking = self._vad._is_speaking
                        if stream_on:
                            stream.append(silence_chunk)
                            if was and not speaking:
                                stream.commit()
                                break
                        elif seg is not None and self._asr_ready:
                            self._enqueue_asr("vad_flush", seg)
                            break
                continue

            chunk, mic_rms = item

            if self._paused:
                if stream_on and not was_paused:
                    # Transition into paused mid-utterance: settle the partial
                    # utterance so its text is translated now instead of
                    # hanging until resume.
                    self._settle_stream_on_pause(stream, chunk)
                was_paused = True
                continue
            was_paused = False

            rms = float(np.sqrt(np.mean(chunk**2)))

            if self._overlay:
                self._overlay.update_monitor(rms, self._vad.last_confidence, mic_rms)

            with self._vad_lock:
                was_speaking = self._vad._is_speaking
                # Onset frames: the VAD folds its pre-speech buffer (onset
                # consonants) into the speech buffer; snapshot it so the same
                # audio can be mirrored into the stream before the trigger chunk.
                pre_chunks = (
                    list(self._vad._pre_buffer)
                    if stream_on and not was_speaking
                    else None
                )
                speech_segment = self._vad.process_chunk(chunk)
                is_speaking = self._vad._is_speaking

            if self._vad._is_speaking and self._speech_started_at is None:
                self._speech_started_at = time.perf_counter()

            if stream_on:
                # Streaming ASR: the VAD gates what reaches the model; VAD
                # segments and interim ASR are not used on this path.
                self._feed_stream_gated(
                    stream, chunk, was_speaking, pre_chunks, is_speaking
                )
                continue

            if speech_segment is None:
                if (self._incremental_enabled and self._asr_ready
                        and self._vad._is_speaking):
                    buf_samples = self._vad._speech_samples
                    total_dur = buf_samples / self._audio_rate
                    elapsed = (buf_samples - self._last_interim_samples) / self._audio_rate
                    now = time.perf_counter()
                    cooldown = now - self._last_interim_check_time
                    if total_dur >= self._interim_interval and elapsed >= self._interim_interval and cooldown >= 1.0:
                        self._last_interim_check_time = now
                        self._enqueue_asr("interim", None)
                continue

            if not self._asr_ready:
                log.debug("ASR not ready, dropping segment")
                continue

            self._enqueue_asr("vad_flush", speech_segment)

    def _settle_stream_on_pause(self, stream, chunk):
        """Settle the in-flight utterance when pausing mid-speech (stream path).

        Appends the trailing chunk (right context), commits, and discards the
        VAD buffer: the stream has already heard this audio, and the next
        onset starts a fresh utterance on both sides. The commit's flush
        settles the pending stream text (see ``pause()``).
        """
        with self._vad_lock:
            if not self._vad._is_speaking:
                return
            stream.append(chunk)
            stream.commit()
            # Discard the VAD buffer; the stream already settled this audio.
            self._vad.flush()

    def _feed_stream_gated(self, stream, chunk, was_speaking, pre_chunks, is_speaking):
        """Gate streaming audio with the LiveTranslate VAD.

        Append while the VAD says "speaking"; on the first non-speech chunk
        after speech, send the commit so the backend settles the utterance
        (no periodic commit cadence). At onset, the pre-speech chunks the VAD
        keeps for consonant protection (FireredVAD included) are appended
        first, so the stream hears the same audio the VAD path would.
        """
        if is_speaking:
            if not was_speaking:
                for pre in pre_chunks or ():
                    stream.append(pre)
            stream.append(chunk)
        elif was_speaking:
            # The trailing chunk still gives the stream its right context.
            stream.append(chunk)
            stream.commit()

    # Queue entries whose loss would corrupt per-utterance state; when the
    # queue is full, an ordinary segment is dropped instead of one of these.
    _ASR_FLUSH_TYPES = ("vad_flush", "stream_flush")

    def _enqueue_asr(self, seg_type: str, segment):
        try:
            self._asr_queue.put_nowait((seg_type, segment))
            return
        except queue.Full:
            pass
        # Make room without dropping a flush event: losing a vad_flush loses a
        # whole utterance, and losing a stream_flush leaves stale pending/tail
        # state that gets glued onto the next utterance's first sentence.
        victim = None
        held = []
        while victim is None:
            try:
                item = self._asr_queue.get_nowait()
            except queue.Empty:
                break
            if item[0] in self._ASR_FLUSH_TYPES:
                held.append(item)
            else:
                victim = item
        if victim is not None:
            log.warning(f"ASR queue full, dropped {victim[0]} segment")
        for item in held:
            try:
                self._asr_queue.put_nowait(item)
            except queue.Full:
                break
        try:
            self._asr_queue.put_nowait((seg_type, segment))
        except queue.Full:
            log.warning("ASR queue still full after drop, skipping segment")

    def _asr_loop(self):
        while self._running:
            try:
                item = self._asr_queue.get(timeout=1.0)
            except queue.Empty:
                # Recycle while idle; guarded because an error here would kill this
                # thread and silence ASR for the rest of the session.
                try:
                    self._maybe_recycle_asr_worker()
                except Exception:
                    log.error("ASR worker recycle check failed", exc_info=True)
                continue

            if item is None:
                break

            try:
                self._handle_asr_item(*item)
            except Exception:
                log.error(f"ASR {item[0]} segment failed", exc_info=True)
                self._reset_interim_state()

    def _handle_asr_item(self, seg_type, segment):
        if seg_type == "vad_flush":
            if self._interim_active:
                self._process_interim_final(segment)
            else:
                self._process_segment(segment)
            self._reset_interim_state()
        elif seg_type == "interim":
            self._drain_interim_duplicates()
            self._do_interim_asr()
            with self._vad_lock:
                self._last_interim_samples = self._vad._speech_samples
        elif seg_type == "stream_delta":
            self._handle_stream_delta(segment)
        elif seg_type == "stream_completed":
            log.debug(f"Stream utterance settled: {(segment or '')[:80]}")
        elif seg_type == "stream_flush":
            self._handle_stream_flush()

    def _handle_stream_delta(self, text):
        """Current-utterance text grew: show it online, translate settled sentences.

        Policy: translate when a sentence is complete, or when the tail reaches
        the length guard, or on the VAD commit flush (handled separately).
        Deltas are append-only within an utterance and each one carries the
        full cumulative text, so the settled prefix is tracked to avoid
        re-emitting sentences that were already translated.
        """
        text = (text or "").strip()
        if not text:
            self._show_stream_tentative("")
            return
        # Append-only within an utterance; a prefix mismatch means the utterance
        # moved on (commit or reconnect) - resynchronize from scratch. Benign
        # whitespace drift is tolerated first: resyncing from scratch on a
        # match would re-emit (and re-translate) the already-settled prefix.
        lang = self._stream_lang()
        if self._stream_done and not text.startswith(self._stream_done):
            offset = self._tolerant_prefix_len(self._stream_done, text)
            if offset is None:
                log.warning(
                    "Stream delta diverges from settled prefix; resynchronizing"
                )
                self._stream_done = ""
                fresh = text
            else:
                fresh = text[offset:]
        else:
            fresh = text[len(self._stream_done):]
        if not fresh:
            self._show_stream_tentative(
                f"{self._stream_pending}{self._stream_tail}".strip()
            )
            return
        parts = self._split_sentences(fresh, lang, comma_fallback=True)
        if parts and parts[-1].rstrip()[-1:] in _STREAM_SENTENCE_ENDS:
            # The utterance ends on a terminator: nothing is left unfinished.
            complete_raw = parts
            tail_raw = ""
        else:
            complete_raw = parts[:-1]
            tail_raw = parts[-1] if parts else ""
        # Sentence parts tile the fresh text exactly; the consumed prefix keeps
        # settled sentences from being reprocessed on the next delta.
        self._stream_done += "".join(complete_raw)
        self._stream_tail = tail_raw.strip()
        complete = [p.strip() for p in complete_raw if p.strip()]
        # Short trailing sentences wait for the next one for context (as in
        # the VAD path), but a pending tail is never dropped.
        while complete and self._is_short_utterance(complete[-1]):
            held = complete.pop()
            self._stream_pending += held
            log.debug(
                f"Stream short utterance buffered: '{held}', "
                f"pending='{self._stream_pending}'"
            )
        if complete:
            if self._stream_pending:
                complete[0] = self._stream_pending + complete[0]
                self._stream_pending = ""
            # Settle the partial display before queueing the finalized
            # sentences: the canonical transcript that completes an utterance
            # usually carries the final punctuation the last partial lacked,
            # so the on-screen partial is stale the moment its sentence is
            # emitted. Clearing it first stops a finalized subtitle from
            # rendering next to a duplicate of itself.
            self._show_stream_tentative(self._stream_tail.strip())
            for sent in complete:
                self._process_segment_text(sent, lang)
        elif len(self._stream_tail) > _STREAM_FORCE_CHARS:
            # Safety valve: settle the pending buffer together with the long
            # unterminated tail so nothing is held back or re-emitted later.
            forced = f"{self._stream_pending}{self._stream_tail}"
            log.info(
                f"Stream tail forced at {len(self._stream_tail)} chars "
                "without terminator"
            )
            self._show_stream_tentative("")
            self._process_segment_text(forced, lang)
            self._stream_pending = ""
            self._stream_done += tail_raw
            self._stream_tail = ""
        else:
            self._show_stream_tentative(
                f"{self._stream_pending}{self._stream_tail}".strip()
            )

    def _handle_stream_flush(self):
        """Commit boundary (VAD pause, buffer recovery, or reconnect):
        settle whatever is pending so no text is lost."""
        text = f"{self._stream_pending}{self._stream_tail}".strip()
        self._stream_tail = ""
        self._stream_pending = ""
        self._stream_done = ""
        self._clear_tentative_display()
        if text and any(c.isalnum() for c in text):
            log.info(f"Stream flush segment: {len(text)} chars")
            self._process_segment_text(text, self._stream_lang())

    def _show_stream_tentative(self, text):
        if self._stable_subtitles or not text:
            self._clear_tentative_display()
            return
        if self._overlay is not None:
            self._overlay.update_tentative(text)
        if self._subwin is not None and self._subwin.isVisible():
            self._subwin.upsert_original(TENTATIVE_SENTENCE_ID, text)

    def _drain_interim_duplicates(self):
        while True:
            try:
                item = self._asr_queue.get_nowait()
            except queue.Empty:
                break
            if item is None or item[0] != "interim":
                self._asr_queue.put(item)
                break


def main():
    setup_logging()
    log.info("LiveTranslate starting...")
    config = load_config()
    config.setdefault("asr", {})
    config["asr"].setdefault("asr_engine", DEFAULT_ASR_ENGINE)
    config["asr"].setdefault("funasr_model", DEFAULT_FUNASR_MODEL)
    config["asr"].setdefault("sherpa_model", DEFAULT_SHERPA_MODEL)
    saved = _load_saved_settings()
    if migrate_deepseek_models(saved):
        log.info("DeepSeek models moved from retired deepseek-chat/-reasoner to deepseek-flash")
        _save_settings(saved)
    _needs_migration = bool(saved) and saved.get("asr_migration", 0) < ASR_MIGRATION_VERSION
    asr_migrated = migrate_to_sherpa(saved)
    if _needs_migration:
        _save_settings(saved)
    if asr_migrated:
        log.info("ASR engine migrated: FunASR SenseVoice -> sherpa-onnx SenseVoice int8")

    _asr_eng = (saved or {}).get(
        "asr_engine", config["asr"].get("asr_engine", DEFAULT_ASR_ENGINE)
    )
    _funasr_model = (saved or {}).get(
        "funasr_model", config["asr"].get("funasr_model", DEFAULT_FUNASR_MODEL)
    )
    _sherpa_model = (saved or {}).get(
        "sherpa_model", config["asr"].get("sherpa_model", DEFAULT_SHERPA_MODEL)
    )
    _active_idx = (saved or {}).get("active_model", 0)
    _models = (saved or {}).get("models", [])
    if 0 <= _active_idx < len(_models):
        _m = _models[_active_idx]
        _model_info = f"{_m.get('name', '?')} ({_m.get('model', '?')})"
    else:
        _model_info = "none"
    if _asr_eng == "funasr":
        log.info(
            f"Config loaded: ASR={_asr_eng}/{_funasr_model}, "
            f"Translator={_model_info}"
        )
    elif _asr_eng == "sherpa":
        log.info(
            f"Config loaded: ASR={_asr_eng}/{_sherpa_model}, "
            f"Translator={_model_info}"
        )
    else:
        log.info(f"Config loaded: ASR={_asr_eng}, Translator={_model_info}")

    # Must precede widget creation: labels are translated at construction.
    if saved and saved.get("ui_lang"):
        set_lang(saved["ui_lang"])

    os.environ["QT_LOGGING_RULES"] = (
        "qt.text.font.db=false;qt.qpa.fonts.warning=false"
    )
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    from single_instance import SingleInstance
    instance = SingleInstance(app)
    if not instance.acquire():
        log.info("LiveTranslate is already running; brought it to the front")
        sys.exit(0)
    # Pin a TrueType UI font: DirectWrite fails on the "MS Sans Serif" bitmap
    # font Windows may resolve as the default.
    import theme
    theme.apply_app_font((saved or {}).get("ui_font", ""))
    _app_icon = create_app_icon()
    app.setWindowIcon(_app_icon)
    theme.apply_app_theme(saved or {})
    import frame_clock
    frame_clock.install()

    first_run_local = False
    if not SETTINGS_FILE.exists():
        wizard = SetupWizardDialog()
        if wizard.exec() != QDialog.DialogCode.Accepted:
            sys.exit(0)
        saved = _load_saved_settings()
        log.info("Setup wizard completed")

        from dialogs import DEEPSEEK_PRESET, ModelEditDialog, TranslationSetupDialog

        choice = TranslationSetupDialog()
        choice.exec()
        if choice.choice == "api":
            dlg = ModelEditDialog(None, dict(DEEPSEEK_PRESET))
            dlg.setWindowTitle(t("setup_api_title"))
            if dlg.exec() == QDialog.DialogCode.Accepted:
                data = dlg.get_data()
                if data.get("api_key"):
                    saved["models"] = [data]
                    saved["active_model"] = 0
                    _save_settings(saved)
                    log.info(f"Translation API configured: {data['name']}")
        elif choice.choice == "local":
            first_run_local = True
    else:
        saved = saved or {}
        current_engine = saved.get(
            "asr_engine", config["asr"].get("asr_engine", DEFAULT_ASR_ENGINE)
        )
        if not engine_available(current_engine):
            log.info("ASR engine %s is unavailable; switching to sherpa", current_engine)
            current_engine = DEFAULT_ASR_ENGINE
            saved["asr_engine"] = current_engine
            saved.setdefault(
                "sherpa_model", config["asr"].get("sherpa_model", DEFAULT_SHERPA_MODEL)
            )
            _save_settings(saved)
        missing = get_missing_models(
            current_engine,
            asr_cache_model(
                current_engine, saved, config["asr"].get("model_size", "medium")
            ),
            saved.get("hub", "ms"),
        )
        if missing:
            log.info(f"Missing models: {[m['name'] for m in missing]}")
            dlg = ModelDownloadDialog(
                missing,
                hub=saved.get("hub", "ms"),
                proxy=saved.get("download_proxy", "system"),
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                asr_missing = any(m.get("type") != "silero-vad" for m in missing)
                if asr_missing:
                    whisper_model = saved.get(
                        "whisper_model_size", config["asr"]["model_size"]
                    )
                    funasr_model = saved.get(
                        "funasr_model",
                        config["asr"].get("funasr_model", DEFAULT_FUNASR_MODEL),
                    )
                    patch = suggest_fallback_asr_engine(
                        current_engine,
                        hub=saved.get("hub", "ms"),
                        whisper_model=whisper_model,
                        funasr_model=funasr_model,
                    )
                    if patch:
                        saved.update(patch)
                        _save_settings(saved)
                        log.info(
                            "Model download was not completed; "
                            f"falling back to {patch.get('asr_engine')}"
                        )
                    else:
                        log.info(
                            "Model download was not completed and no cached "
                            "ASR engine is available"
                        )
                else:
                    log.info("Silero download was not completed; continuing startup")

    log_window = LogWindow()
    log_handler = log_window.get_handler()
    logging.getLogger().addHandler(log_handler)

    overlay = SubtitleOverlay()
    if saved:
        if saved.get("style"):
            overlay.apply_style(saved["style"])
        overlay.set_models(saved.get("models", []), saved.get("active_model", 0))
        overlay.set_target_language(saved.get("target_language", "zh"))
        overlay.set_source_language(saved.get("asr_language", "auto"))
        overlay.restore_geometry(
            saved.get("overlay_x"), saved.get("overlay_y"),
            saved.get("overlay_w"), saved.get("overlay_h"),
        )
    overlay.show()
    app.processEvents()

    panel = ControlPanel(config, saved_settings=saved)

    subwin_cfg = (saved or {}).get("subtitle_mode")
    subwin = SubtitleWindow(subwin_cfg)
    subwin_was_enabled = (subwin_cfg or {}).get("enabled", False)

    live_trans = LiveTranslateApp(config)
    live_trans.set_overlay(overlay)
    live_trans.set_subtitle_window(subwin)
    live_trans.set_panel(panel)

    def _deferred_init():
        # Start the saved translator before ASR enters its nested event loop.
        active_model = panel.get_active_model()
        if active_model:
            live_trans._target_language = panel.get_settings().get("target_language", "zh")
            live_trans._on_model_changed(active_model)
        panel._apply_settings()
        if asr_migrated:
            overlay.notify(t("asr_migrated_title"), t("asr_migrated_body"), True)
        models = panel.get_settings().get("models", [])
        active_idx = panel.get_settings().get("active_model", 0)
        overlay.set_models(models, active_idx)
        target = panel.get_settings().get("target_language", "zh")
        overlay.set_target_language(target)
        asr_lang = panel.get_settings().get("asr_language", "auto")
        overlay.set_source_language(asr_lang)
        style = panel.get_settings().get("style")
        if style:
            overlay.apply_style(style)
        live_trans.apply_obs_settings(panel.get_settings().get("subtitle_mode") or {})
        # The first ASR load waits in a nested event loop inside _apply_settings; a modal
        # dialog opened before it returns would keep the pipeline from activating.
        QTimer.singleShot(300, _after_start)

    QTimer.singleShot(100, _deferred_init)

    def _after_start():
        from paths import app_version

        if first_run_local:
            panel.install_local_model()
        version = app_version()
        last = panel.get_settings().get("last_version")
        if version and version != last:
            panel.update_settings({"last_version": version})
            if last:
                from dialogs import show_whats_new

                show_whats_new(version)

    overlay.cleared.connect(live_trans.clear_subtitles)

    tray = TrayIcon(_app_icon)
    tray.bind_overlay(overlay)

    _is_running = [True]

    def on_start():
        try:
            live_trans.start()
            overlay.set_running(True)
            _is_running[0] = True
            tray.set_paused(False)
        except Exception as e:
            log.error(f"Start error: {e}", exc_info=True)

    def on_pause():
        live_trans.pause()
        overlay.set_running(False)
        _is_running[0] = False
        tray.set_paused(True)

    def on_resume():
        live_trans.resume()
        overlay.set_running(True)
        _is_running[0] = True
        tray.set_paused(False)

    def on_toggle_pause():
        if _is_running[0]:
            on_pause()
        else:
            on_resume()

    tray.pause_toggled.connect(lambda _paused: on_toggle_pause())

    _hide_notified = [False]

    def _set_overlay_visible(visible):
        if not visible:
            overlay.hide()
            if not _hide_notified[0]:
                _hide_notified[0] = True
                tray.showMessage(
                    "LiveTranslate",
                    t("tray_hide_hint"),
                    QSystemTrayIcon.MessageIcon.Information,
                    3000,
                )
        else:
            overlay.show()
            overlay.raise_()
        tray.set_overlay_visible(visible)

    def on_toggle_overlay():
        _set_overlay_visible(not overlay.isVisible())

    tray.overlay_toggled.connect(_set_overlay_visible)

    def on_second_launch():
        if not overlay.isVisible():
            on_toggle_overlay()
        overlay.raise_()
        overlay.activateWindow()

    instance.activated.connect(on_second_launch)

    def _save_overlay_pos():
        pos = overlay.pos()
        size = overlay.size()
        panel.update_settings({
            "overlay_x": pos.x(), "overlay_y": pos.y(),
            "overlay_w": size.width(), "overlay_h": size.height(),
        })

    overlay.position_changed.connect(_save_overlay_pos)

    _subwin_on = [False]

    def _save_subwin_state():
        sm = dict(panel.get_settings().get("subtitle_mode") or {})
        sm["enabled"] = subwin.isVisible()
        pos = subwin.saved_position()
        sm["window_x"] = pos.x()
        sm["window_y"] = pos.y()
        subwin._settings["window_x"] = pos.x()
        subwin._settings["window_y"] = pos.y()
        panel.update_subtitle_position(pos.x(), pos.y())
        panel.update_settings({"subtitle_mode": sm})

    _subwin_notified = [False]

    def on_toggle_subwin(checked):
        _subwin_on[0] = checked
        tray.set_subtitle_visible(checked)
        if checked:
            subwin.show()
            subwin.raise_()
            if not _subwin_notified[0]:
                _subwin_notified[0] = True
                tray.showMessage(
                    "LiveTranslate",
                    t("subwin_drag_hint"),
                    QSystemTrayIcon.MessageIcon.Information,
                    3000,
                )
        else:
            subwin.hide()
        overlay.set_subtitle_checked(checked)
        _save_subwin_state()

    tray.subtitle_toggled.connect(on_toggle_subwin)
    subwin.position_changed.connect(_save_subwin_state)

    def _on_subwin_closed():
        _subwin_on[0] = False
        tray.set_subtitle_visible(False)
        overlay.set_subtitle_checked(False)
        _save_subwin_state()

    subwin.window_closed.connect(_on_subwin_closed)

    if subwin_was_enabled:
        on_toggle_subwin(True)

    _subwin_init = panel.get_settings().get("subtitle_mode") or {}
    tray.set_subtitle_click_through(bool(_subwin_init.get("click_through", False)))

    def on_toggle_subwin_ct(checked):
        subwin.set_click_through(checked)
        sm = dict(panel.get_settings().get("subtitle_mode") or {})
        sm["click_through"] = checked
        panel.update_subtitle_settings(sm)
        panel.update_settings({"subtitle_mode": sm})

    tray.subtitle_click_through_toggled.connect(on_toggle_subwin_ct)

    def _on_overlay_subtitle_toggle():
        on_toggle_subwin(not _subwin_on[0])

    overlay.subtitle_toggled.connect(_on_overlay_subtitle_toggle)

    def _on_panel_subtitle_changed(s):
        subwin.apply_settings(s)
        tray.set_subtitle_click_through(bool(s.get("click_through", False)))
        live_trans.apply_obs_settings(s)

    panel.subtitle_settings_changed.connect(_on_panel_subtitle_changed)

    def _on_reset_positions():
        screen = QApplication.primaryScreen()
        geo = screen.availableGeometry()
        subwin.move(100, 100)
        _save_subwin_state()
        ow, oh = overlay.width(), overlay.height()
        overlay.move(geo.right() - ow - 50, geo.bottom() - oh - 100)
        _save_overlay_pos()

    panel.reset_positions.connect(_on_reset_positions)

    def _bring_up(window):
        window.show()
        window.raise_()
        window.activateWindow()

    def on_toggle_panel():
        if panel.isVisible():
            panel.hide()
        else:
            _bring_up(panel)

    tray.settings_requested.connect(lambda: _bring_up(panel))
    tray.log_requested.connect(lambda: _bring_up(log_window))

    def _refresh_tray():
        settings = panel.get_settings()
        tray.set_models(settings.get("models", []), settings.get("active_model", 0))
        tray.set_overlay_visible(overlay.isVisible())

    tray.refresh_requested.connect(_refresh_tray)
    tray.model_selected.connect(panel.set_active_model)

    def on_overlay_model_switch(index):
        panel.set_active_model(index)

    tray.set_target_language(panel.get_settings().get("target_language", "zh"))

    def _on_tray_lang_switch(lang_code):
        overlay.set_target_language(lang_code)
        live_trans._on_target_language_changed(lang_code)

    tray.target_language_selected.connect(_on_tray_lang_switch)

    def _on_panel_target_lang(lang_code):
        overlay.set_target_language(lang_code)
        live_trans._on_target_language_changed(lang_code)
        tray.set_target_language(lang_code)

    panel.target_language_changed.connect(_on_panel_target_lang)

    tray.set_source_language(panel.get_settings().get("asr_language", "auto"))

    def _on_tray_asr_lang(code):
        live_trans._set_asr_language(code)
        panel.set_asr_language(code)
        tray.set_source_language(code)

    tray.export_requested.connect(lambda mode: overlay.export_messages(mode, parent=panel))

    _quitting = [False]

    def on_quit(after=None):
        """Shut down; ``after`` runs once every child process has exited."""
        if _quitting[0]:
            return
        _quitting[0] = True
        instance.stop_listening()
        overlay.flush_pending()
        panel.flush_pending()
        # stop() can wait on ASR and in-flight translations; hide everything first
        for window in (overlay, subwin, panel, log_window):
            window.hide()
        tray.hide()
        app.processEvents()
        live_trans.stop()
        instance.release()
        if after is not None:
            try:
                after()
            except Exception:
                log.exception("Post-quit action failed")
        app.quit()

    tray.quit_requested.connect(lambda: on_quit())
    panel.quit_requested.connect(on_quit)

    overlay.settings_requested.connect(on_toggle_panel)
    overlay.target_language_changed.connect(live_trans._on_target_language_changed)

    def _on_overlay_source_lang(code):
        _on_tray_asr_lang(code)
        overlay.set_source_language(code)

    def _on_panel_asr_lang_changed(code):
        overlay.set_source_language(code)
        tray.set_source_language(code)

    overlay.source_language_changed.connect(_on_overlay_source_lang)
    tray.source_language_selected.connect(_on_overlay_source_lang)
    panel.asr_language_changed.connect(_on_panel_asr_lang_changed)
    overlay.model_switch_requested.connect(on_overlay_model_switch)
    overlay.start_requested.connect(on_resume)
    overlay.stop_requested.connect(on_pause)
    overlay.hide_requested.connect(on_toggle_overlay)
    overlay.quit_requested.connect(lambda: on_quit())

    def _on_anki_requested(word, sentence, translation, ts):
        import anki

        settings = panel.get_settings()

        def _work():
            try:
                anki.add_card(settings, word, sentence, translation, ts)
                overlay.notify(t("anki_added"), word or sentence[:40], True)
            except anki.AnkiError as e:
                log.warning(f"Anki: {e}")
                overlay.notify(t("anki_failed"), str(e), False)

        threading.Thread(target=_work, daemon=True).start()

    overlay.anki_requested.connect(_on_anki_requested)

    tray.show()

    def _on_memory_warning(rss_mb: float):
        tray.showMessage(
            "LiveTranslate",
            t("mem_warning_msg").format(rss=int(rss_mb)),
            QSystemTrayIcon.MessageIcon.Warning,
            10000,
        )

    mem_warning_relay = _MemoryWarningRelay(_on_memory_warning)
    live_trans.set_memory_warning_callback(mem_warning_relay.fired.emit)

    QTimer.singleShot(500, on_start)

    signal.signal(signal.SIGINT, lambda *_: on_quit())
    # Wake the interpreter periodically so SIGINT is handled during the Qt loop.
    timer = QTimer()
    timer.timeout.connect(lambda: None)
    timer.start(200)

    code = app.exec()
    # Do not wait for non-daemon pool threads of an abandoned hub download; run atexit hooks, then leave.
    atexit._run_exitfuncs()
    logging.shutdown()
    os._exit(code)


if __name__ == "__main__":
    import updater

    updater.bootstrap()
    if updater.handle_cli():
        raise SystemExit(0)
    main()
