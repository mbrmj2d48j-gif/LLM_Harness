"""Simple GUI chat client for a local Ollama model.

Standard library only (tkinter + urllib) — no third-party packages.
Settings are stored in bench_settings.json, which lives next to this file.

The whole app is a single window: SIM memory and settings are pages inside
the main window (with Back/Done buttons), and the post-answer rating prompt
is a compact inline bar at the bottom of the chat — no pop-ups, and the
response stays fully readable.

Multi-file project mode is ALWAYS ON in this client: every chat turn runs
the project-scoped file-tool loop from multi_file_mode.py (list/read/search/
write/replace/batch edit/run_python/run_javascript) against an active project
folder. Conversation transcripts are persisted beside the harness but never
restored automatically.

Run:  py -3 gui.py   (or double-click launch.bat)
"""
import json
import os
import queue
import shutil
import threading
import tkinter as tk
import urllib.request
from datetime import datetime
from tkinter import filedialog, messagebox, scrolledtext, ttk

from multi_file_mode import (
    TOOL_DEFINITIONS,
    _execute_tool,
    _materialize_tool_calls,
    _merge_streamed_tool_calls,
    _persist_session,
    _project_system_prompt,
    load_project_state,
    start_project_mode,
)
from ollama_client import (
    configure_ollama_host,
    is_connection_error,
    iter_ollama_lines,
    OLLAMA_REQUEST_LOCK,
    ollama_base,
    server_status,
    show_url,
    call_ollama_nonstream,
)
from sim_memory import (
    load_sim_entries,
    retrieve_sim_lessons,
    run_sim_retrospective,
)
from paths import (BASE_DIR, SETTINGS_FILE, MULTI_FILE_STATE_FILE,
                   MULTI_FILE_DATA_DIR)

DEFAULTS = {
    "model": "hf.co/ajgazin/Swift-1.5-Qwen3.8-27B-Uncensored-Dynamic-MTP-GGUF:UD-Q3_K_XL",
    # Base URL of the Ollama server (the `ollama serve` process, usually in an
    # admin CMD window). Leave as-is for the standard local endpoint; set a
    # custom host/port here if your server listens elsewhere. The OLLAMA_HOST
    # environment variable also works and is checked before this value.
    "ollama_host": "http://localhost:11434",
    "num_ctx": 16384,
    "temperature": 0.55,
    "top_p": 0.90,
    "repeat_penalty": 1.08,
    "num_predict": -1,
    "system_prompt": (
        "You are a helpful, sharp assistant skilled in precise technical "
        "logic and engaging writing. For coding tasks, prioritize complete, "
        "working, maintainable solutions. Avoid unnecessary rewrites."
    ),
    "sim_enabled": True,
    "show_thinking": True,
    "sim_retrospective_tokens": 650,
    "sim_max_injected_lessons": 5,
    "sim_max_injected_chars": 3200,
    "night_mode": False,
    "continuous_loop_mode": False,
}


def load_cfg():
    cfg = dict(DEFAULTS)
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if isinstance(saved, dict):
            cfg.update(saved)
    except Exception:
        pass
    return cfg


def save_cfg(cfg):
    tmp = SETTINGS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    os.replace(tmp, SETTINGS_FILE)


# ----------------------------------------------------------------- themes --
# Day/night palettes. Every widget is recoloured from these two dicts by
# ChatApp.apply_theme(), so a single toggle restyles the whole window.
DAY_PALETTE = {
    "bg": "#f0f0f0",          # window / frame background
    "fg": "#1a1a1a",          # default text
    "user": "#0b5394",        # chat: user lines
    "muted": "#777777",       # chat: headers / separators / system notes
    "thinking_fg": "#6f8296",  # chat: thinking stream text
    "thinking_bg": "#eef2f6",  # chat: thinking stream background
    "tool": "#2e6b34",        # chat: file-tool lines
    "panel": "#f0e6c8",       # inline rating bar + its note field
    "text_bg": "#ffffff",     # generic Text widgets (settings, SIM)
    "chat_bg": "#ffffff",     # the main chat area
    "border": "#c8ccd0",      # scrollbar edges
    "indicator_bg": "#ffffff", # checkbox / radio indicator interior
}
NIGHT_PALETTE = {
    "bg": "#1e1e1e",
    "fg": "#dcdcdc",
    "user": "#7fb3ff",
    "muted": "#9a9a9a",
    "thinking_fg": "#8fa3b5",
    "thinking_bg": "#232a31",
    "tool": "#8fbf6a",
    "panel": "#3a3524",
    "text_bg": "#252525",
    "chat_bg": "#191919",
    "border": "#4a4a4a",
    "indicator_bg": "#303030",
}


_MODEL_INFO_CACHE = {}


def fetch_model_info(model):
    """Fetch model metadata from Ollama's /api/show (cached per host/model).

    Returns a dict with the raw keys we need (layer counts for the
    GPU/CPU split), or None if Ollama is unreachable / model unknown.
    """
    if not model:
        return None
    cache_key = (ollama_base(), model)
    cached = _MODEL_INFO_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        request = urllib.request.Request(
            show_url(),
            data=json.dumps({"name": model}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with OLLAMA_REQUEST_LOCK:
            with urllib.request.urlopen(request, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
        info = {
            key: data.get(key)
            for key in ("general.n_gpu_layers", "general.n_gpu",
                        "general.num_layer")
            if key in data
        }
        _MODEL_INFO_CACHE[cache_key] = info
        return info
    except Exception:
        return None


def gpu_cpu_split(model):
    """Return (gpu_pct, cpu_pct) from Ollama's layer offload info, or None."""
    info = fetch_model_info(model)
    if not info:
        return None
    n_gpu = info.get("general.n_gpu_layers")
    total = info.get("general.num_layer")
    if not isinstance(n_gpu, int) or not isinstance(total, int) or total <= 0:
        return None
    gpu_pct = max(0.0, min(100.0, 100.0 * n_gpu / total))
    return (gpu_pct, 100.0 - gpu_pct)


def is_recoverable_stream_failure(exc):
    """Return True for context exhaustion and interrupted/server-failed streams.

    Deliberately excludes an Ollama server that is simply offline/refusing new
    connections: condensation cannot run until that server is available again.
    """
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code >= 500:
        return True
    name = type(exc).__name__.lower()
    message = f"{name}: {exc}".lower()
    if any(term in message for term in (
            "connection refused", "actively refused", "failed to establish",
            "cannot connect", "can't connect", "no connection could be made")):
        return False
    context_terms = (
        "context length", "context window", "context limit", "maximum context",
        "context size", "num_ctx", "prompt is too long", "prompt too long",
        "input length", "token limit", "exceeds the available context",
        "context checkpoint", "maximum number of tokens",
    )
    stream_terms = (
        "internal server error", "server error", "http error 5", "status code 5",
        "remote end closed", "remotedisconnected", "incompleteread",
        "incomplete read", "connection reset", "connection aborted",
        "broken pipe", "timed out", "unexpected eof", "unexpected end of",
        "stream ended before", "stream disconnected", "chunkedencodingerror",
    )
    return (any(term in message for term in context_terms + stream_terms)
            or name in {"remotedisconnected", "incompleteread"})


def format_stats_line(stats):
    """Format a stats dict from Ollama's done message into one display line."""
    parts = []
    tokens = stats.get("eval_count") if stats else None
    speed = None
    if isinstance(tokens, (int, float)) and tokens > 0:
        parts.append(f"{int(tokens):,} tokens")
        duration = stats.get("eval_duration")
        if isinstance(duration, (int, float)) and duration > 0:
            speed = tokens / (duration / 1_000_000_000.0)
    if speed is not None:
        parts.append(f"{speed:.1f} tok/s")
    split = stats.get("split") if stats else None
    if split:
        gpu_pct, cpu_pct = split
        parts.append(f"GPU {gpu_pct:.0f}% / CPU {cpu_pct:.0f}%")
    return " · ".join(parts) if parts else ""


class ChatApp:
    def __init__(self, root):
        self.root = root
        self.cfg = load_cfg()
        # Point all Ollama calls at the configured server (the `ollama serve`
        # process, usually running in an elevated/admin CMD window). The
        # OLLAMA_HOST environment variable takes precedence over this setting.
        host = None if os.environ.get("OLLAMA_HOST") else self.cfg.get("ollama_host")
        configure_ollama_host(host)
        self.q = queue.Queue()
        self.busy = False
        self.stop_event = threading.Event()
        self._response = None
        self._in_thinking = False    # tracks the thinking block for layout
        self.pending_rating = None   # (prompt, response) awaiting a rating
        self._settings_probe_seq = 0  # guards against stale probe results
        self.context_used = 0
        self._auto_continue_pending = False

        # Project selection persists, but conversation history is deliberately
        # instance-local. Preserve the previous JSON transcript as an archive
        # for manual Load Memory, then start this instance with empty history.
        self.project_session = load_project_state()
        if self.project_session:
            had_history = bool(self.project_session.get("history"))
            archived = self._archive_previous_transcript(self.project_session)
            self.project_session["history"] = []
            self.project_session["state"]["history"] = []
            if had_history and archived:
                _persist_session(self.project_session)
        if not self.project_session:
            try:
                self.project_session = start_project_mode(BASE_DIR)
            except Exception as exc:
                print(f"[GUI] Could not start project mode: {exc}")

        root.title("Ollama Chat (GUI)")
        root.geometry("860x620")
        root.minsize(560, 400)

        # --- top bar ------------------------------------------------------
        top = tk.Frame(root)
        top.pack(fill="x", padx=8, pady=(8, 4))
        self.model_label = tk.Label(top, text=self.cfg["model"], anchor="w")
        self.model_label.pack(side="left", fill="x", expand=True)
        self.night_btn = tk.Button(
            top, text="Night: off", command=self._toggle_night)
        self.night_btn.pack(side="right", padx=2)
        tk.Button(top, text="Project...", command=self.open_project)\
            .pack(side="right", padx=2)
        tk.Button(top, text="SIM...", command=self.open_sim)\
            .pack(side="right", padx=2)
        tk.Button(top, text="Settings...", command=self.open_settings)\
            .pack(side="right", padx=2)
        tk.Button(top, text="Clear chat", command=self.clear_chat)\
            .pack(side="right", padx=2)

        # --- page container (all screens live here; no pop-ups) -----------
        self.page_container = tk.Frame(root)
        self.page_container.pack(fill="both", expand=True)
        self.pages = {}
        self.current_page = None

        self._build_chat_page()
        self._build_project_page()
        self._build_sim_page()
        self._build_settings_page()

        # --- status bar -----------------------------------------------------
        self.status = tk.Label(root, text="Ready.", anchor="w", relief="sunken")
        self.status.pack(fill="x", side="bottom")

        self.entry.bind("<Return>", lambda e: self.send())
        self.entry.focus_set()

        self.log(
            f"Ollama endpoint: {ollama_base()}\n"
            f"Model: {self.cfg['model']}\n"
            "Type a message and press Send.\n\n",
            "sys",
        )
        self.show_page("chat")
        self.apply_theme()
        # Non-blocking startup probe: if the admin-CMD `ollama serve` is not up
        # yet, tell the user exactly what to do without freezing the window.
        root.after(150, self._probe_server_on_start)
        root.after(60, self.poll_queue)

    def _probe_server_on_start(self):
        """Background-check Ollama reachability once at startup."""
        threading.Thread(target=self._startup_probe_worker, daemon=True).start()

    def _startup_probe_worker(self):
        status = server_status(timeout=3)
        if status["reachable"]:
            self.q.put(("server_ok", ollama_base()))
        else:
            self.q.put(("server_down", status.get("detail", "")))

    # ------------------------------------------------------------- pages --
    def _build_chat_page(self):
        page = tk.Frame(self.page_container)
        self.pages["chat"] = page

        self.chat = scrolledtext.ScrolledText(
            page, wrap="word", state="disabled",
            font=("Consolas", 10), relief="flat", borderwidth=2,
        )
        self.chat.pack(fill="both", expand=True, padx=8, pady=4)
        self.chat.tag_configure("user", foreground="#0b5394")
        self.chat.tag_configure("ai", foreground="#1a1a1a")
        self.chat.tag_configure(
            "think_header", foreground="#7c6a4d",
            font=("Consolas", 10, "bold"), spacing1=8, spacing2=2)
        self.chat.tag_configure(
            "thinking", foreground="#6f8296",
            font=("Consolas", 9, "italic"), lmargin1=14, lmargin2=14,
            background="#eef2f6")
        self.chat.tag_configure("sep", foreground="#c8ccd0")
        self.chat.tag_configure("tool", foreground="#2e6b34")
        self.chat.tag_configure("sys", foreground="#777777")

        # --- inline rating bar (hidden until a response finishes) --------
        self.rating_bar = tk.Frame(page, relief="solid", borderwidth=1,
                                   background="#f0e6c8")
        rrow1 = tk.Frame(self.rating_bar, background="#f0e6c8")
        rrow1.pack(fill="x", padx=8, pady=(4, 0))
        tk.Label(rrow1, text="How well did the generated program work?",
                 anchor="w", background="#f0e6c8").pack(side="left")
        self.rating_var = tk.StringVar()
        for value, label in ((4, "Perfect"), (3, "Almost there"),
                             (2, "Mostly broken"), (1, "Didn't run")):
            tk.Radiobutton(rrow1, text=label, value=str(value),
                           variable=self.rating_var, background="#f0e6c8",
                           activebackground="#f0e6c8").pack(
                               side="left", padx=(10, 0))

        rrow2 = tk.Frame(self.rating_bar, background="#f0e6c8")
        rrow2.pack(fill="x", padx=8, pady=(2, 4))
        self.rating_note = tk.Entry(rrow2)
        self.rating_note.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.rating_note.insert(0, "Optional note: what worked or failed?")
        self.rating_note.bind("<FocusIn>", self._rating_note_focus_in)
        tk.Button(rrow2, text="Save rating", command=self.save_rating)\
            .pack(side="right")
        tk.Button(rrow2, text="Skip", command=self.skip_rating)\
            .pack(side="right", padx=6)

        # Lightweight context meter: updated from Ollama's prompt_eval_count
        # after each request; no polling or repeated tokenization.
        context_row = tk.Frame(page)
        context_row.pack(fill="x", padx=8, pady=(3, 0))
        self.context_label = tk.Label(context_row, text="Context: waiting for usage data",
                                      anchor="w", width=31)
        self.context_label.pack(side="left")
        style = ttk.Style()
        style.configure("Context.Horizontal.TProgressbar", background="#4a90e2")
        style.configure("Context.Warn.Horizontal.TProgressbar", background="#d69e2e")
        style.configure("Context.Red.Horizontal.TProgressbar", background="#c53030")
        self.context_bar = ttk.Progressbar(
            context_row, orient="horizontal", mode="determinate", maximum=100,
            style="Context.Horizontal.TProgressbar")
        self.context_bar.pack(side="left", fill="x", expand=True, padx=(6, 0))

        memory_row = tk.Frame(page)
        memory_row.pack(fill="x", padx=8, pady=(3, 0))
        self.condense_btn = tk.Button(
            memory_row, text="Condense chat", command=self.condense_chat)
        self.condense_btn.pack(side="left")
        self.load_memory_btn = tk.Button(
            memory_row, text="Load memory", command=self.load_memory)
        self.load_memory_btn.pack(side="left", padx=(6, 0))
        self.continuous_loop_var = tk.BooleanVar(
            value=bool(self.cfg.get("continuous_loop_mode", False)))
        self.continuous_loop_check = tk.Checkbutton(
            memory_row, text="Continuous Loop Mode",
            variable=self.continuous_loop_var,
            command=self._toggle_continuous_loop)
        self.continuous_loop_check.pack(side="left", padx=(10, 0))

        bottom = tk.Frame(page)
        bottom.pack(fill="x", padx=8, pady=(4, 6))
        self.entry = tk.Entry(bottom, font=("Consolas", 10))
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.send_btn = tk.Button(bottom, text="Send", command=self.send)
        self.send_btn.pack(side="right")
        self.stop_btn = tk.Button(bottom, text="Stop", command=self.stop,
                                  state="disabled")
        self.stop_btn.pack(side="right", padx=6)

    # ---------------------------------------------------------- project --
    def _build_project_page(self):
        page = tk.Frame(self.page_container)
        self.pages["project"] = page

        body = tk.Frame(page)
        body.pack(fill="both", expand=True, padx=10, pady=10)

        info = tk.Frame(body, relief="solid", borderwidth=1, background="#eef2f6")
        info.pack(fill="x", pady=(0, 8))
        self.project_info = tk.Label(info, text="", anchor="w", justify="left",
                                     background="#eef2f6", padx=8, pady=6)
        self.project_info.pack(fill="both", expand=True)

        hint = tk.Label(
            body, anchor="w", justify="left",
            text=("Multi-file project mode is ALWAYS ON in this client. Every "
                  "chat turn runs the file-tool loop (list / read / search / "
                  "write / replace / batch edit / run_python / run_javascript) "
                  "against the active project folder shown above.\n\n"
                  "The conversation JSON is still saved beside the harness, "
                  "but it is NOT restored automatically on startup. Use "
                  "Load memory to bring an older transcript into a new chat."))
        hint.pack(fill="x")

        buttons = tk.Frame(page)
        buttons.pack(fill="x", padx=10, pady=(0, 10))
        tk.Button(buttons, text="Back to chat", command=self.back_to_chat)\
            .pack(side="left")
        tk.Button(buttons, text="Choose project folder...",
                  command=self.choose_project_folder)\
            .pack(side="right", padx=4)

    def _project_info_text(self):
        session = self.project_session
        if not session:
            return "No active project. Chat is disabled until a folder is chosen."
        root = str(session["root"])
        history = session.get("history", []) or []
        lines = [f"Active project root:\n{root}",
                 f"Active conversation messages: {len(history)}"]
        state_file = "multi_file_state.json (beside the harness)"
        lines.append(f"State file: {state_file}")
        return "\n".join(lines)

    def refresh_project_page(self):
        self.project_info.configure(text=self._project_info_text())

    def open_project(self):
        if self.busy:
            self.set_status("Wait for the current response to finish.")
            return
        self.refresh_project_page()
        self.show_page("project")

    def choose_project_folder(self):
        folder = filedialog.askdirectory(
            title="Choose the project folder for multi-file mode",
            initialdir=str(self.project_session["root"])
            if self.project_session else BASE_DIR)
        if not folder:
            return
        if self.project_session and self.project_session.get("history"):
            if not self._archive_previous_transcript(self.project_session):
                messagebox.showerror(
                    "Could not preserve current memory",
                    "The current transcript could not be archived, so the project was not switched.",
                    parent=self.root)
                return
        try:
            self.project_session = start_project_mode(folder)
        except Exception as exc:
            self.set_status(f"Could not switch project: {exc}")
            return
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self.refresh_project_page()
        self.log(f"\n[PROJECT] Multi-file mode now active for:\n"
                 f"{self.project_session['root']}\n\n", "sys")
        self.set_status("Project folder switched; transcript reset.")

    def _rating_note_focus_in(self, event=None):
        # Clear the placeholder hint when the user starts typing a note.
        if self.rating_note.get().startswith("Optional note:"):
            self.rating_note.delete(0, "end")

    def _build_sim_page(self):
        page = tk.Frame(self.page_container)
        self.pages["sim"] = page

        body = tk.Frame(page)
        body.pack(fill="both", expand=True, padx=10, pady=10)

        self.sim_status_text = tk.Text(body, height=5, wrap="word",
                                       state="disabled")
        self.sim_status_text.pack(fill="x")

        self.sim_recent = scrolledtext.ScrolledText(body, height=10,
                                                    wrap="word",
                                                    state="disabled")
        self.sim_recent.pack(fill="both", expand=True, pady=(8, 0))

        buttons = tk.Frame(page)
        buttons.pack(fill="x", padx=10, pady=(0, 10))
        tk.Button(buttons, text="Back to chat", command=self.back_to_chat)\
            .pack(side="left")
        tk.Button(buttons, text="Refresh", command=self.refresh_sim_page)\
            .pack(side="right", padx=4)
        tk.Button(buttons, text="Enable/Disable SIM",
                  command=self.toggle_sim_enabled).pack(side="right", padx=4)

    def _build_settings_page(self):
        page = tk.Frame(self.page_container)
        self.pages["settings"] = page

        # The settings form is taller than the default window, so it lives in
        # a scrollable body: everything (including Save & Done) stays visible
        # and reachable at any window size — no need to resize to save.
        outer = tk.Frame(page)
        outer.pack(fill="both", expand=True, padx=10, pady=(10, 4))

        self.settings_canvas = tk.Canvas(outer, highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient="vertical",
                            command=self.settings_canvas.yview)
        self.settings_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.settings_canvas.pack(side="left", fill="both", expand=True)

        body = tk.Frame(self.settings_canvas)
        self._settings_body_window = self.settings_canvas.create_window(
            (0, 0), window=body, anchor="nw")
        body.columnconfigure(1, weight=1)

        def on_body_configure(event):
            # Keep the canvas viewport in sync with the form's real height.
            self.settings_canvas.configure(
                scrollregion=self.settings_canvas.bbox("all"))

        body.bind("<Configure>", on_body_configure)

        def on_canvas_configure(event):
            # Stretch the form to fill the canvas width on resize.
            self.settings_canvas.itemconfigure(
                self._settings_body_window, width=event.width)

        self.settings_canvas.bind("<Configure>", on_canvas_configure)

        # Mouse-wheel scrolling while the pointer is over the form.
        def on_mousewheel(event):
            delta = -1 if event.delta > 0 else 1
            self.settings_canvas.yview_scroll(delta, "units")

        self.settings_canvas.bind(
            "<Enter>", lambda e: self.settings_canvas.bind_all(
                "<MouseWheel>", on_mousewheel))
        self.settings_canvas.bind(
            "<Leave>", lambda e: self.settings_canvas.unbind_all(
                "<MouseWheel>"))

        self.settings_fields = {}

        def add_row(parent, label, key, row):
            tk.Label(parent, text=label).grid(
                row=row, column=0, sticky="w", pady=4)
            entry = tk.Entry(parent)
            entry.grid(row=row, column=1, sticky="ew", pady=4)
            self.settings_fields[key] = entry

        # Ollama server section leads the page: this client is designed to talk
        # to an `ollama serve` process started separately (typically in an
        # elevated/admin CMD window), so its address and live status are the
        # first thing worth showing.
        tk.Label(body, text="Ollama server:", foreground="#2e6b34").grid(
            row=0, column=0, sticky="nw", pady=(8, 2))
        add_row(body, "Server address (host:port):", "ollama_host", 1)
        self.settings_server_status = tk.Label(
            body, text="", anchor="w", justify="left")
        self.settings_server_status.grid(row=2, column=0, columnspan=2,
                                        sticky="w", pady=(0, 4))

        add_row(body, "Model:", "model", 3)
        add_row(body, "Context (num_ctx):", "num_ctx", 4)
        add_row(body, "Temperature:", "temperature", 5)
        add_row(body, "Top P:", "top_p", 6)
        add_row(body, "Repeat penalty:", "repeat_penalty", 7)
        add_row(body, "Max output tokens (-1 = unlimited):", "num_predict", 8)

        tk.Label(body, text="System prompt:").grid(
            row=9, column=0, sticky="nw", pady=(8, 2))
        self.settings_sp = tk.Text(body, height=6, wrap="word")
        self.settings_sp.grid(row=10, column=0, columnspan=2,
                              sticky="ew", pady=(0, 4))

        tk.Label(body, text="SIM (engineering memory):").grid(
            row=11, column=0, sticky="nw", pady=(8, 2))
        self.settings_sim_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            body, text="Enabled — inject lessons and ask for ratings after "
                       "each answer",
            variable=self.settings_sim_var, anchor="w").grid(
            row=12, column=0, columnspan=2, sticky="w")
        add_row(body, "SIM retrospective output tokens:",
                "sim_retrospective_tokens", 13)
        add_row(body, "SIM max lessons injected per prompt:",
                "sim_max_injected_lessons", 14)
        add_row(body, "SIM max lesson characters injected per prompt:",
                "sim_max_injected_chars", 15)

        self.settings_thinking_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            body, text="Show thinking stream — display the model's "
                       "reasoning (thinking) content inline before each answer",
            variable=self.settings_thinking_var, anchor="w").grid(
            row=16, column=0, columnspan=2, sticky="w")

        tk.Label(body, text="Multi-file project mode:",
                 foreground="#2e6b34").grid(
            row=17, column=0, sticky="nw", pady=(8, 2))
        tk.Label(body, anchor="w", justify="left",
                 text=("ALWAYS ON — every chat turn runs the file-tool loop "
                       "(list / read / search / write / replace / batch edit / "
                       "run_python / run_javascript) against the active project "
                       "folder. Use Project... in "
                       "the top bar to switch folders."))\
            .grid(row=18, column=0, columnspan=2, sticky="w")

        self.settings_error = tk.Label(page, text="", foreground="#a00000",
                                       anchor="w")
        self.settings_error.pack(fill="x", padx=12)

        # Button bar is pinned to the bottom of the page (outside the scroll
        # area), so Save & Done is always clickable without scrolling.
        buttons = tk.Frame(page)
        buttons.pack(fill="x", side="bottom", padx=10, pady=(4, 10))
        tk.Button(buttons, text="Back to chat", command=self.back_to_chat)\
            .pack(side="left")
        tk.Button(buttons, text="Save & Done", command=self.save_settings)\
            .pack(side="right", padx=4)

    def show_page(self, name):
        if name not in self.pages or name == self.current_page:
            return
        for pname, pframe in self.pages.items():
            if pname == name:
                pframe.pack(fill="both", expand=True)
            else:
                pframe.pack_forget()
        self.current_page = name

    def back_to_chat(self):
        self.show_page("chat")
        self.entry.focus_set()

    # ------------------------------------------------------------------ UI --
    def log(self, text, tag):
        self.chat.configure(state="normal")
        self.chat.insert("end", text, tag)
        self.chat.see("end")
        self.chat.configure(state="disabled")

    def set_status(self, text):
        self.status.configure(text=text)

    # ------------------------------------------------------------- theme --
    def apply_theme(self):
        """Recolor every widget (and the chat tags) for day/night mode."""
        night = bool(self.cfg.get("night_mode", False))
        pal = NIGHT_PALETTE if night else DAY_PALETTE
        bg = pal["bg"]

        self.root.configure(bg=bg)
        # Keep the top-bar toggle label in sync with the active mode.
        btn = getattr(self, "night_btn", None)
        if btn is not None:
            try:
                btn.configure(text="Night: on" if night else "Night: off")
            except tk.TclError:
                pass
        for widget in self.root.winfo_children():
            self._apply_theme_widget(widget, pal)

        # Chat text tags (colors are not inherited from the palette above).
        chat = getattr(self, "chat", None)
        if chat is not None:
            chat.configure(background=pal["chat_bg"], foreground=pal["fg"])
            chat.tag_configure("user", foreground=pal["user"])
            chat.tag_configure("ai", foreground=pal["fg"])
            chat.tag_configure(
                "think_header", foreground=pal["muted"],
                font=("Consolas", 10, "bold"), spacing1=8, spacing2=2)
            chat.tag_configure(
                "thinking", foreground=pal["thinking_fg"],
                font=("Consolas", 9, "italic"), lmargin1=14, lmargin2=14,
                background=pal["thinking_bg"])
            chat.tag_configure("sep", foreground=pal["muted"])
            chat.tag_configure("tool", foreground=pal["tool"])
            chat.tag_configure("sys", foreground=pal["muted"])

        # ttk widgets (scrollbars) need the themed style updated.
        style = ttk.Style()
        try:
            current = style.theme_use()
        except Exception:
            current = "default"
        for name in ("clam", "default"):
            if name == current:
                continue
            try:
                style.theme_use(name)
                style.configure("TScrollbar", background=pal["panel"],
                               troughcolor=bg, darkcolor=pal["border"],
                               lightcolor=pal["border"])
                style.theme_use(current)
                break
            except Exception:
                continue

    def _apply_theme_widget(self, widget, pal):
        """Recolor one widget and recurse into its children."""
        wtype = str(widget.winfo_class())
        bg = pal["bg"]
        fg = pal["fg"]
        try:
            if wtype in ("Toplevel", "Frame", "Label", "Button", "Checkbutton",
                         "Radiobutton", "Message"):
                widget.configure(background=bg)
                if wtype in ("Label", "Button", "Checkbutton", "Radiobutton",
                             "Message"):
                    widget.configure(foreground=fg)
                if wtype in ("Checkbutton", "Radiobutton"):
                    # Tk's native indicator is a separate surface; changing
                    # only the widget background leaves its circle/check low
                    # contrast in dark mode on Windows.
                    widget.configure(
                        selectcolor=pal["indicator_bg"],
                        activebackground=bg, activeforeground=fg,
                        highlightbackground=bg, highlightcolor=pal["user"])
            elif wtype == "Entry":
                # The rating note keeps its soft highlight; everything else
                # follows the theme background.
                if widget is getattr(self, "rating_note", None):
                    widget.configure(background=pal["panel"],
                                     foreground=fg, insertbackground=fg)
                else:
                    widget.configure(background=bg, foreground=fg,
                                     insertbackground=fg)
            elif wtype in ("Text",):
                widget.configure(background=pal["text_bg"], foreground=fg,
                                 insertbackground=fg)
            elif wtype == "Canvas":
                widget.configure(background=bg)
        except tk.TclError:
            pass  # widget may have been destroyed mid-pass
        for child in getattr(widget, "winfo_children", lambda: [])():
            self._apply_theme_widget(child, pal)

    def _toggle_continuous_loop(self):
        enabled = bool(self.continuous_loop_var.get())
        self.cfg["continuous_loop_mode"] = enabled
        save_cfg(self.cfg)
        self.set_status(
            "Continuous Loop Mode enabled: eligible interrupted streams will "
            "be condensed and continued automatically."
            if enabled else "Continuous Loop Mode disabled.")

    def _toggle_night(self):
        self.cfg["night_mode"] = not bool(self.cfg.get("night_mode", False))
        save_cfg(self.cfg)
        self.apply_theme()
        self.set_status(
            "Night mode on." if self.cfg["night_mode"] else "Day mode.")

    def set_busy(self, busy):
        self.busy = busy
        if busy:
            self.send_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
            self.entry.configure(state="disabled")
        else:
            self.send_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            self.entry.configure(state="normal")
            self.entry.focus_set()

    def clear_chat(self):
        if self.busy:
            return
        # The persisted tool transcript belongs to the project session and is
        # intentionally kept, so an interrupted multi-file task can be resumed
        # on the next turn. Only the visible chat resets here.
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self.set_status("Chat cleared (project transcript kept).")

    def stop(self):
        if not self.busy:
            return
        self.stop_event.set()
        stream = self._response
        if stream is not None:
            try:
                # Works for both a urllib response and the streaming
                # line iterator (closing it releases the socket).
                stream.close()
            except Exception:
                pass
        self.set_status("Stopping...")

    # ------------------------------------------------------ session memory --
    def _archive_previous_transcript(self, session):
        """Keep the prior JSON available for manual import without restoring it."""
        history = session.get("history", []) or []
        if not history:
            return True
        # Refresh the active snapshot before copying it; an older state file
        # must never be mistaken for a successful archive of current memory.
        if not _persist_session(session):
            return False
        if not os.path.isfile(MULTI_FILE_STATE_FILE):
            return False
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        archive = os.path.join(
            MULTI_FILE_DATA_DIR, f"multi_file_state_archive_{stamp}.json")
        try:
            shutil.copy2(MULTI_FILE_STATE_FILE, archive)
            print(f"[MEMORY] Previous transcript archived: {archive}")
            return True
        except OSError as exc:
            print(f"[MEMORY] Could not archive previous transcript: {exc}")
            return False

    def _set_context_usage(self, prompt_tokens, output_tokens=0):
        try:
            if prompt_tokens is None or int(prompt_tokens) <= 0:
                self.context_label.configure(text="Context: Ollama did not report prompt usage")
                return
            used = max(0, int(prompt_tokens) + int(output_tokens or 0))
        except (TypeError, ValueError):
            self.context_label.configure(text="Context: usage data unavailable")
            return
        limit = max(1, int(self.cfg.get("num_ctx", 1)))
        self.context_used = used
        pct = min(100.0, 100.0 * used / limit)
        self.context_bar.configure(value=pct)
        self.context_label.configure(
            text=f"Context: {used:,} / {limit:,} ({pct:.0f}%)")
        if pct >= 90:
            self.context_bar.configure(style="Context.Red.Horizontal.TProgressbar")
        elif pct >= 75:
            self.context_bar.configure(style="Context.Warn.Horizontal.TProgressbar")
        else:
            self.context_bar.configure(style="Context.Horizontal.TProgressbar")

    def load_memory(self):
        if self.busy:
            return
        if not self.project_session:
            self.set_status("Choose a project folder before loading memory.")
            return
        path = filedialog.askopenfilename(
            title="Load an older conversation JSON",
            initialdir=(MULTI_FILE_DATA_DIR if os.path.isdir(MULTI_FILE_DATA_DIR)
                       else BASE_DIR),
            filetypes=[("Harness memory JSON", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as stream:
                data = json.load(stream)
            history = data.get("history") if isinstance(data, dict) else None
            archived_root = data.get("project_root") if isinstance(data, dict) else None
            if not isinstance(history, list) or not history:
                raise ValueError("This JSON does not contain a conversation history.")
            if not all(isinstance(item, dict) and item.get("role") for item in history):
                raise ValueError("The JSON contains an invalid conversation message.")
        except Exception as exc:
            messagebox.showerror("Could not load memory", str(exc), parent=self.root)
            return

        if archived_root:
            try:
                archived_root = os.path.normcase(os.path.abspath(archived_root))
                active_root = os.path.normcase(os.path.abspath(self.project_session["root"]))
            except Exception:
                active_root = archived_root
            if archived_root != active_root and not messagebox.askyesno(
                    "Different project folder",
                    "This memory was created with a different project folder:\n\n"
                    f"{data.get('project_root')}\n\n"
                    "Load its conversation while keeping the currently selected project folder?",
                    parent=self.root):
                return

        current = self.project_session.get("history", []) or []
        if current and not messagebox.askyesno(
                "Replace current chat memory?",
                "Loading this archive will replace the current active conversation "
                "context. Its JSON transcript remains saved.", parent=self.root):
            return
        if current and not self._archive_previous_transcript(self.project_session):
            messagebox.showerror(
                "Could not preserve current memory",
                "The current transcript could not be archived, so it was not replaced.",
                parent=self.root)
            return
        self.project_session["history"] = history
        if not self._persist_active_history():
            self.project_session["history"] = current
            messagebox.showerror(
                "Could not save loaded memory",
                "The imported transcript could not be persisted. The previous active memory was restored.",
                parent=self.root)
            return
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self.log(f"[MEMORY LOADED] {os.path.basename(path)}\n"
                 f"Imported {len(history):,} conversation messages. "
                 "The model will receive this archive with your next prompt.\n\n", "sys")
        self.context_used = 0
        self.context_bar.configure(value=0)
        self.context_label.configure(text="Context: waiting for imported memory to be evaluated")
        self.refresh_project_page()
        self.set_status(f"Loaded {len(history):,} messages. Send a prompt to scan the memory.")

    def _persist_active_history(self):
        if not self.project_session:
            return False
        self.project_session["history"] = list(self.project_session.get("history", []))
        saved = _persist_session(self.project_session)
        self.refresh_project_page()
        if not saved:
            self.set_status("Warning: conversation memory could not be saved.")
        return saved

    def condense_chat(self):
        if self.busy:
            return
        if not self.project_session:
            self.set_status("Choose a project folder before condensing chat.")
            return
        history = list(self.project_session.get("history", []) or [])
        if not history:
            self.set_status("There is no conversation history to condense yet.")
            return
        if not messagebox.askyesno(
                "Condense chat?",
                "The model will read the entire active conversation and replace it "
                "with a condensed continuation memory. The original transcript "
                "will remain archived as JSON. Continue?", parent=self.root):
            return
        self._auto_continue_pending = False
        self.set_busy(True)
        self.stop_btn.configure(state="disabled")
        self.condense_btn.configure(state="disabled")
        self.load_memory_btn.configure(state="disabled")
        self.set_status("Condensing the full conversation...")
        threading.Thread(
            target=self._condense_worker,
            args=(history, self.context_used), daemon=True).start()

    def _condense_worker(self, history, context_used):
        try:
            instruction = (
                "Create a compact but information-dense CONTINUATION MEMORY for a "
                "new chat with the same assistant. Read the ENTIRE supplied "
                "conversation, including file-tool calls and their results. Preserve "
                "the user's goals and constraints, important project architecture, "
                "specific files and changes, decisions and reasons, discoveries, "
                "failures already tried, unresolved issues, and the exact next steps. "
                "Keep details needed to continue unfinished work. Do not invent "
                "facts. Remove greetings, repetition, obsolete chatter, and raw file "
                "contents that can be reread from disk. Output only the continuation "
                "memory, organized for practical reuse."
            )
            # Convert historical tool protocol messages into plain chat text
            # for the summarizer. This preserves every call/result while
            # avoiding dependence on live tool-call protocol state.
            summary_history = []
            for item in history:
                role = item.get("role", "user")
                content = str(item.get("content", "") or "")
                if role == "assistant":
                    calls = item.get("tool_calls") or []
                    if calls:
                        content += "\n[TOOL CALLS]\n" + json.dumps(
                            calls, ensure_ascii=False, separators=(",", ":"))
                    summary_history.append({
                        "role": "assistant",
                        "content": content or "[Assistant issued file-tool calls.]"})
                elif role == "tool":
                    tool_name = item.get("tool_name", item.get("name", "unknown"))
                    summary_history.append({
                        "role": "user",
                        "content": f"[FILE TOOL RESULT: {tool_name}]\n{content}"})
                else:
                    summary_history.append({
                        "role": "user" if role != "assistant" else role,
                        "content": content})
            messages = [
                {"role": "system", "content": instruction},
                *summary_history,
                {"role": "user", "content": "Produce the continuation memory now."},
            ]
            context_limit = max(1, int(self.cfg.get("num_ctx", 16384)))
            if context_used > 0:
                output_room = context_limit - context_used - 1024
                if output_room < 512:
                    raise RuntimeError(
                        "There is too little context headroom left to safely "
                        "summarize the full conversation. Condense earlier next time, "
                        "or increase num_ctx before retrying.")
                output_limit = min(4096, output_room)
            else:
                output_limit = min(4096, max(1024, context_limit // 6))
            summary = call_ollama_nonstream(
                messages, self.cfg, num_predict=output_limit, timeout=1800).strip()
            if not summary:
                raise RuntimeError("The model returned an empty continuation memory.")
            replacement = [
                {"role": "user", "content": "[CONTINUATION MEMORY FROM THE PREVIOUS CHAT]\n\n" + summary},
                {"role": "assistant", "content": "I have loaded this continuation memory and will use it as context for the ongoing work."},
            ]
            self.q.put(("condensed", (replacement, summary, len(history))))
        except Exception as exc:
            self.q.put(("condense_error", f"{type(exc).__name__}: {exc}"))

    def _begin_automatic_condense(self, reason):
        """Run the existing Condense workflow after a recoverable stream failure."""
        if not self.project_session:
            self._auto_continue_pending = False
            self.set_busy(False)
            self.set_status("Automatic recovery stopped: no active project session.")
            return
        history = list(self.project_session.get("history", []) or [])
        if not history:
            self._auto_continue_pending = False
            self.set_busy(False)
            self.set_status("Automatic recovery stopped: no saved conversation to condense.")
            return
        self._auto_continue_pending = True
        self.stop_btn.configure(state="disabled")
        self.condense_btn.configure(state="disabled")
        self.load_memory_btn.configure(state="disabled")
        self.set_status("Continuous Loop: condensing interrupted conversation...")
        self.log(
            "[CONTINUOUS LOOP] Recoverable stream failure detected. "
            "Saving the interrupted turn, condensing the conversation, "
            f"then continuing automatically.\nReason: {reason}\n\n", "sys")
        threading.Thread(
            target=self._condense_worker,
            args=(history, self.context_used), daemon=True).start()

    def _send_automatic_continue(self):
        if self.busy:
            return
        self.entry.delete(0, "end")
        self.entry.insert(0, "continue")
        self.send()

    # -------------------------------------------------------------- actions --
    def send(self):
        if self.busy:
            return
        prompt = self.entry.get().strip()
        if not prompt:
            return
        if not self.project_session:
            self.set_status("No active project folder — open Project... first.")
            return
        self.entry.delete(0, "end")
        self.log(f"You: {prompt}\n\n", "user")

        # Multi-file mode is always on: every turn runs the file-tool loop
        # against the active project session. The system prompt and persisted
        # tool transcript come from multi_file_mode.py; SIM lessons are merged
        # into the same single system message (when sim_enabled).
        messages = self._build_project_messages(prompt)

        # Hide any leftover rating bar from the previous answer.
        self.rating_bar.pack_forget()
        self.pending_rating = None
        self._in_thinking = False

        self.stop_event.clear()
        self.set_busy(True)
        self.set_status("Generating...")
        threading.Thread(target=self.worker, args=(prompt, messages),
                         daemon=True).start()

    def _build_project_messages(self, prompt):
        session = self.project_session
        system_prompt = _project_system_prompt(session, self.cfg)
        if self.cfg.get("sim_enabled", True):
            try:
                sim_memory = retrieve_sim_lessons(prompt, self.cfg)
            except Exception:
                sim_memory = ""
            if sim_memory:
                system_prompt += "\n\n" + sim_memory
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(session.get("history", []) or [])
        messages.append({"role": "user", "content": prompt})
        return messages

    def worker(self, prompt, messages):
        # One full multi-file turn: stream the model, execute any file tool
        # calls locally (root-confined), and loop until a final answer. The
        # transcript is persisted after every tool round so an interrupted
        # task can resume without repeating work.
        session = self.project_session
        root = session["root"]

        full_answer = ""
        stats = {}
        failed = False
        try:
            while True:
                if self.stop_event.is_set():
                    break
                payload = {
                    "model": self.cfg["model"],
                    "messages": messages,
                    "stream": True,
                    "think": True,
                    "tools": TOOL_DEFINITIONS,
                    "options": {key: self.cfg[key] for key in
                                ("num_ctx", "temperature", "top_p",
                                 "repeat_penalty", "num_predict")},
                }
                full_content = []
                done_stats = {}
                final_message = None
                streamed_tool_calls = []
                stream_completed = False
                stream = iter_ollama_lines(payload, timeout=3600)
                self._response = stream  # close() shuts down the socket to interrupt a blocked read
                try:
                    if self.stop_event.is_set():
                        stream.close()
                        break
                    for raw in stream:
                        if self.stop_event.is_set():
                            break
                        line = raw.decode("utf-8", "replace").strip()
                        if not line:
                            continue
                        data = json.loads(line)
                        if "error" in data:
                            raise RuntimeError(f"Ollama server error: {data['error']}")
                        msg = data.get("message") or {}
                        final_message = msg if msg else final_message
                        if msg.get("tool_calls"):
                            _merge_streamed_tool_calls(streamed_tool_calls, msg["tool_calls"])
                        thinking = msg.get("thinking") or ""
                        content = msg.get("content", "")
                        if thinking:
                            full_content.append(("thinking", thinking))
                            if self.cfg.get("show_thinking", True):
                                self.q.put(("chunk", (thinking, "thinking")))
                        if content:
                            full_content.append(("content", content))
                            self.q.put(("chunk", (content, "ai")))
                        if data.get("done"):
                            stream_completed = True
                            done_stats = {key: data[key] for key in
                                          ("prompt_eval_count", "eval_count",
                                           "eval_duration", "prompt_eval_duration")
                                          if key in data}
                            self.q.put(("context", (done_stats.get("prompt_eval_count"),
                                                     done_stats.get("eval_count", 0))))
                            break
                    if not self.stop_event.is_set() and not stream_completed:
                        raise RuntimeError(
                            "Ollama stream disconnected before its completion marker.")
                except Exception as exc:
                    if not self.stop_event.is_set():
                        content_text = "".join(
                            part for kind, part in full_content if kind == "content")
                        interrupted_note = (
                            "\n\n[The assistant response was interrupted before "
                            "the turn completed. Continue the existing task; do not "
                            "assume unfinished actions succeeded.]"
                        )
                        if streamed_tool_calls:
                            interrupted_note += (
                                "\n[PARTIAL TOOL CALLS WERE RECEIVED BUT NOT EXECUTED "
                                "BECAUSE THE STREAM DID NOT COMPLETE]\n" +
                                json.dumps(streamed_tool_calls, ensure_ascii=False,
                                           separators=(",", ":"))
                            )
                        messages.append({
                            "role": "assistant",
                            "content": (content_text + interrupted_note).strip(),
                        })
                        # Persist the user's request and any partial assistant
                        # output before recovery. Never execute incomplete tool calls.
                        session["history"] = list(messages[1:])
                        if not _persist_session(session):
                            self.q.put(("error", {
                                "message": (
                                    f"The stream failed ({type(exc).__name__}: {exc}), "
                                    "and the interrupted conversation could not be saved. "
                                    "Automatic recovery was not started to avoid losing state."),
                                "recoverable": False,
                            }))
                            failed = True
                            return
                        message = f"{type(exc).__name__}: {exc}"
                        if is_connection_error(exc) and not is_recoverable_stream_failure(exc):
                            message += (f"\n[Ollama server unreachable at "
                                        f"{ollama_base()} -- make sure "
                                        f"`ollama serve` is running in your "
                                        f"admin CMD window.]")
                        self.q.put(("error", {
                            "message": message,
                            "recoverable": is_recoverable_stream_failure(exc),
                        }))
                        failed = True
                    return
                finally:
                    # The loop exits on Ollama's done marker before reading EOF.
                    # Close explicitly instead of relying on garbage collection.
                    stream.close()

                if self.stop_event.is_set():
                    self.q.put(("stopped", None))
                    return

                tool_calls = _materialize_tool_calls(
                    streamed_tool_calls, (final_message or {}).get("tool_calls"))
                content_text = "".join(
                    part for kind, part in full_content if kind == "content")

                if not tool_calls:
                    # Final answer for this turn.
                    full_answer = content_text.strip()
                    messages.append({"role": "assistant",
                                     "content": content_text})
                    session["history"] = list(messages[1:])
                    if not _persist_session(session):
                        self.q.put(("error", {
                            "message": "The answer was generated, but its conversation transcript could not be saved. Check disk permissions/free space before continuing.",
                            "recoverable": False,
                        }))
                        failed = True
                        return
                    stats = done_stats
                    break

                # Preserve the complete assistant tool-call turn even when the
                # model also emitted visible prose/thinking in the same response.
                # Tool results without their originating assistant call corrupt
                # the transcript and can make subsequent reasoning inconsistent.
                messages.append({"role": "assistant",
                                 "content": content_text,
                                 "tool_calls": tool_calls})
                for call in tool_calls:
                    function = call.get("function") or {}
                    name = function.get("name", "")
                    arguments = function.get("arguments", {})
                    argument_error = None
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except (json.JSONDecodeError, ValueError) as exc:
                            argument_error = (
                                "Tool arguments could not be reconstructed as valid JSON; "
                                "no tool was executed. Re-issue the call with complete arguments. "
                                f"Parser detail: {exc}")
                    if argument_error is None and not isinstance(arguments, dict):
                        argument_error = (
                            "Tool arguments must be a JSON object; no tool was executed. "
                            f"Received {type(arguments).__name__}.")
                    if argument_error:
                        result = "TOOL ARGUMENT ERROR: " + argument_error
                    elif not name:
                        result = "TOOL CALL ERROR: Missing function name; no tool was executed."
                    else:
                        result = _execute_tool(name, arguments, root, cancel_event=self.stop_event)

                    first_line = result.splitlines()[0] if result else ""
                    self.q.put(("tool", f"[FILE TOOL] {name}: "
                                        f"{first_line[:220]}"))
                    messages.append({"role": "tool", "tool_name": name,
                                     "content": result})
                # Persist after each tool round so interrupted work resumes.
                session["history"] = list(messages[1:])
                if not _persist_session(session):
                    self.q.put(("error", {
                        "message": "Tool results were produced, but the conversation transcript could not be saved. Stop here to avoid losing recovery state.",
                        "recoverable": False,
                    }))
                    failed = True
                    return

        except Exception as exc:
            self.q.put(("error", {
                "message": f"Unexpected worker failure: {type(exc).__name__}: {exc}",
                "recoverable": is_recoverable_stream_failure(exc),
            }))
            failed = True
        finally:
            self._response = None

        split = gpu_cpu_split(self.cfg["model"])
        stats["split"] = split

        if failed:
            return
        if self.stop_event.is_set():
            # Keep whatever was already persisted; the turn is resumable.
            self.q.put(("stopped", None))
            return
        self.q.put(("done", (prompt, full_answer, stats)))

    def poll_queue(self):
        try:
            while True:
                kind, value = self.q.get_nowait()
                if kind == "chunk":
                    text, tag = value
                    if tag == "thinking":
                        if not self._in_thinking:
                            self.log("» Thinking\n", "think_header")
                            self._in_thinking = True
                        self.log(text, "thinking")
                    else:
                        if self._in_thinking:
                            self.log("\n" + "─" * 42 + "\n", "sep")
                            self._in_thinking = False
                        self.log(text, tag)
                elif kind == "tool":
                    # One line per executed file tool, so the user can watch
                    # the model work inside the project folder.
                    if self._in_thinking:
                        self.log("\n" + "─" * 42 + "\n", "sep")
                        self._in_thinking = False
                    self.log(value + "\n", "tool")
                elif kind == "context":
                    self._set_context_usage(value[0], value[1])
                elif kind == "condensed":
                    replacement, summary, old_count = value
                    if not self._archive_previous_transcript(self.project_session):
                        self._auto_continue_pending = False
                        self.set_busy(False)
                        self.condense_btn.configure(state="normal")
                        self.load_memory_btn.configure(state="normal")
                        self.set_status("Condense cancelled: original transcript could not be archived.")
                        self.log("\n[CONDENSE ERROR] Original transcript could not be preserved; active chat was left unchanged.\n\n", "sys")
                        continue
                    original_history = self.project_session.get("history", [])
                    self.project_session["history"] = replacement
                    if not self._persist_active_history():
                        self.project_session["history"] = original_history
                        self._auto_continue_pending = False
                        self.set_busy(False)
                        self.condense_btn.configure(state="normal")
                        self.load_memory_btn.configure(state="normal")
                        self.log("\n[CONDENSE ERROR] Replacement memory could not be saved; the original transcript remains active.\n\n", "sys")
                        continue
                    self.chat.configure(state="normal")
                    self.chat.delete("1.0", "end")
                    self.chat.configure(state="disabled")
                    self.log("[CHAT CONDENSED] Previous conversation replaced with continuation memory.\n\n", "sys")
                    self.log(summary + "\n\n", "ai")
                    self.context_used = 0
                    self.context_bar.configure(value=0)
                    self.context_label.configure(text="Context: condensed memory loaded; usage updates on next request")
                    should_continue = (
                        self._auto_continue_pending
                        and bool(self.continuous_loop_var.get())
                    )
                    self._auto_continue_pending = False
                    self.set_busy(False)
                    self.condense_btn.configure(state="normal")
                    self.load_memory_btn.configure(state="normal")
                    if should_continue:
                        self.set_status("Conversation condensed. Sending 'continue'...")
                        self.log(
                            "[CONTINUOUS LOOP] Condensation completed successfully. "
                            "Resuming with: continue\n\n", "sys")
                        self.root.after(150, self._send_automatic_continue)
                    else:
                        self.set_status(f"Condensed {old_count:,} messages into continuation memory.")
                elif kind == "condense_error":
                    was_automatic = self._auto_continue_pending
                    self._auto_continue_pending = False
                    self.set_busy(False)
                    self.condense_btn.configure(state="normal")
                    self.load_memory_btn.configure(state="normal")
                    self.set_status(
                        "Automatic recovery stopped: condensation failed. Original "
                        "conversation is unchanged." if was_automatic else
                        "Condense failed; original conversation is unchanged.")
                    self.log(f"\n[CONDENSE ERROR] {value}\n\n", "sys")
                elif kind == "done":
                    prompt, response, stats = value
                    stats_line = format_stats_line(stats)
                    if stats_line:
                        self.log(f"\n[{stats_line}]\n", "sys")
                    else:
                        self.log("\n\n", "ai")
                    self.set_busy(False)
                    self.set_status("Ready.")
                    self.maybe_ask_rating(prompt, response)
                elif kind == "stopped":
                    self.log("\n[stopped]\n\n", "sys")
                    self.set_busy(False)
                    self.set_status(
                        "Stopped by user; partial answer not saved to history."
                    )
                elif kind == "error":
                    if isinstance(value, dict):
                        error_text = value.get("message", "Unknown stream error")
                        recoverable = bool(value.get("recoverable"))
                    else:
                        error_text = str(value)
                        recoverable = False
                    self.log(f"\n[ERROR] {error_text}\n\n", "sys")
                    if (recoverable and self.cfg.get("continuous_loop_mode", False)
                            and self.continuous_loop_var.get()):
                        self._begin_automatic_condense(error_text)
                    else:
                        self._auto_continue_pending = False
                        self.set_busy(False)
                        self.set_status("Error - see chat window.")
                elif kind == "server_ok":
                    # Startup probe: server is up. Only surface it if we are
                    # idle so it does not clobber a live status message.
                    if not self.busy:
                        self.set_status(f"Ollama connected: {value}")
                elif kind == "server_down":
                    self.log(
                        f"\n[OLLAMA] {value}\n\n", "sys")
                    if not self.busy:
                        self.set_status("Ollama offline - see chat window.")
                elif kind == "sim_done":
                    if not self.busy:
                        self.set_status(value)
                elif kind == "settings_probe":
                    seq, text, color = value
                    if seq == self._settings_probe_seq:
                        self.settings_server_status.configure(
                            text=text, foreground=color)
        except queue.Empty:
            pass
        self.root.after(60, self.poll_queue)

    # ----------------------------------------------------------------- SIM --
    def _sim_status_text(self):
        entries = load_sim_entries()
        if not entries:
            return "No SIM learning entries yet."
        ratings = []
        for entry in entries:
            try:
                rating = int(entry.get("rating", 0))
            except (TypeError, ValueError):
                continue
            if 1 <= rating <= 4:
                ratings.append(rating)
        if not ratings:
            return "No valid SIM ratings yet."
        avg = sum(ratings) / len(ratings)
        counts = ", ".join(
            f"{s}: {ratings.count(s)}" for s in range(1, 5))
        return (f"Rated generations: {len(entries)}\n"
                f"Average rating: {avg:.2f}/4\n{counts}")

    def maybe_ask_rating(self, prompt, response):
        if not self.cfg.get("sim_enabled", True):
            return
        self.pending_rating = (prompt, response)
        self.rating_var.set("")
        self._rating_note_reset()
        self.rating_bar.pack(fill="x", padx=8, pady=(2, 4), before=self.entry.master)

    def _rating_note_reset(self):
        self.rating_note.delete(0, "end")
        self.rating_note.insert(0, "Optional note: what worked or failed?")

    def save_rating(self):
        value = self.rating_var.get()
        prompt, response = self.pending_rating or ("", "")
        self.pending_rating = None
        raw_note = self.rating_note.get().strip()
        note = "" if raw_note.startswith("Optional note:") else raw_note
        self.rating_bar.pack_forget()
        if not value:
            return
        threading.Thread(
            target=self._run_retro_thread,
            args=(prompt, response, int(value), note),
            daemon=True).start()

    def skip_rating(self):
        self.pending_rating = None
        self.rating_bar.pack_forget()
        self.entry.focus_set()

    def _run_retro_thread(self, prompt, response, rating, user_note):
        try:
            run_sim_retrospective(prompt, response, rating, user_note, self.cfg)
            self.q.put(("sim_done", f"SIM review saved (rating {rating}/4)."))
        except Exception as exc:
            self.q.put(("sim_done",
                        f"SIM review failed: {exc} (rating kept in diary)."))

    def refresh_sim_page(self):
        entries = load_sim_entries()
        self.sim_status_text.configure(state="normal")
        self.sim_status_text.delete("1.0", "end")
        self.sim_status_text.insert("1.0", self._sim_status_text())
        self.sim_status_text.insert(
            "end", f"\nEnabled: {bool(self.cfg.get('sim_enabled', True))}")
        self.sim_status_text.configure(state="disabled")

        self.sim_recent.configure(state="normal")
        self.sim_recent.delete("1.0", "end")
        if not entries:
            self.sim_recent.insert("end", "No diary entries yet.")
        for entry in entries[-10:][::-1]:
            self.sim_recent.insert(
                "end",
                f"[{entry.get('created_at', 'unknown')}] "
                f"RATING {entry.get('rating', '?')}/4\n",
                "head")
            self.sim_recent.insert("end", entry.get("outcome", "") + "\n",
                                   "body")
            for lesson in entry.get("lessons", [])[:3]:
                self.sim_recent.insert("end", f"  - {lesson}\n", "body")
            self.sim_recent.insert("end", "\n", "body")
        self.sim_recent.configure(state="disabled")

    def toggle_sim_enabled(self):
        self.cfg["sim_enabled"] = not bool(
            self.cfg.get("sim_enabled", True))
        save_cfg(self.cfg)
        self.refresh_sim_page()

    def open_sim(self):
        if self.busy:
            self.set_status("Wait for the current response to finish.")
            return
        self.refresh_sim_page()
        self.show_page("sim")

    # ------------------------------------------------------------ settings --
    def open_settings(self):
        if self.busy:
            self.set_status("Wait for the current response to finish.")
            return
        # Re-populate fields so the page always reflects the saved config.
        for key, entry in self.settings_fields.items():
            entry.delete(0, "end")
            entry.insert(0, str(self.cfg.get(key, "")))
        self.settings_sp.delete("1.0", "end")
        self.settings_sp.insert("1.0", str(self.cfg.get("system_prompt", "")))
        self.settings_sim_var.set(bool(self.cfg.get("sim_enabled", True)))
        self.settings_thinking_var.set(bool(
            self.cfg.get("show_thinking", True)))
        self.settings_error.configure(text="")
        # Show a live reachability hint for the configured server. The probe
        # runs in a background thread so opening the page never blocks, even
        # when the server is down and the connection attempt times out.
        self._settings_probe_seq += 1
        seq = self._settings_probe_seq
        self.settings_server_status.configure(
            text="Status: checking…", foreground="#777777")
        threading.Thread(
            target=self._settings_probe_worker, args=(seq,), daemon=True).start()
        self.show_page("settings")
        self._reset_settings_scroll()

    def _settings_probe_worker(self, seq):
        status = server_status(timeout=2)
        if status["reachable"]:
            text, color = (f"Status: connected to {status['detail']}",
                           "#2e6b34")
        else:
            text, color = f"Status: {status['detail']}", "#a00000"
        # UI updates are applied by the main-thread queue and stale probes are
        # discarded there, avoiding Tk calls from this worker thread.
        self.q.put(("settings_probe", (seq, text, color)))

    def _reset_settings_scroll(self):
        # Show the top of the form (server section) on every open.
        if getattr(self, "settings_canvas", None) is not None:
            self.root.after(0, lambda: self.settings_canvas.yview_moveto(0))

    def save_settings(self):
        try:
            new_cfg = dict(self.cfg)
            new_cfg["model"] = \
                self.settings_fields["model"].get().strip() \
                or DEFAULTS["model"]
            host_value = self.settings_fields["ollama_host"].get().strip()
            new_cfg["ollama_host"] = host_value or DEFAULTS["ollama_host"]
            new_cfg["num_ctx"] = int(self.settings_fields["num_ctx"].get())
            new_cfg["temperature"] = \
                float(self.settings_fields["temperature"].get())
            new_cfg["top_p"] = float(self.settings_fields["top_p"].get())
            new_cfg["repeat_penalty"] = \
                float(self.settings_fields["repeat_penalty"].get())
            new_cfg["num_predict"] = int(
                self.settings_fields["num_predict"].get())
            new_cfg["system_prompt"] = \
                self.settings_sp.get("1.0", "end").strip()
            new_cfg["sim_enabled"] = bool(self.settings_sim_var.get())
            new_cfg["show_thinking"] = bool(self.settings_thinking_var.get())
            new_cfg["sim_retrospective_tokens"] = max(
                1, int(
                    self.settings_fields["sim_retrospective_tokens"].get()))
            new_cfg["sim_max_injected_lessons"] = max(
                1, int(
                    self.settings_fields["sim_max_injected_lessons"].get()))
            new_cfg["sim_max_injected_chars"] = max(
                200, int(
                    self.settings_fields["sim_max_injected_chars"].get()))
        except ValueError:
            self.settings_error.configure(
                text="Invalid value: numeric fields must contain valid "
                     "numbers (e.g. 0.55, 16384).")
            return
        self.cfg = new_cfg
        save_cfg(self.cfg)
        # Apply the (possibly new) server address to the live client so it
        # takes effect immediately without a restart.
        host = None if os.environ.get("OLLAMA_HOST") else new_cfg.get("ollama_host")
        configure_ollama_host(host)
        self.model_label.configure(text=self.cfg["model"])
        self.back_to_chat()


def main():
    root = tk.Tk()
    ChatApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
