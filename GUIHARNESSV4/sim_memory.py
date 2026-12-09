import hashlib
import json
import os
import re
from datetime import datetime
import urllib.error
from paths import SIM_DIARY_FILE, SIM_SUMMARY_FILE, SIM_ERROR_FILE
from storage import atomic_write, read_text
from ollama_client import call_ollama_nonstream

SIM_SYSTEM_PROMPT = """You are a concise engineering reviewer for a coding assistant.
Review ONLY the final answer/code shown to the user, the original request,
optional original source, and the user's 1-4 outcome rating. Do not request,
inspect, infer, or discuss hidden reasoning or thinking traces.

Identify concrete implementation choices visible in the final work that
should be repeated or avoided. The rating is evidence of the user's outcome,
not proof of a specific root cause. Do not claim code was run or tested unless
the user explicitly says so. For a rating of 4, extract reusable successful
patterns. For ratings 1-3, identify likely code-level causes and actionable
prevention rules, clearly marking uncertainty.

Return one compact JSON object only, with exactly these keys:
{
  "outcome": "one concise sentence",
  "observed_evidence": ["facts supported by supplied material"],
  "likely_causes": ["specific, qualified causes; empty if not applicable"],
  "successful_methods": ["concrete methods visible in the final answer"],
  "lessons": ["specific actionable rules for future code generation"],
  "confidence": "low, medium, or high",
  "category": ["python", "architecture", "debugging", "ui", "state", "threading", "files", "api", "performance", "other"]
}
Keep the JSON compact: usually 1-3 items per list. No markdown or commentary."""

def load_sim_entries():
    entries = []
    if not os.path.exists(SIM_DIARY_FILE):
        return entries
    try:
        with open(SIM_DIARY_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        entries.append(item)
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"[SIM] Diary read error: {e}")
    return entries

def append_sim_entry(entry):
    from storage import append_jsonl
    append_jsonl(SIM_DIARY_FILE, entry)

def retrieve_sim_lessons(prompt, cfg):
    """Build the SIM injection from sim_summary.txt only.

    The summary is a deduplicated, frequency-ranked distillation of the
    diary (see refresh_sim_summary), so prompt context stays small no
    matter how many full retrospective entries exist. `prompt` is kept
    for call-site compatibility; selection follows the summary's ranked
    repetition order instead of per-prompt keyword scoring.
    """
    # Fully user-adjustable limits (see Settings): no hard caps here.
    try:
        max_items = max(1, int(cfg.get("sim_max_injected_lessons", 5)))
    except (TypeError, ValueError):
        max_items = 5
    try:
        max_chars = max(200, int(cfg.get("sim_max_injected_chars", 3200)))
    except (TypeError, ValueError):
        max_chars = 3200

    lines = []
    used = 0
    in_lessons = False
    for raw_line in read_text(SIM_SUMMARY_FILE).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.upper().startswith("MOST REPEATED LESSONS"):
            in_lessons = True
            continue
        if not in_lessons:
            continue
        # Summary lesson lines look like "(3x) lesson text".
        match = re.match(r"\((\d+)x\)\s*(.+)", line)
        if not match:
            continue
        count, lesson = int(match.group(1)), match.group(2).strip()
        if not lesson:
            continue
        inj_line = f"- {lesson} [{count}x]"
        if used + len(inj_line) > max_chars:
            break
        lines.append(inj_line)
        used += len(inj_line)
        if len(lines) >= max_items:
            break

    if not lines:
        return ""

    return (
        "SIM ENGINEERING MEMORY — apply only when relevant. These are "
        "experience-based heuristics, not absolute laws. Prefer the user's "
        "current instructions and the actual source code over a memory entry. "
        "Do not mention these notes unless useful.\n"
        + "\n".join(lines)
    )

def is_probably_code_generation(prompt, response):
    text = (prompt + "\n" + response).lower()
    code_signals = (
        "rewrite", "full code", "complete code", "entire code",
        "full replacement", "implement", "modify the code", "fix this code",
        "python script", "program", "debug", "refactor", "function",
        "class ", "```python", "```py"
    )
    return (
        any(signal in text for signal in code_signals)
        or "```python" in response.lower()
        or "```py" in response.lower()
    )

def rating_prompt_text(rating):
    labels = {
        1: "Didn't even run",
        2: "Opened, but mostly broken",
        3: "Almost fully functional, but still broken",
        4: "Perfect; worked as intended"
    }
    return labels[rating]

def ask_for_rating():
    print("\n" + "=" * 58)
    print("                 SIM: RATE THE RESULT")
    print("=" * 58)
    print("How well did the generated program work?")
    print("  1. Didn't even run")
    print("  2. Opened, but mostly broken")
    print("  3. Almost fully functional, but still broken")
    print("  4. Perfect; worked as intended")
    print("  Enter = skip this generation")
    while True:
        value = input("Your rating (1-4): ").strip()
        if value == "":
            print("[SIM] Feedback skipped. No memory entry created.")
            return None, ""
        if value in ("1", "2", "3", "4"):
            rating = int(value)
            note = input(
                "Optional: what specifically worked or failed? "
            ).strip()
            return rating, note
        print("Please enter 1, 2, 3, 4, or press Enter to skip.")

def compact_for_retrospective(text, max_chars, label):
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.72)
    tail = max_chars - head
    return (
        text[:head]
        + f"\n\n[SIM NOTE: {label} truncated to fit retrospective context; "
          f"{len(text):,} original characters]\n\n"
        + text[-tail:]
    )

def parse_retrospective(raw):
    """Parse a JSON object even when the model adds wrappers or prose."""
    cleaned = (raw or "").strip().lstrip("\ufeff")
    if not cleaned:
        raise ValueError("Ollama returned empty message.content.")

    # Remove common Markdown wrappers without assuming they are present.
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        data = None
        # Find the first complete JSON object. A brace counter that respects
        # quoted strings is safer than a greedy {.*} regular expression.
        start = cleaned.find("{")
        while start >= 0:
            depth = 0
            in_string = False
            escaped = False
            for index in range(start, len(cleaned)):
                char = cleaned[index]
                if in_string:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        in_string = False
                    continue
                if char == '"':
                    in_string = True
                elif char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[start:index + 1]
                        try:
                            data = json.loads(candidate)
                        except json.JSONDecodeError:
                            data = None
                        break
            if data is not None:
                break
            start = cleaned.find("{", start + 1)
        if data is None:
            preview = re.sub(r"\s+", " ", cleaned)[:220]
            raise ValueError(
                "No valid JSON object found in message.content. "
                f"Response preview: {preview or '(empty)'}"
            )

    if not isinstance(data, dict):
        raise ValueError("Retrospective was not a JSON object.")

    def clean_list(key, limit=8):
        value = data.get(key, [])
        if not isinstance(value, list):
            return []
        return [str(x).strip()[:700] for x in value
                if str(x).strip()][:limit]

    result = {
        "outcome": str(data.get("outcome", "")).strip()[:700],
        "observed_evidence": clean_list("observed_evidence"),
        "likely_causes": clean_list("likely_causes"),
        "successful_methods": clean_list("successful_methods"),
        "lessons": clean_list("lessons"),
        "confidence": str(data.get("confidence", "low")).lower(),
        "category": clean_list("category", 8)
    }
    if result["confidence"] not in ("low", "medium", "high"):
        result["confidence"] = "low"
    return result

def refresh_sim_summary():
    entries = load_sim_entries()
    if not entries:
        atomic_write(SIM_SUMMARY_FILE, "No SIM learning entries yet.\n")
        return

    total = len(entries)
    avg = sum(int(e.get("rating", 0)) for e in entries) / total
    rating_counts = {
        score: sum(1 for e in entries if int(e.get("rating", 0)) == score)
        for score in range(1, 5)
    }

    # Deterministic consolidation: count recurring normalized lessons.
    lesson_counts = {}
    lesson_display = {}
    for entry in entries:
        for lesson in entry.get("lessons", []):
            key = re.sub(r"\W+", " ", str(lesson).lower()).strip()
            if not key:
                continue
            lesson_counts[key] = lesson_counts.get(key, 0) + 1
            lesson_display[key] = str(lesson)

    ranked = sorted(lesson_counts, key=lambda k: lesson_counts[k], reverse=True)
    lines = [
        "SIM ENGINEERING SUMMARY",
        f"Rated generations: {total}",
        f"Average rating: {avg:.2f}/4",
        "Rating counts: " + ", ".join(
            f"{score}={rating_counts[score]}" for score in range(1, 5)
        ),
        "",
        "MOST REPEATED LESSONS"
    ]
    for key in ranked[:30]:
        lines.append(f"({lesson_counts[key]}x) {lesson_display[key]}")
    atomic_write(SIM_SUMMARY_FILE, "\n".join(lines) + "\n")

def update_sim_entry(entry_id, updates):
    """Update a previously saved JSONL entry without losing older diary data."""
    entries = load_sim_entries()
    changed = False
    for entry in entries:
        if entry.get("entry_id") == entry_id:
            entry.update(updates)
            changed = True
            break
    if not changed:
        return False
    content = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in entries
    )
    atomic_write(SIM_DIARY_FILE, content)
    return True

def run_sim_retrospective(prompt, response, rating, user_note,
                          source_context, cfg):
    print("\n[SIM] Reviewing the final code and saving engineering lessons...")

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    request_hash = hashlib.sha256(
        prompt.encode("utf-8", errors="replace")
    ).hexdigest()
    entry_id = hashlib.sha256(
        (now + request_hash + str(rating)).encode("utf-8")
    ).hexdigest()[:20]

    # Save the user's rating BEFORE contacting Ollama. If the retrospective
    # call fails, the score and feedback still survive in the diary.
    base_entry = {
        "entry_id": entry_id,
        "created_at": now,
        "rating": rating,
        "rating_label": rating_prompt_text(rating),
        "user_note": user_note,
        "model": cfg.get("model", "unknown"),
        "request": prompt[:5000],
        "request_sha256": request_hash,
        "outcome": f"User rated the final result {rating}/4: {rating_prompt_text(rating)}.",
        "observed_evidence": ([user_note] if user_note else []),
        "likely_causes": [],
        "successful_methods": [],
        "lessons": [],
        "confidence": "low",
        "category": ["other"],
        "analysis_status": "rating_saved_retrospective_pending"
    }

    try:
        append_sim_entry(base_entry)
        refresh_sim_summary()
    except Exception as e:
        print(f"[SIM] Could not save the rating before review: {e}")
        return

    # Final answer is the primary evidence. Keep the retrospective request
    # deliberately compact to reduce context pressure on local models.
    prompt_part = compact_for_retrospective(prompt, 6500, "original request")
    response_part = compact_for_retrospective(response, 24000, "final generated answer")
    source_part = compact_for_retrospective(source_context or "", 6500, "original source")

    user_message = (
        f"USER OUTCOME: {rating}/4 — {rating_prompt_text(rating)}\n"
        f"USER FEEDBACK: {user_note or '(none supplied)'}\n\n"
        "ORIGINAL REQUEST:\n" + prompt_part + "\n\n"
        "FINAL ANSWER SHOWN TO THE USER (PRIMARY EVIDENCE):\n" +
        response_part + "\n\n"
        "ORIGINAL SOURCE (REFERENCE ONLY; may be absent or truncated):\n" +
        (source_part if source_part else "(none supplied)") + "\n\n"
        "Review the final answer itself. Extract concrete coding patterns to "
        "reuse or avoid. Do not analyze hidden reasoning, do not claim tests "
        "were run, and do not infer a definite cause from the score alone. "
        "Return the compact JSON schema from your system instructions."
    )
    messages = [
        {"role": "system", "content": SIM_SYSTEM_PROMPT},
        {"role": "user", "content": user_message}
    ]

    raw = ""
    try:
        # Fully user-adjustable output-token limit for the retrospective call.
        try:
            token_budget = max(1, int(cfg.get("sim_retrospective_tokens", 650)))
        except (TypeError, ValueError):
            token_budget = 650
        try:
            try:
                raw = call_ollama_nonstream(
                    messages, cfg, token_budget, json_mode=True
                )
            except urllib.error.HTTPError as first_error:
                # Compatibility path for older Ollama versions that reject
                # constrained JSON output. Thinking remains disabled.
                if first_error.code not in (400, 404, 422):
                    raise
                raw = call_ollama_nonstream(
                    messages, cfg, token_budget, json_mode=False
                )
            analysis = parse_retrospective(raw)
        except (ValueError, json.JSONDecodeError):
            # One shorter retry handles empty final content and malformed JSON.
            # It receives only the user's final answer, never hidden thinking.
            retry_user = (
                f"Rating: {rating}/4 ({rating_prompt_text(rating)}).\n"
                f"User feedback: {user_note or '(none)'}.\n\n"
                "Review the final answer and return 1-3 concrete lessons in "
                "the required JSON object. No prose.\n\n"
                "Original request:\n" + prompt_part[:2500] +
                "\n\nFinal answer:\n" + response_part[:10000]
            )
            retry_messages = [
                {"role": "system", "content": SIM_SYSTEM_PROMPT},
                {"role": "user", "content": retry_user}
            ]
            try:
                raw = call_ollama_nonstream(
                    retry_messages, cfg, token_budget + 150,
                    json_mode=True
                )
            except urllib.error.HTTPError as retry_http_error:
                if retry_http_error.code not in (400, 404, 422):
                    raise
                raw = call_ollama_nonstream(
                    retry_messages, cfg, token_budget + 150,
                    json_mode=False
                )
            analysis = parse_retrospective(raw)
        if not analysis["lessons"] and not analysis["successful_methods"]:
            # Keep a valid rating entry even if the model returns an empty
            # learning list; do not manufacture lessons from a score alone.
            analysis["outcome"] = analysis["outcome"] or base_entry["outcome"]

        update_sim_entry(entry_id, {
            **analysis,
            "analysis_status": "complete",
            "analysis_updated_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            )
        })
        refresh_sim_summary()

        print("[SIM] Final-answer review saved to engineering memory.")
        print(f"[SIM] Confidence: {analysis['confidence']}")
        if analysis["outcome"]:
            print(f"[SIM] {analysis['outcome']}")
        if analysis["lessons"]:
            print("[SIM] Lessons saved:")
            for lesson in analysis["lessons"][:5]:
                print(f"  - {lesson}")
        elif analysis["successful_methods"]:
            print("[SIM] Successful methods saved:")
            for method in analysis["successful_methods"][:5]:
                print(f"  - {method}")
        print(f"[SIM] Diary: {SIM_DIARY_FILE}")

    except Exception as e:
        # Rating remains saved. Record only final-content diagnostics; never
        # save or inspect message.thinking.
        try:
            diagnostic = (
                f"Time: {datetime.now().astimezone().isoformat(timespec='seconds')}\n"
                f"Model: {cfg.get('model', '(unknown)')}\n"
                f"Error: {e}\n"
                f"Rating entry saved: yes ({entry_id})\n\n"
                "LAST FINAL RETROSPECTIVE RESPONSE:\n"
                + (raw if raw else "(No final response content was returned.)") + "\n"
            )
            atomic_write(SIM_ERROR_FILE, diagnostic)
            print(f"[SIM] Diagnostic saved: {SIM_ERROR_FILE}")
        except Exception:
            pass
        print("[SIM] Review failed, but your rating was safely saved.")
        print(f"[SIM] Reason: {e}")
        print("[SIM] Your generated answer and chat history are unaffected.")

def sim_status():
    entries = load_sim_entries()
    if not entries:
        print("\n[SIM] No learning entries yet.")
        print(f"[SIM] Diary path: {SIM_DIARY_FILE}")
        return
    ratings = [int(e.get("rating", 0)) for e in entries]
    avg = sum(ratings) / len(ratings)
    print("\n========== SIM STATUS ==========")
    print(f"Rated generations: {len(entries)}")
    print(f"Average rating: {avg:.2f}/4")
    for score in range(1, 5):
        print(f"Rating {score}: {ratings.count(score)}")
    print(f"Diary: {SIM_DIARY_FILE}")
    print(f"Summary: {SIM_SUMMARY_FILE}")
    print("================================")

def sim_recent(count=5):
    entries = load_sim_entries()
    if not entries:
        print("[SIM] No diary entries.")
        return
    print("\n========== RECENT SIM ENTRIES ==========")
    for entry in entries[-count:][::-1]:
        print(f"\n[{entry.get('created_at', 'unknown date')}] "
              f"RATING {entry.get('rating', '?')}/4")
        print(entry.get("outcome", "No summary."))
        for lesson in entry.get("lessons", [])[:4]:
            print(f"  - {lesson}")
    print("\n========================================")

def sim_command(arg, cfg):
    parts = arg.strip().lower().split()
    sub = parts[0] if parts else "status"

    if sub in ("", "status", "stats"):
        sim_status()
    elif sub == "on":
        cfg["sim_enabled"] = True
        save_cfg(cfg)
        print("[SIM] Enabled.")
    elif sub == "off":
        cfg["sim_enabled"] = False
        save_cfg(cfg)
        print("[SIM] Disabled. Existing diary remains intact.")
    elif sub in ("recent", "diary"):
        count = 5
        if len(parts) > 1 and parts[1].isdigit():
            count = max(1, min(20, int(parts[1])))
        sim_recent(count)
    elif sub == "summary":
        refresh_sim_summary()
        print(read_text(SIM_SUMMARY_FILE))
    elif sub == "taste":
        from auto_generation import auto_taste_status
        auto_taste_status()
    else:
        print("SIM commands: /sim, /sim status, /sim recent [1-20], "
              "/sim summary, /sim taste, /sim on, /sim off")
