import time
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from prompt_toolkit.application import Application
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style


class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"


@dataclass
class Config:
    essay_file: Path = Path("docs/essay_template.txt")


def strict_words(text: str) -> List[str]:
    return text.strip().split()


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def score_words(expected: List[str], actual: List[str]) -> Tuple[int, int, List[Tuple[str, str]]]:
    total = len(expected)
    max_len = max(len(expected), len(actual))
    correct = 0
    detail: List[Tuple[str, str]] = []

    for i in range(max_len):
        exp = expected[i] if i < len(expected) else ""
        act = actual[i] if i < len(actual) else ""

        if exp == act and exp:
            correct += 1
            detail.append((act, "ok"))
        elif act and exp:
            detail.append((act, "bad"))
        elif act and not exp:
            detail.append((act, "extra"))
        elif exp and not act:
            detail.append((f"[{exp}]", "missing"))

    return correct, total, detail


def print_detail(detail: List[Tuple[str, str]]) -> None:
    out: List[str] = []
    for token, state in detail:
        if state == "ok":
            out.append(f"{C.GREEN}{token}{C.RESET}")
        elif state in {"bad", "extra", "missing"}:
            out.append(f"{C.RED}{token}{C.RESET}")
    print(" ".join(out))


def require_sentence_shape(text: str) -> bool:
    return bool(text) and text[0].isupper() and text.endswith(".")


def format_minutes_seconds(total_seconds: float) -> str:
    seconds = max(0, int(round(total_seconds)))
    mins, secs = divmod(seconds, 60)
    return f"{mins:02d}:{secs:02d}"


def typing_overlay_input(expected_text: str, display_text: str, title: str = "") -> Tuple[str, str, float]:
    typed: List[str] = []
    state = {"action": "submit"}
    attempt_started_at = time.monotonic()
    hint_state = {
        "last_key_time": time.time(),
        "reveal_started_at": None,
        "idle_before_show_sec": 2.0,
        "show_duration_sec": 10.0,
    }

    def render_line():
        frags: List[Tuple[str, str]] = []
        if title:
            frags.append(("class:title", title + "\n"))
        frags.append(("class:hint", "Ctrl+Q: quit | Ctrl+S: submit | Enter: newline\n"))
        elapsed_now = time.monotonic() - attempt_started_at
        frags.append(("class:hint", f"Time: {format_minutes_seconds(elapsed_now)} (mm:ss)\n"))
        frags.append(("", "\n"))

        now = time.time()
        idle = now - hint_state["last_key_time"]
        reveal_started_at = hint_state["reveal_started_at"]

        if idle < hint_state["idle_before_show_sec"]:
            hint_state["reveal_started_at"] = None
            show_text = False
        else:
            if reveal_started_at is None:
                hint_state["reveal_started_at"] = now
                reveal_started_at = now
            show_text = (now - reveal_started_at) <= hint_state["show_duration_sec"]

        typed_idx = 0
        just_broke_line = False
        for ch in display_text:
            if ch == "\n":
                frags.append(("", "\n"))
                just_broke_line = True
                continue

            # Paragraph breaks are visual-only; consume one expected space after newline if present.
            if just_broke_line and typed_idx < len(expected_text) and expected_text[typed_idx] == " ":
                typed_idx += 1
            just_broke_line = False

            expected_ch = expected_text[typed_idx] if typed_idx < len(expected_text) else ""
            if typed_idx < len(typed):
                typed_ch = typed[typed_idx]
                style = "class:ok" if typed_ch == expected_ch and expected_ch else "class:bad"
                frags.append((style, typed_ch))
            elif show_text:
                style = "class:focus" if typed_idx == len(typed) else "class:ghost"
                frags.append((style, ch))
            else:
                style = "class:focus" if typed_idx == len(typed) else "class:ghost"
                frags.append((style, "•"))

            typed_idx += 1

        return frags

    text_control = FormattedTextControl(render_line)
    kb = KeyBindings()

    @kb.add("c-q")
    def _(event):
        state["action"] = "quit"
        event.app.exit()

    @kb.add("backspace")
    def _(event):
        if typed:
            typed.pop()
        hint_state["last_key_time"] = time.time()
        hint_state["reveal_started_at"] = None

    @kb.add("c-s")
    def _(event):
        state["action"] = "submit"
        event.app.exit()

    @kb.add("enter")
    def _(event):
        # Treat Enter as a manual line break while keeping scoring on normalized spaces.
        typed.append(" ")
        hint_state["last_key_time"] = time.time()
        hint_state["reveal_started_at"] = None

    @kb.add("<any>")
    def _(event):
        ch = event.data
        if ch and ch.isprintable():
            typed.append(ch)
            hint_state["last_key_time"] = time.time()
            hint_state["reveal_started_at"] = None

    app = Application(
        layout=Layout(HSplit([Window(content=text_control, wrap_lines=True)])),
        key_bindings=kb,
        full_screen=False,
        mouse_support=False,
        style=Style.from_dict(
            {
                "title": "fg:ansicyan bold",
                "hint": "fg:ansibrightblack",
                "ok": "fg:ansigreen",
                "bad": "fg:ansired",
                "ghost": "fg:ansibrightblack",
                "focus": "fg:ansiblue underline",
                "muted": "fg:ansibrightblack",
            }
        ),
        refresh_interval=0.2,
    )
    app.run()
    elapsed_sec = time.monotonic() - attempt_started_at
    return state["action"], "".join(typed), elapsed_sec


def run_template_essay(config: Config) -> None:
    if not config.essay_file.exists():
        raise FileNotFoundError(f"Missing template file: {config.essay_file}")

    raw = config.essay_file.read_text(encoding="utf-8").rstrip("\n")
    template_display = raw
    template = normalize_spaces(raw)
    expected = strict_words(template)

    print(f"{C.BOLD}Essay Template Trainer{C.RESET}")
    print(f"{C.YELLOW}Hint rule: idle 5s show for 10s, then hide again.{C.RESET}")
    print(f"{C.CYAN}Template length: {len(expected)} words{C.RESET}")

    while True:
        print()
        action, text, elapsed_sec = typing_overlay_input(template, template_display, "Type template exactly:")
        text = normalize_spaces(text)

        if action == "quit":
            print("Bye.")
            return

        if not require_sentence_shape(text):
            print(f"{C.RED}Must start with uppercase and end with a period.{C.RESET}")
            continue

        actual = strict_words(text)
        score, total_words, detail = score_words(expected, actual)
        print(f"Score: {C.GREEN if score == total_words else C.YELLOW}{score}/{total_words}{C.RESET}")
        print(f"Time: {C.CYAN}{format_minutes_seconds(elapsed_sec)}{C.RESET} (mm:ss)")

        cmd = input("(r) Practice again, (q) Quit > ").strip().lower()
        if cmd == "q":
            print("Bye.")
            return


def main() -> None:
    config = Config()
    try:
        run_template_essay(config)
    except Exception as exc:
        print(f"{C.RED}Error: {exc}{C.RESET}")


if __name__ == "__main__":
    main()
