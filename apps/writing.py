import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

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


BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    essay_file: Path = BASE_DIR / "docs" / "essay_template.txt"
    sentences_file: Path = BASE_DIR / "docs" / "essay_sentences.txt"


@dataclass
class SentenceItem:
    en: str
    vi: str = ""


def load_topic_sentences(path: Path) -> Dict[str, Dict[str, List[SentenceItem]]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing topic sentences file: {path}")

    topics: Dict[str, Dict[str, List[SentenceItem]]] = {}
    current_topic = ""
    current_section = ""
    last_item: SentenceItem | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        header = re.match(r"^\[(.+)\]$", line)
        if header:
            tag = header.group(1).strip()
            tag_l = tag.lower()
            if tag_l in {"benefits", "harms"}:
                current_section = tag_l
                continue

            current_topic = tag
            topics[current_topic] = {"benefits": [], "harms": []}
            current_section = ""
            last_item = None
            continue

        if current_topic and current_section in {"benefits", "harms"}:
            lowered = line.lower()
            if line.startswith("->") or line.startswith("→") or lowered.startswith("vi:"):
                if not last_item:
                    continue
                if lowered.startswith("vi:"):
                    vi_text = line[3:].strip()
                elif line.startswith("->"):
                    vi_text = line[2:].strip()
                else:
                    vi_text = line[1:].strip()
                last_item.vi = vi_text
                continue

            if lowered.startswith("en:"):
                en_text = line[3:].strip()
            else:
                en_text = line

            if not en_text:
                continue
            last_item = SentenceItem(en=en_text, vi="")
            topics[current_topic][current_section].append(last_item)

    # Keep only valid topics with both groups and at least one sentence.
    valid_topics: Dict[str, Dict[str, List[SentenceItem]]] = {}
    for topic, groups in topics.items():
        if groups["benefits"] and groups["harms"]:
            valid_topics[topic] = groups

    if not valid_topics:
        raise ValueError(
            "No valid topics found in sentences file. Expected format: "
            "[Topic], [Benefits], sentences..., [Harms], sentences..."
        )
    return valid_topics


def strict_words(text: str) -> List[str]:
    return text.strip().split()


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def score_words(expected: List[str], actual: List[str]) -> Tuple[int, int]:
    total = len(expected)
    max_len = max(len(expected), len(actual))
    correct = 0
    for i in range(max_len):
        exp = expected[i] if i < len(expected) else ""
        act = actual[i] if i < len(actual) else ""
        if exp == act and exp:
            correct += 1
    return correct, total


def require_sentence_shape(text: str) -> bool:
    return bool(text) and text[0].isupper() and text.endswith(".")


def format_minutes_seconds(total_seconds: float) -> str:
    seconds = max(0, int(round(total_seconds)))
    mins, secs = divmod(seconds, 60)
    return f"{mins:02d}:{secs:02d}"


def split_paragraphs(raw_text: str) -> List[str]:
    parts = re.split(r"\n\s*\n", raw_text.strip())
    return [p.strip() for p in parts if p.strip()]


def typing_overlay_input(
    expected_text: str,
    display_text: str,
    title: str = "",
    vi_meaning: str = "",
    elapsed_offset_sec: float = 0.0,
    timer_label: str = "Time",
    auto_submit_exact: bool = False,
) -> Tuple[str, str, float]:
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
        frags.append(("class:hint", "Ctrl+Q: back | Ctrl+S: submit | Enter: newline\n"))
        elapsed_now = elapsed_offset_sec + (time.monotonic() - attempt_started_at)
        frags.append(("class:hint", f"{timer_label}: {format_minutes_seconds(elapsed_now)} (mm:ss)\n"))
        if vi_meaning:
            frags.append(("class:meaning_label", "Vietnamese meaning: "))
            frags.append(("class:meaning_text", vi_meaning + "\n"))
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
        state["action"] = "back"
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
        typed.append("\n")
        hint_state["last_key_time"] = time.time()
        hint_state["reveal_started_at"] = None

    @kb.add("<any>")
    def _(event):
        ch = event.data
        if ch and ch.isprintable():
            typed.append(ch)
            hint_state["last_key_time"] = time.time()
            hint_state["reveal_started_at"] = None
            if auto_submit_exact:
                current = normalize_spaces("".join(typed))
                target = normalize_spaces(expected_text)
                if current == target and require_sentence_shape(current):
                    state["action"] = "submit"
                    event.app.exit()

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
                "meaning_label": "fg:ansicyan bold",
                "meaning_text": "fg:ansiwhite",
            }
        ),
        refresh_interval=0.2,
    )
    app.run()
    elapsed_sec = time.monotonic() - attempt_started_at
    return state["action"], "".join(typed), elapsed_sec


def practice_text(
    display_text: str,
    expected_text: str,
    title: str,
    vi_meaning: str = "",
    auto_continue: bool = False,
    elapsed_offset_sec: float = 0.0,
    timer_label: str = "Time",
    auto_submit_exact: bool = False,
) -> str:
    expected = strict_words(expected_text)
    while True:
        print()
        action, text, elapsed_sec = typing_overlay_input(
            expected_text,
            display_text,
            title,
            vi_meaning=vi_meaning,
            elapsed_offset_sec=elapsed_offset_sec,
            timer_label=timer_label,
            auto_submit_exact=auto_submit_exact,
        )
        text = normalize_spaces(text)

        if action == "quit":
            return "quit"
        if action == "back":
            return "back"

        if not require_sentence_shape(text):
            print(f"{C.RED}Must start with uppercase and end with a period.{C.RESET}")
            continue

        actual = strict_words(text)
        score, total_words = score_words(expected, actual)
        print(f"Score: {C.GREEN if score == total_words else C.YELLOW}{score}/{total_words}{C.RESET}")
        total_elapsed = elapsed_offset_sec + elapsed_sec
        print(f"{timer_label}: {C.CYAN}{format_minutes_seconds(total_elapsed)}{C.RESET} (mm:ss)")

        if auto_continue:
            return "continue"

        cmd = input("(r) Practice again, (c) Change, (q) Quit > ").strip().lower()
        if cmd == "":
            continue
        if cmd == "q":
            return "quit"
        if cmd == "c":
            return "change"


def practice_sentence_item(item: SentenceItem, title: str, auto_continue: bool = False) -> str:
    return practice_text(item.en, item.en, title, vi_meaning=item.vi, auto_continue=auto_continue)


def run_sentence_batch(topic_name: str, label: str, items: List[SentenceItem]) -> str:
    total_elapsed = 0.0
    for idx, sentence in enumerate(items, start=1):
        expected = strict_words(sentence.en)
        while True:
            print()
            action, text, elapsed_sec = typing_overlay_input(
                sentence.en,
                sentence.en,
                f"[{topic_name}] {label} {idx}/{len(items)}",
                vi_meaning=sentence.vi,
                elapsed_offset_sec=total_elapsed,
                timer_label="Total time",
                auto_submit_exact=True,
            )
            text = normalize_spaces(text)
            total_elapsed += elapsed_sec

            if action == "quit":
                return "quit"
            if action == "back":
                return "back"

            if not require_sentence_shape(text):
                print(f"{C.RED}Must start with uppercase and end with a period.{C.RESET}")
                continue

            actual = strict_words(text)
            score, total_words = score_words(expected, actual)
            print(f"Score: {C.GREEN if score == total_words else C.YELLOW}{score}/{total_words}{C.RESET}")
            print(f"Total time: {C.CYAN}{format_minutes_seconds(total_elapsed)}{C.RESET} (mm:ss)")
            if score == total_words:
                break
            print(f"{C.YELLOW}Not exact yet. Retry this sentence.{C.RESET}")

    # print(f"{C.GREEN}Batch complete.{C.RESET} Total time: {C.CYAN}{format_minutes_seconds(total_elapsed)}{C.RESET} (mm:ss)")
    return "done"


def pick_writing_mode() -> str:
    print()
    print(f"{C.BOLD}Writing mode:{C.RESET}")
    print("  1) Write Essay")
    print("  2) Write Sentences")
    print("  q) Quit")
    return input("Select > ").strip().lower()


def run_essay_mode(config: Config) -> str:
    if not config.essay_file.exists():
        raise FileNotFoundError(f"Missing template file: {config.essay_file}")

    raw = config.essay_file.read_text(encoding="utf-8").rstrip("\n")
    paragraphs = split_paragraphs(raw)

    while True:
        print()
        print(f"{C.BOLD}Essay scope:{C.RESET}")
        print("  a) Full template")
        for idx, para in enumerate(paragraphs, start=1):
            words = len(strict_words(normalize_spaces(para)))
            print(f"  {idx}) Paragraph {idx} ({words} words)")
        print("  b) Back")
        print("  q) Quit")
        choice = input("Select > ").strip().lower()

        if choice == "q":
            return "quit"
        if choice == "b":
            return "back"
        if choice == "a":
            display = raw
            expected = normalize_spaces(raw)
            result = practice_text(display, expected, "Type full template exactly:")
            if result == "quit":
                return "quit"
            continue
        if choice.isdigit() and 1 <= int(choice) <= len(paragraphs):
            para = paragraphs[int(choice) - 1]
            result = practice_text(para, normalize_spaces(para), f"Type paragraph {choice} exactly:")
            if result == "quit":
                return "quit"
            continue

        print("Invalid option.")


def run_sentence_mode(config: Config) -> str:
    topic_map = load_topic_sentences(config.sentences_file)
    topics = list(topic_map.keys())

    while True:
        print()
        print(f"{C.BOLD}Sentence topics:{C.RESET}")
        for i, topic in enumerate(topics, start=1):
            print(f"  {i}) {topic}")
        print("  b) Back")
        print("  q) Quit")
        choice = input("Select topic > ").strip().lower()

        if choice == "q":
            return "quit"
        if choice == "b":
            return "back"
        if not choice.isdigit() or not (1 <= int(choice) <= len(topics)):
            print("Invalid option.")
            continue

        topic_name = topics[int(choice) - 1]
        groups = topic_map[topic_name]
        benefits = groups["benefits"]
        harms = groups["harms"]
        sentences = benefits + harms

        while True:
            print()
            print(f"{C.BOLD}{topic_name}{C.RESET}")
            print(f"  a) Practice all {len(sentences)} sentences")
            print(f"  g) Practice benefits only ({len(benefits)} sentences)")
            print(f"  h) Practice harms only ({len(harms)} sentences)")
            print("  -- Benefits --")
            for idx in range(1, len(benefits) + 1):
                print(f"  {idx}) Benefit sentence {idx}")
            print("  -- Harms --")
            for idx in range(1, len(harms) + 1):
                num = len(benefits) + idx
                print(f"  {num}) Harm sentence {idx}")
            print("  t) Change topic")
            print("  b) Back")
            print("  q) Quit")
            sub = input("Select > ").strip().lower()

            if sub == "q":
                return "quit"
            if sub in {"b", "t"}:
                break

            if sub == "a":
                result = run_sentence_batch(topic_name, "Sentence", sentences)
                if result == "quit":
                    return "quit"
                if result == "back":
                    continue
                continue

            if sub == "g":
                result = run_sentence_batch(topic_name, "Benefit", benefits)
                if result == "quit":
                    return "quit"
                continue

            if sub == "h":
                result = run_sentence_batch(topic_name, "Harm", harms)
                if result == "quit":
                    return "quit"
                continue

            if sub.isdigit() and 1 <= int(sub) <= len(sentences):
                idx = int(sub) - 1
                result = practice_sentence_item(
                    sentences[idx],
                    f"[{topic_name}] Sentence {idx + 1}/6",
                )
                continue

            print("Invalid option.")


def main() -> None:
    config = Config()
    print(f"{C.BOLD}Writing Trainer{C.RESET}")

    while True:
        try:
            choice = pick_writing_mode()
            if choice == "1":
                result = run_essay_mode(config)
                if result == "quit":
                    print("Bye.")
                    return
            elif choice == "2":
                result = run_sentence_mode(config)
                if result == "quit":
                    print("Bye.")
                    return
            elif choice == "q":
                print("Bye.")
                return
            else:
                print("Invalid option.")
        except Exception as exc:
            print(f"{C.RED}Error: {exc}{C.RESET}")


if __name__ == "__main__":
    main()
