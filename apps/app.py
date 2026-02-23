import contextlib
import difflib
import io
import json
import os
import random
import re
import sys
import tempfile
import time
import shutil
import select
import termios
import tty
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import sounddevice as sd
import soundfile as sf
from TTS.api import TTS
from vosk import KaldiRecognizer, Model, SetLogLevel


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
    models_dir: Path = BASE_DIR / "Models"
    vosk_dir: Path = BASE_DIR / "Models" / "vosk"
    wfd_file: Path = BASE_DIR / "docs" / "wfd_sentences.txt"
    rs_file: Path = BASE_DIR / "docs" / "rs_sentences.txt"
    sample_rate: int = 16000
    rs_record_seconds: int = 20
    coqui_model_name: str = "tts_models/en/ljspeech/vits"


@dataclass
class WFDItem:
    en: str
    vi: str = ""


def load_sentences(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Cannot find file: {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    data = [line for line in lines if line]
    if not data:
        raise ValueError(f"No sentences found in {path}")
    return data


def load_wfd_items(path: Path) -> List[WFDItem]:
    if not path.exists():
        raise FileNotFoundError(f"Cannot find file: {path}")

    items: List[WFDItem] = []
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for raw in lines:
        line = re.sub(r"^\d+\.\s*", "", raw).strip()
        if not line:
            continue

        lowered = line.lower()
        # 2-line format support:
        # English sentence
        # -> Vietnamese translation
        if line.startswith("->") or line.startswith("→") or lowered.startswith("vi:"):
            if items:
                if lowered.startswith("vi:"):
                    vi = line[3:].strip()
                elif line.startswith("->"):
                    vi = line[2:].strip()
                else:
                    vi = line[1:].strip()
                items[-1].vi = vi
            continue

        en = line
        vi = ""
        for sep in ("||", "\t", " -> ", " => ", "→"):
            if sep in line:
                left, right = line.split(sep, 1)
                en = left.strip()
                vi = right.strip()
                break

        if en:
            items.append(WFDItem(en=en, vi=vi))

    if not items:
        raise ValueError(f"No WFD sentences found in {path}")
    return items


def strict_words(text: str) -> List[str]:
    return text.strip().split()


def spoken_words(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def score_words(expected: List[str], actual: List[str]) -> Tuple[int, int, List[Tuple[str, str]]]:
    total = len(expected)
    correct = 0
    detail: List[Tuple[str, str]] = []

    # Align by sequence so one missing/extra word doesn't make all following words "wrong".
    matcher = difflib.SequenceMatcher(a=expected, b=actual, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for idx in range(j1, j2):
                detail.append((actual[idx], "ok"))
            correct += i2 - i1
        elif tag == "replace":
            for idx in range(j1, j2):
                detail.append((actual[idx], "bad"))
            for idx in range(i1, i2):
                detail.append((f"[{expected[idx]}]", "missing"))
        elif tag == "delete":
            for idx in range(i1, i2):
                detail.append((f"[{expected[idx]}]", "missing"))
        elif tag == "insert":
            for idx in range(j1, j2):
                detail.append((actual[idx], "extra"))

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


class TTSEngine:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.tts = None

    def _coqui_cache_model_dir(self) -> Path:
        safe_name = self.config.coqui_model_name.replace("/", "--")
        return self.config.models_dir / "tts-cache" / "tts" / safe_name

    def ensure(self) -> None:
        if self.tts is not None:
            return

        tts_cache_dir = self.config.models_dir / "tts-cache"
        tts_cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TTS_HOME"] = str(tts_cache_dir.resolve())

        local_model_dirs = [
            self.config.models_dir / "coqui-model",
            self.config.models_dir / "tts_model",
        ]
        model_dir = next((p for p in local_model_dirs if (p / "config.json").exists()), None)
        if model_dir is not None:
            config_path = model_dir / "config.json"
            checkpoint = next(
                (
                    p
                    for p in model_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".pth", ".pt", ".onnx"}
                ),
                None,
            )
            if checkpoint is None:
                raise FileNotFoundError(f"Found {model_dir} but no checkpoint file (.pth/.pt/.onnx).")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.tts = TTS(model_path=str(checkpoint), config_path=str(config_path), progress_bar=False)
            return

        cache_model_dir = self._coqui_cache_model_dir()
        if cache_model_dir.exists():
            print(f"{C.YELLOW}Using Coqui model from local cache: {cache_model_dir}{C.RESET}")
        else:
            print(f"{C.YELLOW}Downloading Coqui model to: {cache_model_dir}{C.RESET}")

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.tts = TTS(model_name=self.config.coqui_model_name, progress_bar=False)

    def speak_once(self, text: str) -> None:
        self.ensure()
        assert self.tts is not None

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name

        kwargs = {"text": text, "file_path": wav_path}

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.tts.tts_to_file(**kwargs)

        audio, sr = sf.read(wav_path, dtype="float32")
        sd.play(audio, sr)
        sd.wait()
        Path(wav_path).unlink(missing_ok=True)


class STTEngine:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.model = None
        SetLogLevel(-1)

    def ensure(self) -> None:
        if self.model is not None:
            return

        candidates = [self.config.vosk_dir, self.config.models_dir / "vosk-model"]
        if self.config.models_dir.exists():
            candidates.extend(p for p in self.config.models_dir.iterdir() if p.is_dir())

        resolved = next(
            (
                p
                for p in candidates
                if (p / "conf/model.conf").exists() and (p / "am/final.mdl").exists()
            ),
            None,
        )
        if resolved is None:
            raise FileNotFoundError(
                "Cannot find a Vosk model folder. Expected one with conf/model.conf and am/final.mdl under Models/."
            )
        self.model = Model(str(resolved))

    def record_and_transcribe(self, duration_sec: int) -> str:
        self.ensure()
        assert self.model is not None

        print(
            f"{C.CYAN}Recording... speak now. "
            f"Press Enter to stop (auto-stop at {duration_sec}s).{C.RESET}"
        )
        recognizer = KaldiRecognizer(self.model, self.config.sample_rate)
        committed_text = ""
        last_live_text = ""

        def _render_live_partial(text: str) -> None:
            width = shutil.get_terminal_size((120, 24)).columns
            prefix_plain = "Live: "
            max_text_len = max(0, width - len(prefix_plain) - 1)
            visible_text = text if text else "(listening...)"
            clipped = visible_text[-max_text_len:] if max_text_len and len(visible_text) > max_text_len else visible_text
            sys.stdout.write("\r\033[2K")
            sys.stdout.write(f"{C.CYAN}Live:{C.RESET} {clipped}")
            sys.stdout.flush()

        started = time.time()
        stdin_fd = sys.stdin.fileno()
        old_term_attrs = None
        use_manual_stop = sys.stdin.isatty()
        if use_manual_stop:
            old_term_attrs = termios.tcgetattr(stdin_fd)
            tty.setcbreak(stdin_fd)
        print()
        _render_live_partial("")

        try:
            with sd.RawInputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="int16",
            ) as stream:
                while True:
                    if time.time() - started >= duration_sec:
                        break

                    if use_manual_stop:
                        ready, _, _ = select.select([stdin_fd], [], [], 0)
                        if ready:
                            key = os.read(stdin_fd, 1)
                            if key in {b"\n", b"\r"}:
                                break

                    data, overflowed = stream.read(4000)
                    if overflowed:
                        pass

                    audio_bytes = bytes(data)
                    if recognizer.AcceptWaveform(audio_bytes):
                        committed = json.loads(recognizer.Result()).get("text", "").strip()
                        if committed:
                            committed_text = f"{committed_text} {committed}".strip()
                    partial = json.loads(recognizer.PartialResult()).get("partial", "").strip()
                    live_text = f"{committed_text} {partial}".strip() if partial else committed_text
                    if live_text != last_live_text:
                        _render_live_partial(live_text)
                        last_live_text = live_text
        finally:
            if old_term_attrs is not None:
                termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_term_attrs)

        final_text = json.loads(recognizer.FinalResult()).get("text", "").strip()
        full_text = f"{committed_text} {final_text}".strip()
        if full_text:
            _render_live_partial(full_text)
        sys.stdout.write("\r\033[2K")
        sys.stdout.flush()
        print()
        return full_text


def pick_mode() -> str:
    print()
    print(f"{C.BOLD}Choose mode:{C.RESET}")
    print("  1) WFD")
    print("  2) RS")
    print("  q) Quit")
    return input("Select > ").strip().lower()


def pick_order() -> str:
    print("  a) Sequential")
    print("  b) Random")
    choice = input("Order > ").strip().lower()
    return "random" if choice == "b" else "sequential"


def sentence_iterator(sentences: List[str], order: str):
    idx = 0
    pool = sentences[:]
    if order == "random":
        random.shuffle(pool)
    while True:
        if idx >= len(pool):
            idx = 0
            if order == "random":
                random.shuffle(pool)
        yield pool[idx], idx + 1, len(pool)
        idx += 1


def run_wfd(config: Config, tts: TTSEngine) -> None:
    items = load_wfd_items(config.wfd_file)
    batch_size = 10

    pool = items[:]
    total = len(pool)
    total_batches = (total + batch_size - 1) // batch_size

    while True:
        print(f"{C.CYAN}Total WFD batches: {total_batches} (each batch has up to {batch_size} sentences){C.RESET}")
        raw_start = input(f"Start from batch (1-{total_batches}, default 1, q to quit) > ").strip().lower()
        if raw_start == "q":
            return
        if raw_start == "":
            start_batch = 1
            break
        if raw_start.isdigit() and 1 <= int(raw_start) <= total_batches:
            start_batch = int(raw_start)
            break
        print("Invalid batch.")

    print(f"{C.YELLOW}WFD: each sentence is played once only.{C.RESET}")

    def practice_sentence(item: WFDItem, label: str) -> bool:
        print()
        print(f"{C.BOLD}[WFD {label}]{C.RESET} Playing sentence now...")
        exp = strict_words(item.en)
        total_words = len(exp)

        while True:
            tts.speak_once(item.en)
            if item.vi:
                print(f"Vietnamese: {C.CYAN}{item.vi}{C.RESET}")
            answer = input("Type exactly what you heard ((n) next, (q) quit) > ").rstrip()
            action = answer.strip().lower()

            if action == "q":
                return False
            if action == "n":
                break

            if not require_sentence_shape(answer):
                print(f"{C.RED}Must start with uppercase and end with a period. Score: 0/{total_words}{C.RESET}")
                print(f"Correct answer: {C.CYAN}{item.en}{C.RESET}")
                retry = input("(r) Replay and retry, (n) Next, (q) Quit > ").strip().lower()
                if retry == "q":
                    return False
                if retry == "n":
                    break
                continue

            act = strict_words(answer)
            score, _, detail = score_words(exp, act)
            print_detail(detail)
            print(f"Score: {C.GREEN if score == total_words else C.YELLOW}{score}/{total_words}{C.RESET}")
            if score == total_words:
                print(f"{C.GREEN}Correct.{C.RESET}")
                next_action = input("(r) Replay, (n) Next, (q) Quit > ").strip().lower()
                if next_action == "q":
                    return False
                if next_action == "n":
                    break
                continue

            print(f"Correct answer: {C.CYAN}{item.en}{C.RESET}")
            retry = input("(r) Replay and retry, (n) Next, (q) Quit > ").strip().lower()
            if retry == "q":
                return False
            if retry == "n":
                break
        return True

    for batch_idx in range(start_batch - 1, total_batches):
        start = batch_idx * batch_size
        batch = pool[start : start + batch_size]
        active_batch = batch[:]

        while True:
            for i, item in enumerate(active_batch, start=1):
                label = f"batch {batch_idx + 1}/{total_batches} | {i}/{len(active_batch)}"
                if not practice_sentence(item, label):
                    return

            print()
            cmd = input(
                f"Batch {batch_idx + 1}/{total_batches} done: (r) Random these {len(batch)} sentences, "
                "(n) Next batch, (q) Quit > "
            ).strip().lower()
            if cmd == "q":
                return
            if cmd == "n":
                break

            active_batch = batch[:]
            random.shuffle(active_batch)


def run_rs(config: Config, tts: TTSEngine, stt: STTEngine) -> None:
    sentences = load_sentences(config.rs_file)
    batch_size = 10

    pool = sentences[:]
    total = len(pool)
    total_batches = (total + batch_size - 1) // batch_size

    while True:
        print(f"{C.CYAN}Total RS batches: {total_batches} (each batch has up to {batch_size} sentences){C.RESET}")
        raw_start = input(f"Start from batch (1-{total_batches}, default 1, q to quit) > ").strip().lower()
        if raw_start == "q":
            return
        if raw_start == "":
            start_batch = 1
            break
        if raw_start.isdigit() and 1 <= int(raw_start) <= total_batches:
            start_batch = int(raw_start)
            break
        print("Invalid batch.")

    print(f"{C.YELLOW}RS: listen once, then repeat by voice.{C.RESET}")

    def practice_sentence(sentence: str, label: str) -> bool:
        def replay_sentence() -> None:
            tts.speak_once(sentence)
            print(f"Sentence: {C.CYAN}{sentence}{C.RESET}")

        print()
        print(f"{C.BOLD}[RS {label}]{C.RESET} Playing sentence now...")
        replay_sentence()
        expected = spoken_words(sentence)
        total_words = len(expected)

        while True:
            cmd = input("Press Enter to record, (r) replay, (n) next, (q) quit > ").strip().lower()
            if cmd == "q":
                return False
            if cmd == "n":
                break
            if cmd == "r":
                replay_sentence()
                continue

            spoken_text = stt.record_and_transcribe(config.rs_record_seconds)
            print(f"You said: {C.CYAN}{spoken_text or '(empty)'}{C.RESET}")

            actual = spoken_words(spoken_text)
            score, _, detail = score_words(expected, actual)
            print_detail(detail)
            print(f"Score: {C.GREEN if score == total_words else C.YELLOW}{score}/{total_words}{C.RESET}")
            print(f"Correct answer: {C.CYAN}{sentence}{C.RESET}")

            retry = input("(r) Replay and retry, (n) Next, (q) Quit > ").strip().lower()
            if retry == "q":
                return False
            if retry == "n":
                break
            replay_sentence()
        return True

    for batch_idx in range(start_batch - 1, total_batches):
        start = batch_idx * batch_size
        batch = pool[start : start + batch_size]
        active_batch = batch[:]

        while True:
            for i, sentence in enumerate(active_batch, start=1):
                label = f"batch {batch_idx + 1}/{total_batches} | {i}/{len(active_batch)}"
                if not practice_sentence(sentence, label):
                    return

            print()
            cmd = input(
                f"Batch {batch_idx + 1}/{total_batches} done: (r) Random these {len(batch)} sentences, "
                "(n) Next batch, (q) Quit > "
            ).strip().lower()
            if cmd == "q":
                return
            if cmd == "n":
                break

            active_batch = batch[:]
            random.shuffle(active_batch)


def check_paths(config: Config) -> None:
    required = [config.wfd_file, config.rs_file, config.models_dir]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print(f"{C.RED}Missing required paths:{C.RESET}")
        for p in missing:
            print(f"- {p}")
        print("Create them first, then rerun.")
        sys.exit(1)


def main() -> None:
    config = Config()
    tts = TTSEngine(config)
    stt = STTEngine(config)

    print(f"{C.BOLD}PTE Console Trainer{C.RESET}")

    check_paths(config)
    print(f"{C.YELLOW}Preloading models...{C.RESET}")
    try:
        tts.ensure()
        print(f"{C.GREEN}TTS ready.{C.RESET}")
    except Exception as exc:
        print(f"{C.RED}TTS preload failed: {exc}{C.RESET}")
    try:
        stt.ensure()
        print(f"{C.GREEN}STT ready.{C.RESET}")
    except Exception as exc:
        print(f"{C.RED}STT preload failed: {exc}{C.RESET}")

    while True:
        choice = pick_mode()
        try:
            if choice == "1":
                run_wfd(config, tts)
            elif choice == "2":
                run_rs(config, tts, stt)
            elif choice == "q":
                print("Bye.")
                return
            else:
                print("Invalid option.")
        except Exception as exc:
            print(f"{C.RED}Error: {exc}{C.RESET}")


if __name__ == "__main__":
    main()
