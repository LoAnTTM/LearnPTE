# PTE Console Trainer (macOS, Python)

A lightweight terminal-based trainer for core PTE practice tasks. This repository focuses on fast daily practice with local models and plain text datasets, so you can run everything directly on your machine without a web UI.

**Last updated:** February 2026

## Overview
This project is split into two standalone apps:
- `apps/app.py`: WFD + RS (loads and preloads TTS/STT models)
- `apps/writing.py`: Writing practice (Essay + Topic Sentences, no TTS/STT loading)

## Features

### 1) WFD (Write From Dictation) - `apps/app.py`
- Plays each sentence with Coqui TTS (single fixed model).
- You type exactly what you hear.
- Word-level scoring with strict accuracy.
- Requires first letter uppercase and ending period (`.`); otherwise score is `0`.
- Post-answer menu on every attempt: replay / next / quit.
- Supports both `Sequential` and `Random` order.

### 2) RS (Repeat Sentence) - `apps/app.py`
- Plays a sentence with Coqui TTS.
- Records your voice and transcribes with Vosk STT.
- Scores by comparing expected vs recognized words.
- Includes replay / next / quit flow.
- Supports `Sequential` and `Random` order.

### 3) Writing Practice - `apps/writing.py`
- Reads template from `docs/essay_template.txt`.
- Inline typing overlay for memorization practice.
- Idle-based hint reveal behavior.
- Built-in timer in `mm:ss` format.
- Controls: `Ctrl+S` submit, `Ctrl+Q` quit, `Enter` newline.
- After submit: shows score, time, and asks to continue or quit.

## Project Structure

```text
LearnPTE/
├─ apps/
│  ├─ app.py
│  └─ writing.py
├─ docs/
│  ├─ wfd_sentences.txt
│  ├─ rs_sentences.txt
│  ├─ essay_template.txt
│  └─ essay_sentences.txt
├─ Models/
├─ requirements.txt
└─ README.md
```

## Requirements
- macOS
- Python 3.10 (Conda environment recommended)
- Coqui TTS model: `tts_models/en/ljspeech/vits`
- Vosk model under `Models/vosk/` (or equivalent Vosk model folder inside `Models/`)
- For `vits`, system `espeak`/`espeak-ng` is required

## Installation

```bash
pip install -r requirements.txt
```

If TTS reports missing espeak backend:

```bash
brew install espeak-ng
```

## Run

### WFD + RS
```bash
python apps/app.py
```

### Writing (Essay + Topic Sentences)
```bash
python apps/writing.py
```

## Notes
- Sentence datasets are stored in `docs/`.
- If you move or rename dataset files, update paths in:
  - `apps/app.py`
  - `apps/writing.py`
