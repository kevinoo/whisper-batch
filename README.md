# WhisperBatch

WhisperBatch is a lightweight command-line tool for transcribing multiple MP3 files into plain-text files using [faster-whisper](https://github.com/SYSTRAN/faster-whisper).

It can run on a CPU or an NVIDIA GPU. With automatic device selection enabled, WhisperBatch tries to initialize CUDA and falls back to the CPU if CUDA or the model cannot be initialized.

## Features

- Batch-processes `.mp3` files from the `audio/` directory.
- Saves one UTF-8 `.txt` transcript per audio file in `transcripts/`.
- Supports CPU processing and NVIDIA CUDA acceleration.
- Automatically detects CUDA availability when `device = "auto"` is selected.
- Supports configurable Whisper models, transcription language, beam size, VAD filtering, and worker count.
- Prints a lightweight, pipe-separated summary with audio duration, processing time, real-time speed factor, and file status.
- Can skip files that already have a transcript.
- Can optionally delete an MP3 after its non-empty transcript has been saved successfully.
- Keeps the original audio file if transcription fails or produces an empty result.
- Creates `config.toml` from `config.toml.example` on the first run.
- Merges local settings with built-in defaults, so new configuration options can be introduced without requiring an existing `config.toml` to be recreated.

## Requirements

- Python 3.14 or newer (`tomllib`, used to read the configuration file, is included in the Python standard library from 3.14 onwards).
- An Internet connection on the first run to download the selected Whisper model.
- No separate FFmpeg installation is normally required. `faster-whisper` uses PyAV, which provides the required FFmpeg libraries through its binary packages.

## Installation

### Linux and macOS

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/kevinoo/whisper-batch.git
cd whisper-batch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
git clone https://github.com/kevinoo/whisper-batch.git
cd whisper-batch
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Replace `kevinoo` with the GitHub account or organization that hosts the repository.

On the first run, WhisperBatch creates `config.toml` by copying `config.toml.example`. Edit `config.toml` to customize the settings for your machine. This local file is excluded from Git.

## NVIDIA GPU acceleration

GPU acceleration requires an NVIDIA GPU, a compatible NVIDIA driver, and the CUDA/cuDNN runtime libraries supported by the installed version of CTranslate2.

The CUDA requirements file provided by this project is intended for **Linux** and installs the NVIDIA CUDA 12 cuBLAS and cuDNN 9 Python packages in addition to the standard requirements.

After activating the virtual environment, run:

```bash
pip install -r requirements-cuda-linux.txt
```

Then start the application using the launcher:

```bash
./run.sh
```

`run.sh` exposes the NVIDIA libraries installed in the virtual environment before Python starts, which helps CTranslate2 locate them. You can also run `python main.py` directly when the CUDA runtime libraries are already configured and discoverable by your system.

### Windows CUDA

The included `requirements-cuda-linux.txt` and `run.sh` are Linux-specific. On Windows, install a compatible NVIDIA driver and make the CUDA/cuDNN runtime DLLs required by CTranslate2 available through `PATH`. Then run the application from the activated virtual environment:

```powershell
python main.py
```

### Device selection

Set `hardware.device` in `config.toml` to one of the following values:

| Value | Behaviour |
|---|---|
| `auto` | Try CUDA first; use the CPU if CUDA detection or model initialization fails. |
| `cpu` | Always use the CPU. |
| `cuda` | Require CUDA. Stop with an error if a CUDA device or the model runtime is unavailable. |

In `auto` mode, fallback to the CPU happens during device detection or model initialization. An error that occurs later while transcribing an individual file is reported for that file; that file is not automatically retried on the CPU.

## Usage

1. Place the MP3 files you want to transcribe in `audio/`.
2. Activate the virtual environment.
3. Start WhisperBatch:

   ```bash
   python main.py
   ```

   On Linux, when using the NVIDIA Python runtime packages installed with `requirements-cuda-linux.txt`, start it with `./run.sh` instead.

Transcripts are written to `transcripts/` using the same base filename as the source audio file. For example:

```text
audio/interview.mp3
transcripts/interview.txt
```

The model is downloaded and cached by `faster-whisper`; model files are not stored in this repository.

## Configuration

All user settings are stored in `config.toml`. The example file contains the default configuration:

```toml
[paths]
base_dir = "."
audio_dir = "audio"
output_dir = "transcripts"

[model]
name = "small"
language = "it"
beam_size = 5
vad_filter = true

[hardware]
device = "auto"
cpu_compute_type = "int8"
cpu_threads = 8
gpu_compute_type = "float16"

[processing]
num_workers = 1
skip_existing = true
delete_audio_after_transcription = true
```

### Settings reference

| Section | Setting | Default | Description |
|---|---|---:|---|
| `paths` | `base_dir` | `"."` | Base directory used to resolve the audio and transcript paths. Relative paths are resolved from the project directory. |
| `paths` | `audio_dir` | `"audio"` | Directory containing the input MP3 files. |
| `paths` | `output_dir` | `"transcripts"` | Directory where transcript files are saved. |
| `model` | `name` | `"small"` | Whisper model name, for example `tiny`, `base`, `small`, `medium`, or `large-v3`. |
| `model` | `language` | `"it"` | Language code. Set to `"auto"` to let the model detect the language. |
| `model` | `beam_size` | `5` | Beam size used during decoding. |
| `model` | `vad_filter` | `true` | Enable the voice activity detection filter. |
| `hardware` | `device` | `"auto"` | Processing device: `auto`, `cpu`, or `cuda`. |
| `hardware` | `cpu_compute_type` | `"int8"` | Computation type used on the CPU. |
| `hardware` | `cpu_threads` | `8` | Number of CPU threads used by the model. |
| `hardware` | `gpu_compute_type` | `"float16"` | Computation type used on the GPU. |
| `processing` | `num_workers` | `1` | Number of model workers. |
| `processing` | `skip_existing` | `true` | Skip an MP3 when a transcript with the same base filename already exists. |
| `processing` | `delete_audio_after_transcription` | `true` | Delete the source MP3 after a non-empty transcript has been saved successfully. |

### Important: source file deletion

`delete_audio_after_transcription` is enabled by default. When it is `true`, the original MP3 is deleted after its transcript has been saved successfully.

Set it to `false` to keep the original audio files:

```toml
[processing]
delete_audio_after_transcription = false
```

A source MP3 is not deleted if transcription fails, produces no text, or the transcript cannot be saved.

## Output and error handling

For each file, the terminal prints one pipe-separated row with these columns:

- **File:** the source MP3 filename. The filename column is sized for 30 characters; longer names are not truncated and may make that row slightly misaligned.
- **Duration:** the duration of the source audio.
- **Processing:** the time spent generating the transcript.
- **Speed:** processing speed relative to real time (for example, `2.00x` means the audio was processed twice as fast as its playback duration).
- **Status:** completed, skipped because a transcript already exists, or failed.

Example:

```text
  # | File                           | Duration | Processing |   Speed | Status
----+--------------------------------+----------+------------+---------+--------
  1 | interview.mp3                  |    30:00 |      58.3s | 30.86x  | Completed (MP3 deleted)
  2 | meeting-recording.mp3           |    12:45 |      42.1s | 18.18x  | Skipped (existing)
```

Transcripts are first written to a temporary file and then moved to their final `.txt` filename. This avoids leaving a partially written final transcript if saving fails. Errors are collected and displayed in the final summary; other files continue to be processed.

## Repository structure

```text
whisper-batch/
├── audio/
│   └── .gitkeep
├── transcripts/
│   └── .gitkeep
├── .gitattributes
├── .gitignore
├── config.toml.example
├── main.py
├── README.md
├── requirements.txt
├── requirements-cuda-linux.txt
└── run.sh
```

## Privacy and Git

Input audio files, generated transcripts, and the local `config.toml` are excluded from Git by `.gitignore`. Audio and transcript files may contain private or sensitive information; review them before sharing or committing anything to the repository.

## References

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [CTranslate2 documentation](https://opennmt.net/CTranslate2/)
