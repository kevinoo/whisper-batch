from __future__ import annotations

import ctypes
import importlib
import os
import shutil
import sys
import time
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Any

import ctranslate2
from faster_whisper import WhisperModel
from rich.console import Console
from rich.table import Table


PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = PROJECT_DIR / "config.toml"
CONFIG_EXAMPLE_FILE = PROJECT_DIR / "config.toml.example"
CONSOLE = Console()

DEFAULT_CONFIG: dict[str, Any] = {
    "paths": {
        "base_dir": ".",
        "audio_dir": "audio",
        "output_dir": "transcripts",
    },
    "model": {
        "name": "small",
        "language": "it",
        "beam_size": 5,
        "vad_filter": True,
    },
    "hardware": {
        "device": "auto",
        "cpu_compute_type": "int8",
        "cpu_threads": 8,
        "gpu_compute_type": "float16",
    },
    "processing": {
        "num_workers": 1,
        "delete_audio_after_transcription": True,
        "skip_existing": True,
    },
}

# Keep DLL directory handles alive on Windows for the whole process.
_DLL_DIRECTORY_HANDLES: list[Any] = []


def deep_merge(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return defaults overlaid with user values, preserving new default keys."""
    merged = deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_configuration() -> dict[str, Any]:
    if not CONFIG_FILE.exists():
        if not CONFIG_EXAMPLE_FILE.exists():
            raise FileNotFoundError(f"Configuration file not found: {CONFIG_EXAMPLE_FILE}")
        shutil.copy2(CONFIG_EXAMPLE_FILE, CONFIG_FILE)
        CONSOLE.print("[green]Created config.toml from the example configuration.[/green]")

    with CONFIG_FILE.open("rb") as config_file:
        user_config = tomllib.load(config_file)

    if not isinstance(user_config, dict):
        raise ValueError("config.toml does not contain a valid TOML configuration.")

    return deep_merge(DEFAULT_CONFIG, user_config)


def resolve_directory(base_dir: Path, configured_path: str) -> Path:
    path = Path(configured_path).expanduser()
    return (path if path.is_absolute() else base_dir / path).resolve()


def prepare_directories(config: dict[str, Any]) -> tuple[Path, Path]:
    paths = config["paths"]
    configured_base = Path(paths["base_dir"]).expanduser()
    base_dir = (configured_base if configured_base.is_absolute() else PROJECT_DIR / configured_base).resolve()
    audio_dir = resolve_directory(base_dir, paths["audio_dir"])
    output_dir = resolve_directory(base_dir, paths["output_dir"])
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir, output_dir


def _package_library_directories(package_name: str) -> list[Path]:
    try:
        package = importlib.import_module(package_name)
    except ImportError:
        return []

    package_paths = getattr(package, "__path__", [])
    directories: list[Path] = []
    for package_path in package_paths:
        package_root = Path(package_path)
        for folder_name in ("bin", "lib"):
            candidate = package_root / folder_name
            if candidate.is_dir():
                directories.append(candidate)
    return directories


def load_nvidia_libraries() -> list[str]:
    """Make pip-installed NVIDIA runtime libraries discoverable where possible."""
    loaded: list[str] = []
    library_directories = (
            _package_library_directories("nvidia.cublas")
            + _package_library_directories("nvidia.cudnn")
    )

    if not library_directories:
        return loaded

    if sys.platform == "win32":
        for directory in library_directories:
            try:
                _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(directory)))
                loaded.append(str(directory))
            except (AttributeError, OSError):
                continue
        return loaded

    if sys.platform.startswith("linux"):
        # The launcher script sets LD_LIBRARY_PATH before Python starts. These
        # explicit loads are an additional best-effort fallback.
        mode = getattr(ctypes, "RTLD_GLOBAL", 0)
        preferred_names = ("libcublasLt.so", "libcublas.so", "libcudnn.so")
        candidates: list[Path] = []
        for preferred in preferred_names:
            candidates.extend(
                path for directory in library_directories
                for path in directory.glob(f"{preferred}*")
            )
        for directory in library_directories:
            candidates.extend(path for path in directory.glob("*.so*") if path not in candidates)

        for library_path in candidates:
            try:
                ctypes.CDLL(str(library_path), mode=mode)
                loaded.append(str(library_path))
            except OSError:
                # CUDA availability is tested separately via CTranslate2.
                continue

    return loaded


def detect_cuda() -> tuple[bool, int, str | None]:
    try:
        device_count = ctranslate2.get_cuda_device_count()
        return device_count > 0, device_count, None
    except Exception as exc:  # CTranslate2 can raise when runtime libraries are missing.
        return False, 0, str(exc)


def build_model(config: dict[str, Any]) -> tuple[WhisperModel, str, str]:
    hardware = config["hardware"]
    model_config = config["model"]
    requested_device = str(hardware["device"]).lower()

    if requested_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("hardware.device must be 'auto', 'cpu' or 'cuda'.")

    if requested_device in {"auto", "cuda"}:
        load_nvidia_libraries()
        cuda_available, cuda_count, cuda_error = detect_cuda()
        if requested_device == "cuda" and not cuda_available:
            details = f" Details: {cuda_error}" if cuda_error else ""
            raise RuntimeError(
                "CUDA was requested but is not available. "
                "Check the NVIDIA driver, CUDA 12 and cuDNN 9 installation." + details
            )
        if requested_device == "auto" and not cuda_available:
            reason = f" ({cuda_error})" if cuda_error else ""
            CONSOLE.print(f"[yellow]CUDA is unavailable{reason}: falling back to CPU.[/yellow]")

        if cuda_available:
            try:
                CONSOLE.print(f"NVIDIA GPU detected: {cuda_count} device(s). Loading model...")
                model = WhisperModel(
                    model_config["name"],
                    device="cuda",
                    compute_type=hardware["gpu_compute_type"],
                    num_workers=int(config["processing"]["num_workers"]),
                )
                return model, "cuda", str(hardware["gpu_compute_type"])
            except Exception as exc:
                if requested_device == "cuda":
                    raise RuntimeError(f"Could not initialize the model on CUDA: {exc}") from exc
                CONSOLE.print(f"[yellow]CUDA model initialization failed ({exc}). Falling back to CPU.[/yellow]")

    cpu_threads = max(1, int(hardware["cpu_threads"]))
    compute_type = str(hardware["cpu_compute_type"])
    CONSOLE.print(f"Loading model on CPU ({cpu_threads} thread, {compute_type})...")
    model = WhisperModel(
        model_config["name"],
        device="cpu",
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        num_workers=int(config["processing"]["num_workers"]),
    )
    return model, "cpu", compute_type


def format_duration(seconds: float | int | None) -> str:
    total_seconds = max(0, int(seconds or 0))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def format_elapsed(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f}s"
    return format_duration(seconds)


def get_audio_files(audio_dir: Path) -> list[Path]:
    return sorted(
        (path for path in audio_dir.iterdir() if path.is_file() and path.suffix.lower() == ".mp3"),
        key=lambda path: path.name.casefold(),
    )


def make_table(rows: list[dict[str, str]] | None = None) -> Table:
    """Build a fresh Rich table from the current display rows."""
    table = Table(title="Audio transcription", expand=True)
    table.add_column("#", justify="right", style="dim", width=4)
    table.add_column("File", overflow="ellipsis", ratio=5)
    table.add_column("Duration", justify="right", width=9)
    table.add_column("Processing", justify="right", width=12)
    table.add_column("Speed", justify="right", width=10)
    table.add_column("Status", width=19)

    for row in rows or []:
        table.add_row(
            row["number"],
            row["file"],
            row["duration"],
            row["processing"],
            row["speed"],
            row["status"],
        )

    return table


def transcribe_file(
        model: WhisperModel,
        audio_file: Path,
        output_file: Path,
        config: dict[str, Any],
) -> tuple[float, float]:
    model_config = config["model"]
    started_at = time.perf_counter()

    language = model_config.get("language")
    if isinstance(language, str) and language.strip().lower() in {"", "auto", "none"}:
        language = None

    segments, info = model.transcribe(
        str(audio_file),
        language=language,
        beam_size=int(model_config["beam_size"]),
        vad_filter=bool(model_config["vad_filter"]),
    )

    # faster-whisper returns a lazy generator: consume it to complete transcription.
    transcript_parts = [segment.text.strip() for segment in segments if segment.text.strip()]
    elapsed = time.perf_counter() - started_at
    transcript = " ".join(transcript_parts).strip()

    if not transcript:
        raise ValueError("The transcription is empty. The original audio file has been kept.")

    temporary_file = output_file.with_suffix(output_file.suffix + ".tmp")
    try:
        temporary_file.write_text(transcript + "\n", encoding="utf-8")
        temporary_file.replace(output_file)
    except Exception:
        temporary_file.unlink(missing_ok=True)
        raise

    audio_duration = float(getattr(info, "duration", 0.0) or 0.0)
    return audio_duration, elapsed


def process_audio_files(
        model: WhisperModel,
        config: dict[str, Any],
        audio_dir: Path,
        output_dir: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    audio_files = get_audio_files(audio_dir)
    if not audio_files:
        CONSOLE.print(f"[yellow]No MP3 files found in {audio_dir}.[/yellow]")
        return [], []

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    display_rows: list[dict[str, str]] = []
    processing_config = config["processing"]
    delete_audio = bool(processing_config["delete_audio_after_transcription"])
    skip_existing = bool(processing_config["skip_existing"])

    from rich.live import Live

    # Rich Table rows are not designed for direct cell mutation. Keep the row
    # values separately and provide Live with a newly built table on each update.
    with Live(make_table(), console=CONSOLE, refresh_per_second=4, vertical_overflow="visible") as live:
        for index, audio_file in enumerate(audio_files, start=1):
            output_file = output_dir / f"{audio_file.stem}.txt"

            row = {
                "number": str(index),
                "file": audio_file.name,
                "duration": "—",
                "processing": "—",
                "speed": "—",
                "status": "",
            }
            display_rows.append(row)

            if skip_existing and output_file.exists():
                row["status"] = "[dim]Skipped (existing)[/dim]"
                results.append({"status": "skipped", "file": audio_file.name})
                live.update(make_table(display_rows), refresh=True)
                continue

            row["status"] = "[yellow]In progress[/yellow]"
            live.update(make_table(display_rows), refresh=True)

            try:
                audio_duration, elapsed = transcribe_file(model, audio_file, output_file, config)
                speed = audio_duration / elapsed if elapsed > 0 else 0.0
                status = "[green]Completed[/green]"

                if delete_audio:
                    try:
                        audio_file.unlink()
                        status = "[green]Completed (MP3 deleted)[/green]"
                    except OSError as exc:
                        status = "[yellow]TXT saved, MP3 kept[/yellow]"
                        errors.append(
                            f"{audio_file.name}: transcription saved, but could not delete the MP3: {exc}"
                        )

                row.update({
                    "duration": format_duration(audio_duration),
                    "processing": format_elapsed(elapsed),
                    "speed": f"{speed:.2f}x",
                    "status": status,
                })
                results.append({
                    "status": "success",
                    "file": audio_file.name,
                    "duration": audio_duration,
                    "elapsed": elapsed,
                    "speed": speed,
                })
            except Exception as exc:
                row["status"] = "[red]Error[/red]"
                errors.append(f"{audio_file.name}: {type(exc).__name__}: {exc}")
                results.append({"status": "error", "file": audio_file.name, "error": str(exc)})
            finally:
                live.update(make_table(display_rows), refresh=True)

    return results, errors


def print_summary(results: list[dict[str, Any]], errors: list[str]) -> None:
    successes = sum(item["status"] == "success" for item in results)
    skipped = sum(item["status"] == "skipped" for item in results)
    failed = sum(item["status"] == "error" for item in results)

    CONSOLE.print()
    CONSOLE.print("[bold]Summary[/bold]")
    CONSOLE.print(f"Files processed: {len(results)} | Completed: {successes} | Skipped: {skipped} | Errors: {failed}")

    if errors:
        CONSOLE.print("\n[bold red]Issues[/bold red]")
        for error in errors:
            CONSOLE.print(f"- {error}")


def main() -> int:
    try:
        config = load_configuration()
        audio_dir, output_dir = prepare_directories(config)
        CONSOLE.print(f"Audio folder: [cyan]{audio_dir}[/cyan]")
        CONSOLE.print(f"Transcript folder: [cyan]{output_dir}[/cyan]")

        model, device, compute_type = build_model(config)
        CONSOLE.print(f"Model ready: [bold]{config['model']['name']}[/bold] | Device: [bold]{device}[/bold] | Compute: {compute_type}")

        results, errors = process_audio_files(model, config, audio_dir, output_dir)
        print_summary(results, errors)
        return 1 if any(item["status"] == "error" for item in results) else 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, tomllib.TOMLDecodeError) as exc:
        CONSOLE.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    except KeyboardInterrupt:
        CONSOLE.print("\n[yellow]Interrupted by user. Audio files that were not completed have been kept.[/yellow]")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
