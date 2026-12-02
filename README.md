# Live Speech Translator

A full-screen Tkinter application for capturing microphone or WAV audio, detecting speech with Silero VAD, translating it to English through an OpenVINO-enabled `whisper-server`, and optionally generating a local session summary with Ollama/Qwen. 

## Repository status

Hardware-dependent behavior must be validated on the Lenovo ThinkCentre M910q / Ubuntu Server target with ALSA, the OpenVINO-enabled whisper-server`, and Ollama.

## Project layout

```text
main.py
README.md
LICENSE
requirements.txt
.env.example
.gitignore
app/
    config.py
    engine.py
    engine_constants.py
    languages.py
    logging_utils.py
    ui.py
    ui_constants.py
    models/
        messages.py
    services/
        runtime_vad_settings.py
    ui_components/
        base.py
        settings_window.py
        summary_window.py
    workers/
        capture.py
        translation.py
```

## Ubuntu prerequisites

```bash
sudo apt update
sudo apt install -y \
    alsa-utils build-essential cmake git libopenblas-dev \
    python3 python3-pip python3-tk python3-venv
```

The Intel GPU/Level Zero driver, OpenVINO-enabled `whisper-server`, CMake, OpenBLAS, Tkinter, and `arecord` are native dependencies and do not belong in `requirements.txt`. The application does not import the Python `openvino` package; install it separately only if you want Python-level OpenVINO diagnostics.

### Target platform

The primary validation and deployment target is a **Lenovo ThinkCentre M910q running Ubuntu Server**, using its Intel integrated GPU with the `i915` driver for OpenVINO-accelerated Whisper inference. The application is not intentionally restricted to this hardware, but release validation should use this target configuration.

On Ubuntu Server, the Tkinter full-screen UI also requires a working graphical display session in addition to the `python3-tk` package.

## Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

Create `.env` from a safe template before starting the application:

```bash
cp .env.example .env
```

At minimum, document and configure these values in `.env.example` without real machine paths or secrets:

```dotenv
WHISPER_SERVER=/absolute/path/to/whisper-server
WHISPER_MODEL=/absolute/path/to/model.bin
MICROPHONE_DEVICE=default
LOG_LEVEL=INFO
DEBUG_LOG_ENABLED=0
SUMMARY_LOG_ENABLED=0
```

`.env.example` contains the settings normally needed for deployment. Additional tuning variables and their defaults are defined in `app/engine.py`, `app/engine_constants.py`, and `app/ui_constants.py`.

## Run

```bash
source .venv/bin/activate
python main.py
```

Input WAV files must be mono, 16-bit PCM, 16 kHz. Microphone mode uses ALSA `arecord`. The application is expected to own the `whisper-server` lifecycle.

```

## Third-party software

This project depends on or interoperates with third-party software including Requests, PyTorch, Silero VAD, ONNX Runtime, whisper.cpp, OpenVINO, Ollama, Qwen models, ALSA utilities, and OpenBLAS. Those third-party components remain subject to their respective upstream license terms and are not relicensed under this project's MIT License. Review the applicable upstream license before redistributing third-party binaries, model weights, or source code with this application.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
