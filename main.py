#!/usr/bin/env python3
"""Live Captions application entry point."""
import multiprocessing as mp
from app.config import load_env

def main() -> None:
    load_env()
    from app.engine import validate_configuration
    from app.ui import TranslatorApp
    mp.freeze_support()
    validate_configuration()
    TranslatorApp().run()

if __name__ == "__main__":
    main()
