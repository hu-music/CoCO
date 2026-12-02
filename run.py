"""CoCO: text to symbolic music, optionally followed by LMM generation."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    if sys.version_info < (3, 10):
        print("Python 3.10-3.12 is required; activate your coco311 environment.", file=sys.stderr)
        return 1
    try:
        import mido
    except ImportError:
        print("Run: python -m pip install -r requirements.txt", file=sys.stderr)
        return 1
    from coco.models.http_client import load_environment
    load_environment(ROOT / ".env")

    parser = argparse.ArgumentParser(description="Training-free CoCO music generation")
    parser.add_argument("--version", choices=("1", "2"), default="1",
                        help="1: MIDI/WAV; 2: additionally call the LMM")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Natural-language music request")
    source.add_argument("--text-file", type=Path, help="UTF-8 music request")
    source.add_argument("--intent-file", type=Path, help="Preparsed intent JSON; skips the LLM")
    parser.add_argument("--input", type=Path, help="Reference MIDI; defaults to data/input.mid")
    parser.add_argument("--corpus", type=Path, help="Retrieve a reference from your MIDI library")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path, help="New output directory")
    parser.add_argument("--llm-model")
    parser.add_argument("--soft-backend", choices=("template", "mtg", "essentia"), default="template")
    parser.add_argument("--renderer", choices=("builtin", "fluidsynth"), default="fluidsynth")
    parser.add_argument("--soundfont", type=Path)
    parser.add_argument("--fluidsynth", default="fluidsynth")
    parser.add_argument("--models", type=Path, default=ROOT / "data/models")
    parser.add_argument("--lmm-version", choices=("v6", "v6-wild", "v6-mini"), default="v6")
    parser.add_argument("--duration", type=int, default=120)
    parser.add_argument("--resume-task", type=Path, help="Resume LMM without resubmitting")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--download-models", action="store_true")
    actions.add_argument("--check-mtg", action="store_true")
    args = parser.parse_args()

    try:
        if args.download_models or args.check_mtg:
            from coco.models.mtg import download_models, runtime_status
            if args.download_models:
                import os
                result = download_models(args.models, direct=os.environ.get("COCO_DIRECT_NETWORK") == "1")
            else:
                from coco.music.render import resolve_audio_runtime
                try:
                    args.soundfont, args.fluidsynth = resolve_audio_runtime(ROOT, args.soundfont, args.fluidsynth)
                except ValueError:
                    pass  # runtime_status reports missing assets alongside model dependencies.
                result = runtime_status(args.models, args.soundfont, args.fluidsynth)
            print(json.dumps(result, indent=2))
            return 0 if args.download_models or result["ready_for_model_loading"] else 2

        from coco.pipeline import run_pipeline
        result = run_pipeline(args, ROOT)
        summary = {key: value for key, value in result.items() if key in {
            "version", "output_directory", "midi", "conditioning_audio",
            "all_targets_satisfied", "all_modeled_targets_satisfied", "unmodeled_requests", "unmet", "lmm_called"}}
        if "lmm" in result:
            summary["lmm"] = {key: value for key, value in result["lmm"].items()
                               if key in {"phase", "task_id", "files"}}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, EOFError) as error:
        print(f"CoCO error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
