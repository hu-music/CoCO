"""Text -> validated intent -> retrieved seed -> ISMO -> MIDI/WAV -> optional LMM."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from coco.models.mtg import EssentiaTagger
from coco.models.llm import parse_text, validate_intent
from coco.music.midi import bar_ticks, load, to_midi
from coco.ismo.optimizer import Config, optimize
from coco.music.preprocess import crop_bars
from coco.music.render import render, resolve_audio_runtime
from coco.ismo.scoring import AudioScorer, Evaluator
from coco.sections import SectionPlan, normalize_request, optimize_sections, prepare_seed, verify_sections
from coco.models.lmm import LMMClient
from coco.ismo.targets import Targets
from coco.music.melody import FixedMelody, verify_melody


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def template_fragments(path):
    """Enumerate bar-aligned four-bar windows, including music after leading rests."""
    state = load(path)
    bar = bar_ticks(state)
    if bar != 4 * state.ppq:
        raise ValueError("Template retrieval currently requires 4/4 MIDI")
    original_end = state.end
    bars = max(4, math.ceil(state.end / bar))
    state.end = bars * bar
    for start in range(bars - 3):
        if not any(n.channel != 9 and n.start < (start + 4) * bar and n.end > start * bar for n in state.notes):
            continue
        fragment = prepare_seed(crop_bars(state, start, 4))
        yield fragment, {"source_bars": [start + 1, start + 4],
                         "trailing_padding_beats": max(0, (start + 4) * bar - original_end) / state.ppq}


def seed_fragment(path):
    for fragment, _ in template_fragments(path):
        return fragment
    raise ValueError("No four-bar window with pitched notes is available")


def exclude_percussion(state):
    out = state.copy()
    out.notes = [n for n in out.notes if n.channel != 9]
    out.events = [[(tick, msg) for tick, msg in track if getattr(msg, "channel", None) != 9]
                  for track in out.events]
    return out


def retrieve_seed(paths, intent, config):
    choices, rejected, valid_files = [], [], 0
    for path in paths:
        try:
            file_choices = []
            for seed, location in template_fragments(path):
                if intent.get("exclude_percussion"):
                    seed = exclude_percussion(seed)
                targets = Targets.from_dict(normalize_request(intent["attributes"], seed))
                evaluation = Evaluator(seed, targets, config)(seed)
                score = sum(config.weights[a] * value for a, value in evaluation.costs.items())
                file_choices.append((score, str(Path(path).resolve()), location["source_bars"][0],
                                     seed, location, evaluation.costs))
            if not file_choices:
                raise ValueError("No four-bar window with pitched notes is available")
            choices.extend(file_choices)
            valid_files += 1
        except (ValueError, OSError, EOFError) as error:
            rejected.append({"file": str(path), "reason": str(error)})
    if not choices:
        raise ValueError("No valid four-bar MIDI template is available in the supplied corpus")
    choices.sort(key=lambda item: (item[0], item[1], item[2]))
    score, path, _, seed, location, costs = choices[0]
    return seed, {"method": "minimum_weighted_attribute_violation", "selected": path, "score": score,
                  **location, "selected_costs": costs, "files_considered": len(paths), "valid_files": valid_files,
                  "valid_templates": len(choices), "rejected": rejected,
                  "top_candidates": [{"file": item[1], **item[4], "score": item[0]} for item in choices[:5]],
                  "soft_similarity_backend": "symbolic_template_surrogate",
                  "provenance": "user_supplied_corpus; user must hold redistribution/use rights"}


def run_pipeline(args, root):
    root = Path(root)
    if args.resume_task:
        return {"lmm": LMMClient().wait(args.resume_task)}
    scorer = None
    mtg = args.soft_backend in {"mtg", "essentia"}
    if mtg or args.renderer == "fluidsynth":
        args.soundfont, args.fluidsynth = resolve_audio_runtime(root, args.soundfont, args.fluidsynth)
    if mtg:
        # Fail before a paid LLM request if this optional runtime is unavailable.
        scorer = AudioScorer(EssentiaTagger(args.models, args.soundfont, args.fluidsynth))
    text = args.text
    if args.text_file:
        text = args.text_file.read_text(encoding="utf-8-sig")
    if not text and not args.intent_file:
        text = input("Describe the music you want: ").strip()
    if args.input:
        seed = seed_fragment(args.input)
        retrieval = {"method": "user_selected_seed", "selected": str(args.input.resolve())}
    else:
        seed = seed_fragment(root / "data/input.mid")
        retrieval = {"method": "bundled_generated_seed", "selected": "data/input.mid",
                     "provenance": "generated demonstration MIDI, NOT human-composed Lakh data"}
    if args.intent_file:
        intent = validate_intent(json.loads(args.intent_file.read_text(encoding="utf-8-sig")), seed)
        llm = {"provider": "none", "source": "explicit_preparsed_intent_file", "live_llm_used": False}
    else:
        intent, llm = parse_text(text, seed, model=args.llm_model)
        llm["live_llm_used"] = True
    config_data = json.loads((args.config or root / "data/config.json").read_text(encoding="utf-8"))
    if not args.config:
        # Public default retains the promised 20 iterations / five proposals per iteration.
        config_data.update(iterations=20, max_candidates=5, try_other_attributes=False)
    config = Config.from_dict(config_data)
    if args.corpus:
        paths = sorted({*args.corpus.rglob("*.mid"), *args.corpus.rglob("*.midi")})
        bundled = (root / "data/input.mid").resolve()
        excluded = [str(path.resolve()) for path in paths if path.resolve() == bundled]
        paths = [path for path in paths if path.resolve() != bundled]
        seed, retrieval = retrieve_seed(paths, intent, config)
        retrieval["excluded_bundled_demo"] = excluded
    if intent.get("exclude_percussion"):
        seed = exclude_percussion(seed)
        retrieval["percussion_excluded_for_explicit_request"] = True
    destination = args.output_dir or root / "output" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%f")
    destination = Path(destination).resolve()
    # Never overwrite prior results, input files, or a previous paid task.
    destination.mkdir(parents=True, exist_ok=False)
    if text:
        (destination / "user_prompt.txt").write_text(text + "\n", encoding="utf-8")
    write_json(destination / "intent.json", intent)
    to_midi(seed).save(destination / "initial.mid")
    if intent["sections"]:
        plan = SectionPlan.from_dict({"global": intent["attributes"], "sections": intent["sections"]})
        output, report = optimize_sections(seed, plan, config, scorer,intent.get("melody"))
    else:
        targets = Targets.from_dict(normalize_request(intent["attributes"], seed))
        projection = FixedMelody(seed,intent["melody"],targets.instrumentation[0]) if intent.get("melody") else None
        output, report = optimize(seed, targets, config, scorer,projection)
    midi = destination / "symbolic.mid"
    to_midi(output).save(midi)
    delivered = load(midi)
    if intent.get("exclude_percussion") and any(n.channel == 9 for n in delivered.notes):
        raise RuntimeError("Saved MIDI violates the explicit no-percussion request")
    melody_check = verify_melody(delivered,intent.get("melody",[]))
    if not melody_check["verified"]:
        raise RuntimeError("Saved MIDI failed explicit melody verification")
    if intent["sections"]:
        verified = verify_sections(delivered, seed, plan, config, scorer)
        if [v["costs"] for v in verified] != [v["costs"] for v in report["verified_sections"]]:
            raise RuntimeError("Saved section MIDI changed attribute scores")
    else:
        check = asdict(Evaluator(seed, targets, config, scorer)(delivered))
        if any(abs(check["costs"][a] - report["final"]["costs"][a]) > 1e-8 for a in check["costs"]):
            raise RuntimeError("Saved MIDI changed attribute scores")
    report["serialization_reverified"] = True
    write_json(destination / "optimization.json", report)
    final_renderer = "fluidsynth" if mtg else args.renderer
    audio = render(delivered, destination / "conditioning.wav", final_renderer, args.soundfont, args.fluidsynth)
    refined_prompt = {name: intent["attributes"][name] for name in Targets.from_dict(intent["attributes"]).active}
    if intent["sections"]:
        refined_prompt["sections"] = intent["sections"]
    if intent.get("melody"):
        refined_prompt["melody"] = intent["melody"]
    if intent.get("exclude_percussion"):
        refined_prompt["exclude_percussion"] = True
    write_json(destination / "refined_prompt.json", refined_prompt)
    (destination / "lmm_prompt.txt").write_text(intent["lmm_prompt"] + "\n", encoding="utf-8")
    unmodeled = intent.get("unmodeled_requests", [])
    result = {"version": args.version, "output_directory": str(destination), "llm": llm,
              "initialization": retrieval, "audio": audio, "midi": str(midi),
              "conditioning_audio": str(destination / "conditioning.wav"),
              "all_targets_satisfied": report["all_configured_targets_satisfied"] and not unmodeled,
              "all_modeled_targets_satisfied": report["all_configured_targets_satisfied"],
              "melody_verification": melody_check,
              "unmet": report["unmet"], "unmodeled_requests": unmodeled,
              "perceptual_alignment_guaranteed": False,
              "soft_backend": "mtg" if mtg else "template",
              "scoring_model": report["soft_backend"], "lmm_called": False}
    write_json(destination / "result.json", result)
    if args.version == "2":
        result["lmm"] = LMMClient().submit(destination / "conditioning.wav", intent,
            destination / "lmm.job.json", args.lmm_version, args.duration)
        result["lmm_called"] = True
        write_json(destination / "result.json", result)
    return result
