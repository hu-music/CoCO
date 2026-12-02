"""Exact MidiCaps classifier vocabularies plus explicit, unvalidated edit priors.

Label identities are from Essentia metadata. Edit parameters are our new design,
not parameters supplied by MidiCaps or learned from the classifier.
"""

from dataclasses import dataclass
import re

from coco.rules.recipes import DIMENSIONS, GENRE_ROWS, MOOD_ROWS, features_for


GENRE_METADATA_URL = (
    "https://essentia.upf.edu/models/classification-heads/mtg_jamendo_genre/"
    "mtg_jamendo_genre-discogs-effnet-1.json")
MOOD_METADATA_URL = (
    "https://essentia.upf.edu/models/classification-heads/mtg_jamendo_moodtheme/"
    "mtg_jamendo_moodtheme-discogs-effnet-1.json")

# Order must match the prediction vectors, not alphabetical order chosen locally.
GENRE_LABELS = tuple("""60s 70s 80s 90s acidjazz alternative alternativerock ambient
atmospheric blues bluesrock bossanova breakbeat celtic chanson chillout choir
classical classicrock club contemporary country dance darkambient darkwave
deephouse disco downtempo drumnbass dub dubstep easylistening edm electronic
electronica electropop ethno eurodance experimental folk funk fusion groove
grunge hard hardrock hiphop house idm improvisation indie industrial
instrumentalpop instrumentalrock jazz jazzfusion latin lounge medieval metal
minimal newage newwave orchestral pop popfolk poprock postrock progressive
psychedelic punkrock rap reggae rnb rock rocknroll singersongwriter soul
soundtrack swing symphonic synthpop techno trance triphop world worldfusion""".split())

MOOD_LABELS = tuple("""action adventure advertising background ballad calm children
christmas commercial cool corporate dark deep documentary drama dramatic dream
emotional energetic epic fast film fun funny game groovy happy heavy holiday
hopeful inspiring love meditative melancholic melodic motivational movie nature
party positive powerful relaxing retro romantic sad sexy slow soft soundscape
space sport summer trailer travel upbeat uplifting""".split())

# Families choose optional rhythmic/timbral priors; numeric edits live in recipes.py.

MOOD_GROUPS = {
    "driving": "action adventure energetic fast motivational sport upbeat",
    "forceful": "heavy powerful",
    "cinematic": "drama dramatic epic film movie trailer",
    "background": "advertising background commercial corporate documentary",
    "intimate": "ballad emotional love melodic romantic sexy",
    "sustained": "calm dream meditative nature relaxing soft soundscape space",
    "bright": "holiday hopeful inspiring positive summer travel uplifting",
    "playful": "children christmas fun funny game happy",
    "dark": "dark deep",
    "groove": "cool groovy party",
    "somber": "melancholic sad slow",
    "retro": "retro",
}

GENRE_GROUPS = {
    "retro": "60s 70s 80s 90s newwave synthpop",
    "swing": "acidjazz blues jazz jazzfusion swing",
    "rock": "alternative alternativerock bluesrock classicrock grunge hard hardrock "
            "indie instrumentalrock poprock postrock progressive rock rocknroll",
    "sustained": "ambient atmospheric darkambient newage psychedelic",
    "latin": "bossanova latin reggae",
    "breaks": "breakbeat drumnbass dubstep idm",
    "folk": "celtic chanson country ethno folk medieval popfolk singersongwriter world worldfusion",
    "background": "chillout downtempo easylistening lounge",
    "classical": "choir classical contemporary",
    "cinematic": "orchestral soundtrack symphonic",
    "dance": "club dance deephouse disco edm electronic electronica eurodance house techno trance",
    "dark": "darkwave industrial",
    "laidback": "dub hiphop rap rnb triphop",
    "pop": "electropop instrumentalpop pop",
    "experimental": "experimental improvisation",
    "funk": "funk fusion groove soul",
    "metal": "metal punkrock",
    "minimal": "minimal",
}

THEMATIC_MOODS = set("""advertising children christmas commercial corporate documentary
film game holiday movie nature retro soundscape space sport summer trailer travel""".split())


@dataclass(frozen=True)
class LabelRule:
    label: str
    profile: str
    limitation: str


def _registry(labels: tuple[str, ...], groups: dict[str, str], attribute: str) -> dict[str, LabelRule]:
    registry = {}
    for profile, names in groups.items():
        for name in names.split():
            if name in registry:
                raise ValueError(f"Duplicate {attribute} rule: {name}")
            limitation = "Heuristic proposal only; verify with rendered-audio scores."
            if attribute == "genre":
                limitation += " Does not reproduce genre-specific harmony, timbre, vocals or form."
            elif name in THEMATIC_MOODS:
                limitation += " Theme/use-context label has no unique symbolic realization."
            registry[name] = LabelRule(name, profile, limitation)
    missing, extra = set(labels) - registry.keys(), registry.keys() - set(labels)
    if missing or extra:
        raise ValueError(f"{attribute} coverage mismatch: missing={missing}, extra={extra}")
    return registry


if len(GENRE_LABELS) != 87 or len(MOOD_LABELS) != 56:
    raise ValueError("Unexpected classifier vocabulary size")
REGISTRY = {"mood": _registry(MOOD_LABELS, MOOD_GROUPS, "mood"),
            "genre": _registry(GENRE_LABELS, GENRE_GROUPS, "genre")}


def resolve_labels(target: str | list[str], attribute: str) -> list[str]:
    if attribute not in REGISTRY:
        raise ValueError("attribute must be mood or genre")
    if not isinstance(target, (str, list)):
        raise ValueError("Target labels must be a string or a nonempty list of strings")
    parts = target.split(",") if isinstance(target, str) else target
    labels = []
    for part in parts:
        if not isinstance(part, str):
            raise ValueError("Labels must be strings")
        label = part.strip().lower()
        for prefix in ("genre---", "mood/theme---", "mood---"):
            label = label.removeprefix(prefix)
        # Transparent, narrowly scoped alias for the previous demo command.
        if attribute == "mood" and label == "relax":
            label = "relaxing"
        aliases = {"r&b": "rnb", "drum and bass": "drumnbass", "drum & bass": "drumnbass"}
        if attribute == "genre":
            label = aliases.get(label, label)
        compact = re.sub(r"[^a-z0-9]", "", label)
        normalized = {re.sub(r"[^a-z0-9]", "", v): v for v in REGISTRY[attribute]}
        label = normalized.get(compact, label)
        if label not in REGISTRY[attribute]:
            raise ValueError(f"Unknown {attribute} label {part!r}; use exact classifier labels")
        if label not in labels:
            labels.append(label)
    if not labels:
        raise ValueError("At least one target label is required")
    return labels


# Each category has an explicit eight-dimensional recipe, not just a family default.
if set(GENRE_ROWS) != set(GENRE_LABELS) or set(MOOD_ROWS) != set(MOOD_LABELS):
    raise ValueError("Per-label recipe coverage differs from classifier labels")
for rows in (MOOD_ROWS, GENRE_ROWS):
    if any(len(values) != len(DIMENSIONS) for values in rows.values()):
        raise ValueError("Every label recipe must specify all eight edit dimensions")
# GM programs are timbral proposal priors only; explicit instrumentation wins.
PROGRAM_PRIORS = {
    "bright": [0, 24], "playful": [10, 0], "driving": [81, 33],
    "forceful": [30, 48], "sustained": [89, 48], "background": [4, 88],
    "intimate": [0, 24], "somber": [0, 42], "dark": [89, 32],
    "cinematic": [48, 60], "groove": [4, 33], "swing": [0, 65],
    "funk": [26, 33], "laidback": [4, 33], "dance": [81, 38],
    "breaks": [80, 38], "rock": [29, 33], "metal": [30, 34],
    "folk": [24, 73], "classical": [0, 40], "latin": [24, 32],
    "minimal": [0], "experimental": [98, 11], "pop": [0, 80],
    "retro": [80, 4],
}

PATTERN_PRIORS = {
    "bright": ["Basic Rock Beat"], "playful": ["Syncopated Beat"],
    "driving": ["Basic Rock Beat", "Four on the Floor"],
    "forceful": ["Basic Rock Beat"], "groove": ["Funk Groove"],
    "swing": ["Half-Time Shuffle"], "funk": ["Funk Groove", "Syncopated Beat"],
    "laidback": ["Half-Time Shuffle", "Syncopated Beat"],
    "dance": ["Four on the Floor", "Disco Beat"], "breaks": ["Syncopated Beat"],
    "rock": ["Basic Rock Beat"], "metal": ["Basic Rock Beat", "Syncopated Beat"],
    "latin": ["Syncopated Beat"], "experimental": ["Syncopated Beat"],
    "pop": ["Basic Rock Beat", "Four on the Floor"], "retro": ["Disco Beat"],
}


def template(target, attribute):
    labels = resolve_labels(target, attribute)
    values = []
    for label in labels:
        values.append(features_for(label, attribute))
    features = {key: sum(v[key] for v in values) / len(values) for key in values[0]}
    return {
        "labels": labels,
        "profiles": [REGISTRY[attribute][v].profile for v in labels],
        "features": features,
        "programs": sorted({p for v in labels for p in PROGRAM_PRIORS[REGISTRY[attribute][v].profile]}),
        "rhythm_patterns": list(dict.fromkeys(p for v in labels for p in
            PATTERN_PRIORS.get(REGISTRY[attribute][v].profile, []))),
        "provenance": "New heuristic rule design; not the original experiments or learned classifier",
    }


def all_templates():
    return {a: {label: template(label, a) for label in labels}
            for a, labels in (("mood", MOOD_LABELS), ("genre", GENRE_LABELS))}
