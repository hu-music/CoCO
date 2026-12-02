# CoCO

Implementation of the method in our **AAAI 2027** paper:
**CoCO: Aligning User Intent via Large-Small Model Collaboration for AI Music Generation**.

## Requirements

Python 3.10-3.12, Mido, FluidSynth, a GM SoundFont, and your own DeepSeek API key. No training is required.

```bash
pip install -r requirements.txt
cp .env.example .env
```

Set `DEEPSEEK_API_KEY` in `.env`. Keep your API keys private.
FluidSynth is the default renderer. On Ubuntu: `sudo apt-get install fluidsynth fluid-soundfont-gm`. On Windows, install [FluidSynth](https://www.fluidsynth.org/download/) and provide a licensed GM SF2 via `--soundfont` (or `COCO_SOUNDFONT`). Local `data/audio/default.sf2` and a portable FluidSynth under `data/audio/fluidsynth/` are detected automatically. Missing assets cause an error, not a silent fallback; `--renderer builtin` explicitly opts into approximate sounds.
The default `template` scorer uses heuristic symbolic distances, not MTG probabilities.
Optional MTG scoring requires Linux, `requirements-mtg.txt`, FluidSynth, a GM SoundFont, and pretrained weights downloaded with `python run.py --download-models`.

## Mode 1: Generate Music Prompts

```bash
python run.py --version 1 \
  --text "Happy piano and guitar music in C major at 120 BPM"
```

Outputs are saved in `output/run_*/`:

- `lmm_prompt.txt`: refined text instructions for the LMM.
- `conditioning.wav`: the audio music prompt; `symbolic.mid` is its MIDI source.
- `refined_prompt.json`: structured musical targets used by ISMO.

You can manually supply the refined text and audio music prompt to an audio-conditioned LMM, such as Suno. This mode does not call an LMM.
Use `--input /path/reference.mid` for your own initial template, or `--corpus data` to retrieve one from your MIDI samples. Otherwise, the bundled demo MIDI is used.

## Mode 2: Generate Music via API

This mode additionally requires your own LMM service API key. The current implementation accesses Suno through the third-party APIMart service: set `APIMART_API_KEY` in `.env`.

```bash
python run.py --version 2 \
  --text "Happy piano and guitar music in C major at 120 BPM" --duration 120
```

The pipeline generates prompts, uploads the conditioning audio, calls the LMM, and downloads the generated music into the same output directory. API calls require paid credits.

Mode 2 automatically uses the generated `conditioning.wav` as audio input, not text alone. The current backend defaults to Suno `v6`; choose `--lmm-version v6-wild` or `--lmm-version v6-mini` if needed. Task records and downloaded tracks are named `lmm.job.json` and `lmm_*.wav/mp3/m4a`.

## Citation

```bibtex
@inproceedings{hu2027coco,
  title     = {{CoCO}: Aligning User Intent via Large--Small Model Collaboration for {AI} Music Generation},
  author    = {Hu, Zhejing and Liu, Yan and Zhang, Zhi and Yu, Bruce X. B. and Fontaine, Sean H. and Chen, Gong},
  booktitle = {AAAI},
  year      = {2027}
}
```
