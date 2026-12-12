# Audio Studio

A local experimental sound-effect generation and review toolkit. Submit reproducible seeded Stable Audio jobs, retain float WAV candidates, compare them with reference recordings and review waveform, spectral and transient features before selection.

## Setup
Use Python 3.11 and install numpy and soundfile for analysis. For actual generation install CUDA-enabled PyTorch and a compatible stable_audio_3 package/model using its upstream setup and licensing instructions. If using a local source checkout, set STABLE_AUDIO_SOURCE to that folder. Model weights are not included.

## Usage
```sh
python generator.py jobs/toolbox_smoke.json --dry-run
python reviewer.py candidate.wav --reference reference.wav
python generator.py jobs/toolbox_smoke.json --reference reference.wav
python -m unittest test_audio test_pipeline
```
Generation requires a supported CUDA environment. Jobs allow 1-12 candidates, each 1-12 seconds. Outputs are saved in unique runs folders with seed, settings and hashes. Reference comparison is heuristic; human listening is required. Trimming creates a new file.

## Status
Prototype source snapshot. Three tests passed, including a synthetic model pipeline test; real model generation was not rerun for publication. No recordings, generated output, dependencies or model weights distributed. No open-source license selected yet.
