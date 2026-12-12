"""Bounded direct Stable Audio adapter; no listener or background watcher."""
import argparse, json, hashlib, time, uuid, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = os.environ.get("STABLE_AUDIO_SOURCE")

def validate(job):
    rows = job["candidates"]
    if not isinstance(rows,list) or not 1 <= len(rows) <= 12:
        raise ValueError("1-12 candidates per explicit job")
    for row in rows:
        if not isinstance(row["prompt"], str) or not row["prompt"].strip() or len(row["prompt"]) > 1200:
            raise ValueError("Invalid prompt")
        if type(row["duration"]) is not int or not 1 <= row["duration"] <= 12:
            raise ValueError("Duration must be 1-12 whole seconds")
        if type(row["seed"]) is not int or not 0 <= row["seed"] < 2**31:
            raise ValueError("Specify reproducible seed")
    return rows

def run(job, dry_run=False, reference=None):
    rows = validate(job)
    if dry_run:
        return {"status":"validated","count":len(rows),"model":"small-sfx"}
    import sys
    import torch
    import soundfile as sf
    from reviewer import analyze, compare
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: use the isolated GPU environment. No CPU fallback.")
    if SOURCE: sys.path.insert(0, str(Path(SOURCE).resolve()))
    from stable_audio_3 import StableAudioModel
    ref=analyze(reference) if reference else None
    out = ROOT / "runs" / uuid.uuid4().hex
    out.mkdir(parents=True)
    (out/"job.json").write_text(json.dumps(job,indent=2),encoding="utf-8")
    model = StableAudioModel.from_pretrained("small-sfx",device="cuda")
    rate = int(model.model.sample_rate)
    if rate != 44100:
        raise RuntimeError(f"Unexpected model sample rate {rate}")
    reports=[]
    for i, row in enumerate(rows):
        start = time.monotonic()
        with torch.inference_mode():
            audio = model.generate(prompt=row["prompt"], duration=row["duration"],
                seed=row["seed"], steps=8, cfg_scale=1.0, batch_size=1,
                sampler_type="pingpong", duration_padding_sec=6)
        audio = audio.detach().float().cpu()
        if audio.ndim == 3 and audio.shape[0] == 1:
            audio = audio[0]
        if audio.ndim != 2 or audio.shape[0] not in (1,2) or not torch.isfinite(audio).all():
            raise ValueError(f"Unexpected/invalid audio shape {tuple(audio.shape)}")
        path = out / f"candidate_{i+1:03d}.wav"
        sf.write(path, audio.T.numpy(), rate, subtype="FLOAT")
        meta = {**row,"model":"small-sfx","steps":8,"cfg_scale":1.0,"sampler":"pingpong",
                "status":"candidate","file":path.name,"sample_rate":rate,"format":"float32 WAV",
                "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                "elapsed_seconds":round(time.monotonic()-start,2)}
        path.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        result=analyze(path)
        if ref: result["comparison"]=compare(result,ref)
        reports.append(result)
    if ref: reports.sort(key=lambda x:x["comparison"]["heuristic_distance"])
    (out/"review.json").write_text(json.dumps({"reference":ref,"candidates":reports,
         "status":"human_review_required"},indent=2),encoding="utf-8")
    return {"status":"generated","count":len(rows),"directory":str(out)}

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",type=Path)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--reference",type=Path)
    a=p.parse_args()
    print(json.dumps(run(json.loads(a.job.read_text(encoding="utf-8-sig")),a.dry_run,a.reference)))
