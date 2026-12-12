"""Pipeline smoke test with a fake audio model, never loads weights or uses GPU."""
import json, sys, tempfile, unittest, types
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np
import soundfile as sf
import generator

class FakeStableAudioModel:
    @staticmethod
    def from_pretrained(name, device):
        assert name=="small-sfx" and device=="cuda"
        return FakeStableAudioModel()
    model=types.SimpleNamespace(sample_rate=44100)
    def generate(self, **kwargs):
        assert kwargs["sampler_type"]=="pingpong"
        sr=44100
        t=torch.arange(kwargs["duration"]*sr,dtype=torch.float32)/sr
        x=.25*torch.sin(2*torch.pi*(300+kwargs["seed"])*t)
        return x[None,None,:].repeat(1,2,1)

class PipelineTest(unittest.TestCase):
    def test_pipeline(self):
        fake=types.ModuleType("stable_audio_3")
        fake.StableAudioModel=FakeStableAudioModel
        job={"family":"test", "candidates":[{"prompt":"test tone","duration":1,"seed":1},{"prompt":"test tone","duration":1,"seed":2000}]}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            t=np.arange(44100)/44100
            ref=root/"ref.wav"
            sf.write(ref,.25*np.sin(2*np.pi*301*t),44100,subtype="FLOAT")
            with patch.object(generator,"ROOT",root),patch.dict(sys.modules,{"stable_audio_3":fake}),patch.object(torch.cuda,"is_available",return_value=True):
                result=generator.run(job,reference=ref)
            out=Path(result["directory"])
            self.assertEqual(result["count"],2)
            report=json.loads((out/"review.json").read_text())
            self.assertEqual(report["status"],"human_review_required")
            self.assertEqual(len(report["candidates"]),2)
            self.assertTrue(report["candidates"][0]["file"].endswith("candidate_001.wav"))
            self.assertEqual(len(list(out.glob("*.wav"))),2)
            self.assertEqual(json.loads((out/"candidate_001.json").read_text())["seed"],1)
            self.assertTrue((out/"job.json").exists())
            self.assertFalse((out/"approved").exists())

if __name__=="__main__": unittest.main(verbosity=2)
