import json, tempfile, unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from generator import validate
from reviewer import analyze, compare, trim

class AudioTests(unittest.TestCase):
    def test_validation(self):
        row={"prompt":"dry wooden creak","duration":2,"seed":2}
        self.assertEqual(len(validate({"candidates":[row]})),1)
        for bad in [{**row,"duration":1.5},{**row,"seed":-1},{**row,"duration":13}]:
            with self.assertRaises(ValueError): validate({"candidates":[bad]})
        with self.assertRaises(ValueError): validate({"candidates":[row]*13})

    def test_analysis_comparison_trim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); sr=44100; t=np.arange(sr)/sr
            env=((t>.2)&(t<.4)).astype(float)
            a=.4*np.sin(2*np.pi*300*t)*env
            b=.4*np.sin(2*np.pi*3500*t)*((t>.5)&(t<.8))
            sf.write(root/"a.wav",a,sr,subtype="FLOAT")
            sf.write(root/"b.wav",b,sr,subtype="FLOAT")
            ra=analyze(root/"a.wav"); rb=analyze(root/"b.wav")
            self.assertAlmostEqual(ra["duration"],1)
            self.assertAlmostEqual(ra["peak"],.4,places=2)
            self.assertLess(compare(ra,ra)["heuristic_distance"],compare(ra,rb)["heuristic_distance"])
            self.assertTrue(ra["transient_candidates_seconds"])
            digest=ra["sha256"]
            cut=trim(root/"a.wav",root/"cut.wav",.1,.5)
            self.assertAlmostEqual(cut["duration"],.4,places=4)
            self.assertEqual(analyze(root/"a.wav")["sha256"],digest)
            with self.assertRaises(ValueError): trim(root/"a.wav",root/"a.wav",.1,.5)

if __name__=="__main__": unittest.main(verbosity=2)
