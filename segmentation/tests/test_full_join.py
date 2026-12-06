import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify import check

class FullJoinTest(unittest.TestCase):
    def write_wav(self,path,samples):
        with wave.open(str(path),'wb') as f:
            f.setparams((1,2,24000,0,'NONE','not compressed'))
            f.writeframes(samples.astype('<i2').tobytes())

    def fixture(self, path, trim=0, claimed_samples=None):
        # Quiet samples are meaningful data, even when every one of them is exactly zero.
        parts=[np.r_[np.full(480,200),np.zeros(120)],np.r_[np.zeros(120),np.full(480,-100)]]
        records=[]
        for i,x in enumerate(parts):
            name=f'{i}.wav'
            self.write_wav(path/name,x)
            records.append(dict(begin=i,end=i+1,phonemes='ab'[i],frames=1,file=name,
                                head_trim=trim if i else 0,tail_trim=0))
        combined=np.r_[parts[0],parts[1][trim:]]
        self.write_wav(path/'all.wav',combined)
        meta=dict(segments=records,samples=len(combined) if claimed_samples is None else claimed_samples,
                  duration_only_runs=1,npu_runs=2)
        (path/'segments.json').write_text(json.dumps(meta))

    def test_preserves_even_quiet_boundary_samples(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);self.fixture(path)
            self.assertEqual(check(path,path/'all.wav','ab')['samples'],1200)

    def test_rejects_manifest_that_authorizes_removal_of_quiet_samples(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);self.fixture(path,trim=120)
            with self.assertRaises(AssertionError):check(path,path/'all.wav','ab')

    def test_rejects_reported_samples_inconsistent_with_saved_audio(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);self.fixture(path,claimed_samples=1199)
            with self.assertRaises(AssertionError):check(path,path/'all.wav','ab')
