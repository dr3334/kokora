import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'hybrid'))
from phoneme_breaks import cut_marks

class BreakTest(unittest.TestCase):
    def at(self,s):return list(zip(s,cut_marks(s).tolist()))
    def test_punctuation_and_legal_phoneme_boundaries(self):
        self.assertEqual(self.at('a? b')[2],(' ',4))
        self.assertEqual(self.at('a, b')[2],(' ',3))
        self.assertEqual(self.at('a b')[1],(' ',2))
        self.assertEqual(self.at('ˈaːb')[:3],[('ˈ',0),('a',0),('ː',1)])
        self.assertEqual(self.at('ã')[0],('a',0))
        self.assertEqual(self.at('a?” b')[3],(' ',4))
    def test_last_resort_cut_keeps_common_diphthongs_and_affricates(self):
        for pair in ('aɪ','eɪ','aʊ','oʊ','ɔɪ','əʊ','ɪə','eə','ʊə','tʃ','dʒ'):
            with self.subTest(pair=pair):
                self.assertEqual(cut_marks('b'+pair+'k').tolist(),[1,0,1,1])
