from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_DIR = ROOT/'models/kokoro-v1.0'
FP = MODEL_DIR/'onnx/model.onnx'
DUR = '/encoder/Gather_output_0'
CASES = {
    'cal_door': ('Open the door.', 'ˈoʊpən ðə dˈɔɹ.', .85),
    'cal_lights': ('Turn on the lights.', 'tˈɜɹn ɑn ðə lˈaɪts.', 1.05),
    'cal_train': ('The train is here.', 'ðə tɹˈeɪn ɪz hˈɪɹ.', 1.25),
    'cal_day': ('Have a good day.', 'hæv ə ɡʊd dˈeɪ.', .9),
    'cal_later': ('See you later.', 'sˈi ju lˈeɪɾɚ.', 1.2),
    'cal_time': ('What time is it?', 'wʌt tˈaɪm ɪz ɪt?', 1.35),
    'dev_name': ('What is your name?', 'wʌt ɪz jʊɹ nˈeɪm?', 1.02),
    'test_hello': ('Hello world.', 'həlˈoʊ wˈɜɹld.', 1.0),
    'test_morning': ('Good morning.', 'ɡʊd mˈɔɹnɪŋ.', 1.1),
    'test_call': ('Please call me back.', 'plˈiz kˈɔl mi bˈæk.', .95),
}


def feed(key):
    _, phon, speed = CASES[key]
    vocab = json.loads((MODEL_DIR/'tokenizer.json').read_text())['model']['vocab']
    voice = np.fromfile(MODEL_DIR/'voices/af_heart.bin', '<f4').reshape(-1,1,256)
    return {'input_ids': np.array([[0, *(vocab[p] for p in phon), 0]], '<i8'),
            'style': voice[len(phon)], 'speed': np.array([speed], '<f4')}
