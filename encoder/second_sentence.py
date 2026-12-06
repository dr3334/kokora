"""Create a different-length spoken fixture for the independent encoder bucket."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'encoder/second'
PHONEMES = 'ɡʊd mˈɔɹnɪŋ.'


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    model = ROOT / 'models/kokoro-v1.0'
    vocab = json.loads((model/'tokenizer.json').read_text())['model']['vocab']
    ids = np.array([[0, *(vocab[p] for p in PHONEMES), 0]], dtype='<i8')
    voice = np.fromfile(model/'voices/af_heart.bin', dtype='<f4').reshape(-1, 1, 256)
    np.save(DEST/'input_ids.npy', ids)
    np.save(DEST/'style.npy', voice[len(PHONEMES)])
    np.save(DEST/'speed.npy', np.ones(1, dtype='<f4'))
    manifest = {'text': 'Good morning.', 'phonemes': PHONEMES, 'length': ids.size,
                'voice': 'af_heart', 'voice_row': len(PHONEMES), 'speed': 1.0}
    print(manifest)
    (DEST/'fixture.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
