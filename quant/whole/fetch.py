"""Get the released q8 counterpart of the project's FP32 snapshot from ModelScope."""
import json
import subprocess
from urllib.parse import urlencode
from urllib.request import urlopen
from data import HERE,MODEL_DIR

REPO='https://modelscope.cn/api/v1/models/onnx-community/Kokoro-82M-v1.0-ONNX/repo'


def main():
    manifest={r['file']:r for r in json.loads((MODEL_DIR/'sources.json').read_text())}
    rev=manifest['README.md']['revision']
    with urlopen(REPO+'/files?'+urlencode({'Recursive':'true','Revision':rev}),timeout=45) as response:
        catalog={i['Path']:i for i in json.load(response)['Data']['Files']}
    m=catalog['onnx/model_quantized.onnx']
    if m['Revision']!=manifest['onnx/model.onnx']['revision']:
        raise RuntimeError('FP32 and q8 file revisions differ')
    url=REPO+'?'+urlencode({'Revision':m['Revision'],'FilePath':m['Path']})
    dst=HERE/'official_q8.onnx'
    if not dst.is_file() or dst.stat().st_size!=m['Size']:
        part=dst.with_suffix('.onnx.part')
        subprocess.run(['curl','-fsSL','--retry','2',url,'-o',str(part)],check=True)
        if part.stat().st_size!=m['Size']:raise IOError('Incomplete model')
        part.replace(dst)
    meta={'url':url,'revision':m['Revision'],'bytes':m['Size'],'path':m['Path']}
    (HERE/'official_source.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
