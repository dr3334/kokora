"""Reacquire the official revision-pinned ModelScope files and verify LFS/catalog identity."""
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

HERE=Path(__file__).resolve().parent
REPO="https://modelscope.cn/api/v1/models/hexgrad/Kokoro-82M-v1.1-zh/repo"
REV="3bb92ed837a15179e8ccae96912cf71b196279ee"
NAMES=("config.json","README.md","kokoro-v1_1-zh.pth")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    catalog_path=HERE/"modelscope-files.json"
    if not catalog_path.is_file():
        catalog_url=REPO+"/files?"+urlencode({"Recursive":"true","Revision":REV})
        subprocess.run(["curl","-fsSL","--output",str(catalog_path),catalog_url],check=True)
    all_files={x["Path"]:x for x in json.loads(catalog_path.read_text(encoding="utf-8"))["Data"]["Files"]}
    verified=[]
    for name in NAMES:
        meta=all_files[name]
        if meta["Revision"]!=REV:raise ValueError(f"Unexpected revision: {name}")
        url=REPO+"?"+urlencode({"Revision":REV,"FilePath":name})
        target=HERE/name
        if not target.is_file():
            tmp=target.with_suffix(target.suffix+".part")
            subprocess.run(["curl","-fsSL","--retry","2","--output",str(tmp),url],check=True)
            if tmp.stat().st_size!=meta["Size"] or digest(tmp)!=meta["Sha256"]:
                raise ValueError(f"Transfer integrity mismatch: {name}")
            tmp.replace(target)
        elif target.stat().st_size!=meta["Size"] or digest(target)!=meta["Sha256"]:
            raise ValueError(f"Existing file differs from official catalog: {name}")
        verified.append(dict(path=name,sha256=meta["Sha256"],bytes=meta["Size"],revision=REV,url=url))
    (HERE/"sources.json").write_text(json.dumps(verified,indent=2)+"\n",encoding="utf-8")
    print("Verified revision",REV,"for",NAMES)

if __name__=="__main__":
    main()
