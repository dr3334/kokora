"""Build the isolated instrumentation APK with the already-installed Android SDK/NDK."""
import os
from pathlib import Path
import json
import secrets
import shutil
import subprocess
import tempfile
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
EXPS=BASE.parent
SDK=Path(os.environ["LOCALAPPDATA"])/"Android/Sdk"
JDK=Path(os.environ.get("P13_JDK",str(Path.home()/".jdks/jdk-17.0.20.1+1")))
TOOLS=SDK/"build-tools/35.0.0"
ANDROID=SDK/"platforms/android-36/android.jar"
CLANG=SDK/"ndk/28.1.13356709/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
OUT=HERE/"build"


def main():
    OUT.mkdir(exist_ok=True)
    assets=OUT/"assets"
    assets.mkdir(exist_ok=True)
    short=np.fromfile(EXPS/"p6-p11/p6/d26-reference.f32","<f4")
    assert len(short)==15600 and np.isfinite(short).all()
    (assets/"short.pcm16").write_bytes(np.rint(np.clip(short,-1,1)*32767).astype("<i2").tobytes())
    shutil.copyfile(EXPS/"p12/titan1-cold-01/p0-reference.pcm16",assets/"long.pcm16")
    assert (assets/"long.pcm16").stat().st_size==152400*2
    env=dict(os.environ,JAVA_HOME=str(JDK))
    stages=[]
    def invoke(label,args,extra=None,redact=()):
        args=list(map(str,args))
        stages.append(dict(stage=label,argv=["<ephemeral test key>" if v in redact else v for v in args]))
        p=subprocess.run(args,capture_output=True,env=env if extra is None else dict(env,**extra))
        (OUT/f"{label}.log").write_bytes(p.stdout+p.stderr)
        if p.returncode:
            raise RuntimeError(f"{label} returned {p.returncode}; {p.stderr.decode(errors='replace')}")
    with tempfile.TemporaryDirectory(prefix="apk-",dir=OUT) as td:
        work=Path(td)
        classes=work/"classes"; classes.mkdir()
        dex=work/"dex"; dex.mkdir()
        invoke("compile-java",[JDK/"bin/javac.exe","-source","8","-target","8","-encoding","UTF-8",
             "-classpath",ANDROID,"-d",classes,*sorted((HERE/"src").rglob("*.java"))])
        invoke("d8",[TOOLS/"d8.bat","--lib",ANDROID,"--min-api","29","--output",dex,
                     *sorted(classes.rglob("*.class"))])
        probe=work/"libp13probe.so"
        invoke("compile-probe",[CLANG,"--target=aarch64-linux-android29","-std=c++17","-O2","-shared","-fPIC",
                               "-static-libstdc++","-Wl,-z,max-page-size=16384",HERE/"probe.cc","-ldl","-o",probe])
        unsigned=work/"unsigned.apk"
        invoke("aapt",[TOOLS/"aapt2.exe","link","-I",ANDROID,"--manifest",HERE/"AndroidManifest.xml",
                      "-A",assets,"-o",unsigned])
        with zipfile.ZipFile(unsigned,"a",compression=zipfile.ZIP_STORED) as apk:
            apk.write(dex/"classes.dex","classes.dex")
            apk.write(probe,"lib/arm64-v8a/libp13probe.so")
        aligned=work/"aligned.apk"
        invoke("zipalign",[TOOLS/"zipalign.exe","-P","16","-f","4",unsigned,aligned])
        key=work/"one-run-test.p12"
        pw=secrets.token_urlsafe(24)
        invoke("test-key",[JDK/"bin/keytool.exe","-genkeypair","-keystore",key,"-storetype","PKCS12",
                           "-storepass:env","P13_KEY_PASS","-keypass:env","P13_KEY_PASS","-alias","p13",
                           "-dname","CN=Kokoro P13 isolated test","-keyalg","RSA","-keysize","2048","-validity","3"],
               {"P13_KEY_PASS":pw})
        target=OUT/"p13-test.apk"
        invoke("sign",[TOOLS/"apksigner.bat","sign","--ks",key,"--ks-key-alias","p13","--ks-pass","env:P13_KEY_PASS",
                       "--out",target,aligned],{"P13_KEY_PASS":pw})
        invoke("verify-signature",[TOOLS/"apksigner.bat","verify",target])
    (OUT/"build-commands.json").write_text(json.dumps(stages,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
