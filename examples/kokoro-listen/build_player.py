"""Compile the isolated player with the Android SDK already used by P13."""
import os
from pathlib import Path
import secrets
import subprocess
from tempfile import TemporaryDirectory
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
APK = HERE / "build/kokoro-listen.apk"
SOURCES = [HERE / "AndroidManifest.xml", HERE / "Player.java", HERE / "Listen.java",
           ROOT / "experiments/p13/app/src/kokoro/p13/TrackSink.java"]


def build():
    sdk = Path(os.environ.get("ANDROID_HOME") or Path(os.environ["LOCALAPPDATA"]) / "Android/Sdk")
    jdk = Path(os.environ.get("P13_JDK") or Path.home() / ".jdks/jdk-17.0.20.1+1")
    tools = sdk / "build-tools/35.0.0"
    android = sdk / "platforms/android-36/android.jar"
    env = dict(os.environ, JAVA_HOME=str(jdk), KOKORO_LISTEN_KEY=secrets.token_urlsafe(24))

    def run(*args):
        call = subprocess.run([str(a) for a in args], env=env, capture_output=True)
        if call.returncode:
            raise RuntimeError(call.stderr.decode(errors="replace").strip() or f"{args[0]} failed")

    APK.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=APK.parent) as tmp:
        work = Path(tmp)
        classes, dex = work / "classes", work / "dex"
        classes.mkdir()
        dex.mkdir()
        run(jdk / "bin/javac.exe", "--release", 8, "-encoding", "UTF-8",
            "-classpath", android, "-d", classes, *SOURCES[1:])
        run(tools / "d8.bat", "--lib", android, "--min-api", 29, "--output", dex,
            *sorted(classes.rglob("*.class")))
        unsigned, aligned = work / "unsigned.apk", work / "aligned.apk"
        run(tools / "aapt2.exe", "link", "-I", android, "--manifest", SOURCES[0], "-o", unsigned)
        with zipfile.ZipFile(unsigned, "a", compression=zipfile.ZIP_STORED) as archive:
            archive.write(dex / "classes.dex", "classes.dex")
        run(tools / "zipalign.exe", "-f", 4, unsigned, aligned)
        key, signed = work / "player-test.p12", work / "signed.apk"
        run(jdk / "bin/keytool.exe", "-genkeypair", "-keystore", key, "-storetype", "PKCS12",
            "-storepass:env", "KOKORO_LISTEN_KEY", "-keypass:env", "KOKORO_LISTEN_KEY",
            "-alias", "listen", "-dname", "CN=Kokoro isolated listening demo",
            "-keyalg", "RSA", "-keysize", 2048, "-validity", 365)
        run(tools / "apksigner.bat", "sign", "--ks", key, "--ks-key-alias", "listen",
            "--ks-pass", "env:KOKORO_LISTEN_KEY", "--v4-signing-enabled", "false",
            "--out", signed, aligned)
        run(tools / "apksigner.bat", "verify", signed)
        signed.replace(APK)
    return APK


if __name__ == "__main__":
    print(build())
