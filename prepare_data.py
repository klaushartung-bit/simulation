"""Download and unpack the clean speech and noise used in the experiment (~1.9 GB).

Clean speech : Degraded Librispeech, clean part  (doi:10.5281/zenodo.8380442, CC-BY-4.0)
Noise        : DEMAND, 16 kHz, nine environments (doi:10.5281/zenodo.1227121, CC-BY-4.0)

With --wer, also what wer_eval.py needs (~1.2 GB more):
Transcripts  : LibriSpeech word alignments of Lugosch et al. (doi:10.5281/zenodo.2619474)
ASR model    : OpenAI Whisper base.en and small.en checkpoints (MIT licence), via whisper.load_model
"""
import os
import sys
import subprocess
import tarfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RAW = os.path.join(ROOT, "raw")
FILES = {
    "clean_ls.tar.gz": "https://zenodo.org/api/records/8380442/files/clean_ls.tar.gz/content",
    **{f"{e}_16k.zip": f"https://zenodo.org/records/1227121/files/{e}_16k.zip?download=1"
       for e in ["PCAFETER", "STRAFFIC", "TMETRO", "DKITCHEN", "DWASHING",
                 "OOFFICE", "TBUS", "PSTATION", "SPSQUARE"]},
}

if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(RAW, name)
        if not os.path.exists(path):
            print("downloading", name, flush=True)
            subprocess.run(["curl", "-sSL", "--retry", "4", "-o", path, url], check=True)
    if not os.path.isdir(os.path.join(ROOT, "clean_ls", "CLEAN")):
        print("extracting clean speech", flush=True)
        with tarfile.open(os.path.join(RAW, "clean_ls.tar.gz")) as t:
            t.extractall(os.path.join(ROOT, "clean_ls"), filter="data")
    if "--wer" in sys.argv:
        path = os.path.join(RAW, "librispeech_alignments.zip")
        if not os.path.exists(path):
            print("downloading librispeech_alignments.zip", flush=True)
            subprocess.run(["curl", "-sSL", "--retry", "4", "-o", path,
                            "https://zenodo.org/records/2619474/files/librispeech_alignments.zip?download=1"],
                           check=True)
        import whisper
        for name in ["base.en", "small.en"]:
            whisper.load_model(name, device="cpu", download_root=os.path.join(ROOT, "whisper"))
    print("done")
