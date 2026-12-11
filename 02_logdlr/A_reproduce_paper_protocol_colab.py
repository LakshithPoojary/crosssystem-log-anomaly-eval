# ===== LogDLR step A (reproduce as published) — SETUP. Needs a T4 GPU runtime. =====
import torch, os, subprocess
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then re-run"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)

# 1) code (re-clone if the runtime was reset)
if not os.path.exists("/content/LogDLR"):
    subprocess.run(["git", "clone", "-q", "https://github.com/yingsw79/LogDLR.git", "/content/LogDLR"], check=True)

# 2) install ONLY what is missing. Do NOT install requirements.txt (old pins would break Colab).
subprocess.run("pip -q install lightning sentence-transformers", shell=True, check=True)

# 3) gensim is only used for simple_preprocess; installing gensim can downgrade numpy, so add a faithful shim instead.
#    Same logic as gensim 4.x: alphabetic tokens (no digits), lowercased, keep 2 <= len <= max_len, drop tokens starting with "_".
os.makedirs("/content/LogDLR/gensim", exist_ok=True)
open("/content/LogDLR/gensim/__init__.py", "w").write("")
open("/content/LogDLR/gensim/utils.py", "w").write('''import re
PAT_ALPHABETIC = re.compile(r"(((?![\\d])\\w)+)", re.UNICODE)
def simple_preprocess(doc, deacc=False, min_len=2, max_len=15):
    return [m.group() for m in PAT_ALPHABETIC.finditer(doc.lower())
            if min_len <= len(m.group()) <= max_len and not m.group().startswith("_")]
''')

# 4) newer torch loads checkpoints with weights_only=True by default; the repo's checkpoints need the old behaviour
for f in ["single_system.py", "cross_system.py"]:
    p = f"/content/LogDLR/{f}"; s = open(p).read()
    s = s.replace("torch.load(model_path)", "torch.load(model_path, weights_only=False)")
    open(p, "w").write(s)

# 5) point the repo's default paths at your files on Drive (symlinks, no copying)
D = "/content/drive/MyDrive/log_crosssys"
links = {"Thunderbird/Thunderbird.log": "TB_10M.log",      # first 10M lines = the repo's default nrows=10**7
         "BGL/BGL.log": "BGL.log", "Spirit/Spirit.log": "Spirit1G.log"}
for dst, src in links.items():
    d = f"/content/LogDLR/dataset/{dst}"
    if os.path.lexists(d): os.remove(d)
    os.symlink(f"{D}/{src}", d)
print(subprocess.run("ls -la /content/LogDLR/dataset/*/", shell=True, capture_output=True, text=True).stdout)

# 6) quick shim check
import sys; sys.path.insert(0, "/content/LogDLR")
from gensim.utils import simple_preprocess
print(simple_preprocess("RAS KERNEL INFO 1 ddr errors(s) detected and corrected on rank 0, symbol 24 bit_7", max_len=100))


# ---- run step A exactly as the repo ships it (Thunderbird -> BGL, repo defaults) ----
subprocess.run("cd /content/LogDLR && python cross_system.py 2>&1 | tee /content/logdlr_A_TB_BGL.log", shell=True, check=True)
