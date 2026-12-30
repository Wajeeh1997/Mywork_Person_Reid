# ONE Kaggle cell. Shows (1) Rank-1/5/10 + mAP and (2) a picture of query -> top-5 retrieved images
# (green frame = same person, red = wrong person) for the models you trained. Needs the GPU on.
# It reuses the weights in /kaggle/working/logs, or downloads them from your private Hugging Face backup.

# ----------------------------- settings you may change -----------------------------
MODELS_TO_COMPARE = ["r50_market", "vit_market"]   # r50_market r50ibn_market vit_market r50_duke r50ibn_duke vit_duke
TEST_SETS         = ["DukeMTMC", "Market1501"]     # one picture + one table per test set
N_QUERIES         = 6                              # rows in the picture
TOP_K             = 5                              # Rank-1 ... Rank-5 images per model
QUERY_MODE        = "first_fails_last_succeeds"    # or "random"
SEED              = 3
# -----------------------------------------------------------------------------------
import os, re, glob, sys, subprocess, random
WORK  = os.environ.get("REID_WORK", "/kaggle/working")
INPUT = os.environ.get("REID_INPUT", "/kaggle/input")
REPO, LOGS = f"{WORK}/fast-reid", f"{WORK}/logs"
HF_REPO_NAME = "reid-results"
EPOCHS = {"r50": 120, "r50ibn": 120, "vit": 60}
CFG = {"r50": "configs/Market1501/bagtricks_R50.yml", "r50ibn": "configs/Market1501/bagtricks_R50-ibn.yml",
       "vit": "configs/Market1501/bagtricks_vit.yml"}
NICE = {"r50": "ResNet-50", "r50ibn": "ResNet-50-IBN", "vit": "ViT-B/16"}
TRAIN_ON = {"market": "Market1501", "duke": "DukeMTMC"}
SHORT = {"Market1501": "Market", "DukeMTMC": "Duke"}

def sh(c, check=True, cwd=None):
    print("$", c[:110]); r = subprocess.run(c, shell=True, cwd=cwd)
    if check and r.returncode: raise RuntimeError("failed: " + c)

# ---- repo + compatibility patches (same as the training notebook; safe to run twice) ----
COLL = {"Mapping","MutableMapping","Iterable","Sequence","Callable","Sized","Container","Hashable","Set","MutableSet","MutableSequence"}
_FROM = re.compile(r"^from collections import ([^\n(]+)$", re.M)
def _fix_from(m):
    names = [n.strip() for n in m.group(1).split(",")]
    old = [n for n in names if n not in COLL]; new = [n for n in names if n in COLL]
    if not new: return m.group(0)
    out = []
    if old: out.append("from collections import " + ", ".join(old))
    out.append("from collections.abc import " + ", ".join(new)); return "\n".join(out)
def patch_repo():
    for f in glob.glob(f"{REPO}/fastreid/**/*.py", recursive=True) + glob.glob(f"{REPO}/tools/**/*.py", recursive=True):
        s = o = open(f).read()
        s = re.sub(r"\bnp\.(int|float|bool)\b", r"\1", s); s = _FROM.sub(_fix_from, s)
        s = re.sub(r"\bcollections\.(%s)\b" % "|".join(COLL), r"collections.abc.\1", s)
        if s != o: open(f, "w").write(s)
if not os.path.isdir(f"{REPO}/fastreid"):
    sh(f"git clone --depth 1 https://github.com/JDAI-CV/fast-reid.git {REPO}")
sh("pip install -q yacs termcolor tabulate gdown tensorboard prettytable h5py scikit-learn opencv-python-headless Cython", check=False)
sh("pip install -q faiss-cpu", check=False)
patch_repo()
try:
    import faiss  # noqa: F401
except ImportError:             # only imported by FastReID's re-ranking code, which this cell never uses
    from unittest.mock import MagicMock
    sys.modules["faiss"] = MagicMock()
    print("faiss missing: using an empty stand-in (not needed here)")

def find_datasets():
    hits = sorted(set(os.path.dirname(h) for h in glob.glob(f"{INPUT}/**/bounding_box_train", recursive=True)))
    market = duke = None
    for h in hits:
        cams = {int(m.group(1)) for f in os.listdir(f"{h}/bounding_box_train") for m in [re.search(r"_c(\d)", f)] if m}
        if not cams: continue
        if max(cams) >= 7: duke = h
        else: market = h
    if not (market and duke): raise RuntimeError(f"Attach both datasets to the notebook. Found: {hits}")
    return market, duke
os.makedirs(f"{REPO}/datasets", exist_ok=True)
for name, src in zip(("Market-1501-v15.09.15", "DukeMTMC-reID"), find_datasets()):
    dst = f"{REPO}/datasets/{name}"
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(src, dst)

# ---- weights: local first, then the private Hugging Face backup ----
def find_weights(name):
    kind = name.split("_")[0]; ep = EPOCHS[kind]
    cands = [f"{LOGS}/{name}_{ep}ep/model_final.pth"]
    if name == "r50_market": cands.append(f"{LOGS}/market_r50_full/model_final.pth")
    for c in cands:
        if os.path.isfile(c): return c
    tok = None
    try:
        from kaggle_secrets import UserSecretsClient
        cl = UserSecretsClient()
        for lab in ("Person_Reid", "HF_TOKEN"):
            try:
                tok = cl.get_secret(lab)
                if tok: break
            except Exception: pass
    except Exception: pass
    tok = tok or os.environ.get("HF_TOKEN")
    if not tok: raise RuntimeError(f"No weights for {name} in {LOGS} and no Hugging Face token (secret Person_Reid).")
    sh("pip install -q huggingface_hub", check=False)
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=tok); rid = api.whoami()["name"] + "/" + HF_REPO_NAME
    pref = [name + "_", "market_r50_full/"] if name == "r50_market" else [name + "_"]
    for f in api.list_repo_files(rid):
        if f.endswith("model_final.pth") and any(f.startswith(p) for p in pref):
            print("downloading", f); return hf_hub_download(rid, f, local_dir=LOGS, token=tok)
    raise RuntimeError(f"model_final.pth for {name} not found locally or in {rid}")

# ---- FastReID model / data ----
import torch, numpy as np
_true_load = torch.serialization.load            # never replaced, so this is safe to run again and again
torch.load = lambda *a, **k: _true_load(*a, **{**k, "weights_only": k.get("weights_only", False)})
os.chdir(REPO); sys.path.insert(0, REPO)
from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer
from fastreid.utils.checkpoint import Checkpointer
from fastreid.data import build as data_build
from fastreid.data.common import CommDataset
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.transforms import build_transforms
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)

def load_model(name):
    kind = name.split("_")[0]
    cfg = get_cfg(); cfg.merge_from_file(CFG[kind])
    cfg.MODEL.BACKBONE.PRETRAIN = False; cfg.MODEL.DEVICE = dev; cfg.MODEL.WEIGHTS = ""
    cfg.freeze()
    model = DefaultTrainer.build_model(cfg)
    Checkpointer(model).load(find_weights(name)); model.eval()
    return model, cfg

@torch.no_grad()
def extract(model, cfg, items):
    ds = CommDataset(items, build_transforms(cfg, is_train=False), relabel=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=2,
                                         collate_fn=data_build.fast_batch_collator)
    out = []
    for b in loader:
        f = model({"images": b["images"].to(dev)})
        out.append(torch.nn.functional.normalize(f.float(), dim=1).cpu())
    return torch.cat(out)

def rank_all(qf, gf, qp, qc, gp, gc):
    """Returns for every query the gallery indices sorted by similarity, with same-person-same-camera removed."""
    sim = qf.to(dev) @ gf.to(dev).T
    bad = (gp.to(dev)[None, :] == qp.to(dev)[:, None]) & (gc.to(dev)[None, :] == qc.to(dev)[:, None])
    sim[bad] = -2.0
    order = sim.argsort(dim=1, descending=True)
    valid = (~bad).gather(1, order)
    match = (gp.to(dev)[order] == qp.to(dev)[:, None]) & valid
    return order.cpu(), match.cpu()

def metrics(match):
    ok = match.any(1); m = match[ok].float()
    cmc = (m.cumsum(1) > 0).float().mean(0)
    prec = m.cumsum(1) / torch.arange(1, m.shape[1] + 1)
    ap = (prec * m).sum(1) / m.sum(1)
    return 100 * cmc[0].item(), 100 * cmc[4].item(), 100 * cmc[9].item(), 100 * ap.mean().item()

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

def draw(test, qitems, gitems, rankings, labels, qsel, title, path):
    W, H, gap, ggap = 64, 128, 5, 22
    K = TOP_K; M = len(rankings); n = len(qsel)
    width = W + ggap + M * (K * (W + gap) + ggap)
    fig_w = 11; fig_h = fig_w * (n * (H + gap) + 40) / width
    fig, ax = plt.subplots(figsize=(fig_w, fig_h)); ax.set_xlim(0, width); ax.set_ylim(n * (H + gap) + 30, 0); ax.axis("off")
    ax.text(W / 2, 14, "Query", ha="center", va="center", fontsize=9, fontweight="bold")
    for r, qi in enumerate(qsel):
        y = 30 + r * (H + gap)
        im = Image.open(qitems[qi][0]).convert("RGB").resize((W, H))
        ax.imshow(im, extent=(0, W, y + H, y), aspect="auto"); ax.add_patch(Rectangle((0, y), W, H, fill=False, ec="#222", lw=2))
        for mi, (order, match) in enumerate(rankings):
            x0 = W + ggap + mi * (K * (W + gap) + ggap)
            if r == 0: ax.text(x0 + K * (W + gap) / 2, 14, labels[mi] + "   (Rank-1 ... Rank-%d)" % K, ha="center", va="center", fontsize=9, fontweight="bold")
            for k in range(K):
                gi = order[qi, k].item(); ok = bool(match[qi, k])
                im = Image.open(gitems[gi][0]).convert("RGB").resize((W, H)); x = x0 + k * (W + gap)
                ax.imshow(im, extent=(x, x + W, y + H, y), aspect="auto")
                ax.add_patch(Rectangle((x, y), W, H, fill=False, ec="#2e9e44" if ok else "#d62728", lw=2.5))
    ax.set_xlim(0, width); ax.set_ylim(n * (H + gap) + 30, 0)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.show()
    print("saved", path)

loaded = {n: load_model(n) for n in MODELS_TO_COMPARE}
for test in TEST_SETS:
    ds = DATASET_REGISTRY.get(test)(root=data_build._root)
    q, g = ds.query, ds.gallery
    qp = torch.tensor([x[1] for x in q]); qc = torch.tensor([x[2] for x in q])
    gp = torch.tensor([x[1] for x in g]); gc = torch.tensor([x[2] for x in g])
    print(f"\n=== tested on {test}: {len(q)} queries, {len(g)} gallery images ===")
    rankings, labels, rows = [], [], []
    for n in MODELS_TO_COMPARE:
        model, cfg = loaded[n]
        order, match = rank_all(extract(model, cfg, q), extract(model, cfg, g), qp, qc, gp, gc)
        rankings.append((order, match))
        trained = SHORT[TRAIN_ON[n.split("_")[1]]]
        labels.append(f"{NICE[n.split('_')[0]]} (trained on {trained})")
        r1, r5, r10, mAP = metrics(match); rows.append((labels[-1], r1, r5, r10, mAP))
    print(f"{'model':<42}{'Rank-1':>8}{'Rank-5':>8}{'Rank-10':>9}{'mAP':>8}")
    for lab, r1, r5, r10, mAP in rows: print(f"{lab:<42}{r1:8.2f}{r5:8.2f}{r10:9.2f}{mAP:8.2f}")
    rnd = random.Random(SEED)
    pool = [i for i in range(len(q)) if rankings[0][1][i].any()]
    chosen = []
    if QUERY_MODE == "first_fails_last_succeeds" and len(rankings) > 1:
        chosen = [i for i in pool if not rankings[0][1][i, 0] and rankings[-1][1][i, 0]]
        rnd.shuffle(chosen); chosen = chosen[:N_QUERIES]
        if len(chosen) < N_QUERIES: print("only", len(chosen), "queries where the first model fails and the last succeeds; filling with random ones")
    rest = [i for i in pool if i not in chosen]; rnd.shuffle(rest)
    qsel = (chosen + rest)[:N_QUERIES]
    draw(test, q, g, rankings, labels, qsel, f"Retrieval on {test}  (green = same person, red = different person)",
         f"{WORK}/retrieval_{test}.png")
