# RECIPE-MATCHED RUNS for the re-ID paper (reuses the setup, backup and evaluation code of the final queue script).
# FINAL queue for the paper (FastReID on Kaggle): ViT on DukeMTMC-reID, an ImageNet-1k-only ViT control, and
# repeated runs of the Market-trained models. Earlier results are built in (EXTRA_ROWS) and are not re-run.
# Survives a Kaggle session dying: results are backed up to a private Hugging Face repo; run the same
# cell again to restore, skip finished stages and resume.
import os, sys, re, glob, json, time, csv, shutil, threading, subprocess, collections, traceback, queue

# ================================ SETTINGS ===================================
QUICK = False       # True: 2-epoch smoke test of every queued stage (about 30 min). False: the real thing.
# ONE queue, run in this order (all resumable):
#   1. vit_duke        ViT-B/16 trained on DukeMTMC-reID        (reverse direction for the ViT)        ~7.5 h
#   2. deit_market     ViT-B/16 with ImageNet-1k-ONLY weights (DeiT-B) on Market-1501 -> tested on Duke
#                      (separates architecture from the 21k pretraining)                                 ~6 h
#   3. *_r2, *_r3      two more independent runs of the three Market-trained models (ResNet-50,
#                      ResNet-50-IBN, ViT-B/16) -> mean and standard deviation over 3 runs
# With "GPU T4 x2" two jobs run at the same time, one per GPU. With one GPU they run one after another.
# Kaggle stops a session after 12 h. Nothing is lost: results and checkpoints are backed up to your private
# Hugging Face repo every 5 minutes. If the queue is not finished, press Save & Run All again and it carries on.
QUEUE = ["vit_duke", "deit_market",
         "vit_market_r2", "r50_market_r2", "r50ibn_market_r2",
         "vit_market_r3", "r50_market_r3", "r50ibn_market_r3"]
REQUIRE_BACKUP = True   # stop immediately if the Hugging Face token is missing (a 12 h run without backup is a waste)
EPOCHS = {"r50": 120, "r50ibn": 120, "vit": 60}    # used when QUICK=False
CKPT_EVERY = {"r50": 10, "r50ibn": 10, "vit": 5}   # epochs between checkpoints (smaller = less lost on a crash)
HF_REPO_NAME = "reid-results"        # private repo created under your Hugging Face account
SYNC_SECONDS = 300                   # backup interval while training
MAX_RETRIES = 2                      # automatic restarts of a crashed training run
SYNC_QUICK = False                   # also back up the 2-epoch smoke-test runs?
ADABN = True                         # AdaBN cross-domain evaluation of the ResNet models (no retraining)
PARALLEL = True                      # use every visible GPU at once
# =============================================================================

WORK = os.environ.get("REID_WORK", "/kaggle/working")
INPUT = os.environ.get("REID_INPUT", "/kaggle/input")
REPO = f"{WORK}/fast-reid"
LOGS = f"{WORK}/logs"
PRE = f"{WORK}/pretrained"
VIT_W = f"{PRE}/jx_vit_base_p16_224-80ecf9dd.pth"
VIT_URL = ("https://github.com/rwightman/pytorch-image-models/releases/download/"
           "v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth")
DEIT_W = f"{PRE}/deit_base_patch16_224-b5f2ef4d.pth"
DEIT_URL = "https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth"
DEIT_HF = "timm/deit_base_patch16_224.fb_in1k"       # fallback source for the same ImageNet-1k-only weights
DEIT_NORM = ('MODEL.PIXEL_MEAN "[123.675, 116.28, 103.53]" MODEL.PIXEL_STD "[58.395, 57.12, 57.375]" ')
CFG = {"r50": "./configs/Market1501/bagtricks_R50.yml",
       "r50ibn": "./configs/Market1501/bagtricks_R50-ibn.yml",
       "vit": "./configs/Market1501/bagtricks_vit.yml"}
def _m(kind, train, pre="jx", run=1):
    return dict(kind=kind, train=train, pre=pre, run=run)


MODELS = {
    # run 1 of these (and the ResNet Duke models) are already finished: see EXTRA_ROWS
    "r50_market": _m("r50", "Market1501"), "r50_duke": _m("r50", "DukeMTMC"),
    "r50ibn_market": _m("r50ibn", "Market1501"), "r50ibn_duke": _m("r50ibn", "DukeMTMC"),
    "vit_market": _m("vit", "Market1501"), "vit_duke": _m("vit", "DukeMTMC"),
    # new in this queue
    "deit_market": _m("vit", "Market1501", pre="deit"),
    "vit_market_r2": _m("vit", "Market1501", run=2), "vit_market_r3": _m("vit", "Market1501", run=3),
    "r50_market_r2": _m("r50", "Market1501", run=2), "r50_market_r3": _m("r50", "Market1501", run=3),
    "r50ibn_market_r2": _m("r50ibn", "Market1501", run=2), "r50ibn_market_r3": _m("r50ibn", "Market1501", run=3),
}
BOTH = "('Market1501','DukeMTMC')"
DUKE_ONLY = "DATASETS.NAMES \"('DukeMTMC',)\" DATASETS.TESTS \"('DukeMTMC',)\" "
# Results of the finished ResNet-50 and ResNet-50-IBN runs, copied from the earlier Kaggle log.
# Row format: [stage, trained_on, tested_on, type, rank1, rank5, rank10, mAP]
EXTRA_ROWS = [
    ["vit_market", "Market1501", "Market1501", "same-domain", 93.94, 98.07, 98.93, 85.82],
    ["vit_market", "Market1501", "DukeMTMC", "cross-domain", 61.27, 74.51, 79.13, 43.69],
    ["r50_market", "Market1501", "Market1501", "same-domain", 94.24, 98.28, 99.02, 86.18],
    ["r50_market", "Market1501", "DukeMTMC", "cross-domain", 29.13, 43.54, 49.82, 16.14],
    ["r50_market+AdaBN", "Market1501", "DukeMTMC", "cross+AdaBN", 37.03, 54.35, 59.61, 23.42],
    ["r50_duke", "DukeMTMC", "DukeMTMC", "same-domain", 86.22, 94.12, 96.14, 76.35],
    ["r50_duke", "DukeMTMC", "Market1501", "cross-domain", 48.57, 65.44, 71.94, 22.69],
    ["r50_duke+AdaBN", "DukeMTMC", "Market1501", "cross+AdaBN", 51.96, 69.09, 75.86, 25.75],
    ["r50ibn_market", "Market1501", "Market1501", "same-domain", 95.22, 98.57, 99.05, 87.78],
    ["r50ibn_market", "Market1501", "DukeMTMC", "cross-domain", 42.32, 58.48, 64.59, 27.20],
    ["r50ibn_market+AdaBN", "Market1501", "DukeMTMC", "cross+AdaBN", 43.54, 59.52, 65.53, 28.85],
    ["r50ibn_duke", "DukeMTMC", "DukeMTMC", "same-domain", 89.41, 94.97, 96.27, 79.04],
    ["r50ibn_duke", "DukeMTMC", "Market1501", "cross-domain", 53.89, 69.57, 75.39, 26.90],
    ["r50ibn_duke+AdaBN", "DukeMTMC", "Market1501", "cross+AdaBN", 55.17, 71.05, 76.57, 28.58],
]
OLD_R50_MARKET = f"{LOGS}/market_r50_full"   # your earlier finished ResNet run is reused

os.makedirs(LOGS, exist_ok=True)


def sh(cmd, check=True, cwd=None):
    r = subprocess.run(cmd, shell=True, cwd=cwd)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed (exit {r.returncode}): {cmd[:150]}")
    return r.returncode


# ----------------------------------------------------------------------------
# Hugging Face backup
# ----------------------------------------------------------------------------
api = repo_id = hf_token = None
_uploaded = {}                 # path relative to LOGS -> (size, mtime) already safe remotely
_lock = threading.Lock()
PERIODIC = re.compile(r"^model_\d+\.pth$")


def _key(path):
    st = os.stat(path)
    return (st.st_size, int(st.st_mtime))


def setup_hf():
    global api, repo_id, hf_token
    hf_token = None
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        for label in ("Person_Reid", "HF_TOKEN"):      # the secret label(s) to look for
            try:
                hf_token = client.get_secret(label)
                if hf_token:
                    break
            except Exception:
                pass
    except Exception:
        pass
    hf_token = hf_token or os.environ.get("HF_TOKEN")
    if not hf_token:
        print("!" * 72)
        print("NO HF_TOKEN FOUND. Results are NOT backed up: if the session dies they are lost.")
        print("Add the Kaggle secret Person_Reid (Add-ons > Secrets, switch it on) and run again.")
        print("!" * 72)
        if REQUIRE_BACKUP:
            raise RuntimeError("Stopped on purpose: no Hugging Face token (secret Person_Reid) is attached to this notebook.")
        return
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        sh("pip install -q huggingface_hub")
    from huggingface_hub import HfApi
    api = HfApi(token=hf_token)
    user = api.whoami()["name"]            # raises if the token is wrong: better to stop now
    repo_id = f"{user}/{HF_REPO_NAME}"
    api.create_repo(repo_id, private=True, exist_ok=True)
    print("Backup repo (private): https://huggingface.co/" + repo_id)


def restore(weights=False, only_prefix=None):
    """Download files that exist remotely but not locally. weights=False: everything except .pth."""
    if not api:
        return
    from huggingface_hub import hf_hub_download
    for f in api.list_repo_files(repo_id):
        if f.startswith("."):
            continue
        if f.endswith(".pth") != weights:
            continue
        if only_prefix and not f.startswith(only_prefix + "/"):
            continue
        dst = os.path.join(LOGS, f)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            hf_hub_download(repo_id, f, local_dir=LOGS, token=hf_token)
            print("restored", f)
        _uploaded[f] = _key(dst)


def _latest_periodic(d):
    """Newest periodic checkpoint in a folder = highest number (names are zero-padded)."""
    try:
        names = [f for f in os.listdir(d) if PERIODIC.match(f)]
    except OSError:
        return None
    return max(names) if names else None


def fix_last_checkpoint(out):
    """--resume reads 'last_checkpoint'. If the file it names is missing (pruned or not restored), repoint it."""
    p = f"{out}/last_checkpoint"
    if not os.path.isfile(p):
        return
    ref = open(p).read().strip()
    if os.path.isfile(f"{out}/{ref}"):
        return
    alt = _latest_periodic(out)
    if alt:
        open(p, "w").write(alt)
        print(f"[resume] last_checkpoint pointed to missing {ref}; now {alt}")
    else:
        os.remove(p)
        print(f"[resume] last_checkpoint pointed to missing {ref}; no checkpoint found, restarting this stage")


def _walk():
    for root, dirs, files in os.walk(LOGS):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        rel_root = os.path.relpath(root, LOGS)
        if not SYNC_QUICK and any(p.endswith("_2ep") for p in rel_root.split(os.sep)):
            continue
        yield root, files


def sync(note="auto"):
    if not api:
        return
    from huggingface_hub import CommitOperationAdd
    with _lock:
        ops, marks, now = [], {}, time.time()
        for root, files in _walk():
            latest = _latest_periodic(root)
            for f in files:
                if f.startswith("."):
                    continue
                if PERIODIC.match(f) and f != latest:
                    continue                      # only the newest periodic checkpoint is kept
                p = os.path.join(root, f)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if f.endswith(".pth") and now - st.st_mtime < 30:
                    continue                      # may still be being written
                rel = os.path.relpath(p, LOGS)
                k = (st.st_size, int(st.st_mtime))
                if _uploaded.get(rel) == k:
                    continue
                ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=p))
                marks[rel] = k
        if not ops:
            return
        try:
            api.create_commit(repo_id=repo_id, operations=ops,
                              commit_message=f"sync ({note}) {time.strftime('%Y-%m-%d %H:%M:%S')}")
            _uploaded.update(marks)
            mb = sum(m[0] for m in marks.values()) / 1e6
            print(f"[sync:{note}] backed up {len(ops)} file(s), {mb:.0f} MB")
            _prune_local()
        except Exception as e:
            print("[sync] FAILED (will retry):", repr(e)[:300])


def _prune_local():
    """Delete older periodic checkpoints (keeps the 20 GB disk from filling). Only once the newest
    one is safely backed up, or when no backup is configured."""
    for root, files in _walk():
        latest = _latest_periodic(root)
        if not latest:
            continue
        safe = api is None or os.path.relpath(os.path.join(root, latest), LOGS) in _uploaded
        if not safe:
            continue
        for f in files:
            if PERIODIC.match(f) and f != latest:
                try:
                    os.remove(os.path.join(root, f))
                except OSError:
                    pass


_stop = threading.Event()


def _watcher():
    while not _stop.wait(SYNC_SECONDS):
        try:
            sync("periodic")
            _prune_local()
        except Exception as e:
            print("[sync] watcher error:", repr(e)[:200])


# ----------------------------------------------------------------------------
# Environment: clone, install, patch, link datasets, pretrained weights
# ----------------------------------------------------------------------------
COLL = {"Mapping", "MutableMapping", "Iterable", "Sequence", "Callable", "Sized", "Container",
        "Hashable", "Set", "MutableSet", "MutableSequence"}
_FROM = re.compile(r"^from collections import ([^\n(]+)$", re.M)


def _fix_from(m):
    names = [n.strip() for n in m.group(1).split(",")]
    old = [n for n in names if n not in COLL]
    new = [n for n in names if n in COLL]
    if not new:
        return m.group(0)
    out = []
    if old:
        out.append("from collections import " + ", ".join(old))
    out.append("from collections.abc import " + ", ".join(new))
    return "\n".join(out)


def patch_repo(repo=None):
    """All compatibility patches for old FastReID vs. current Python/NumPy/PyTorch. Safe to run twice."""
    repo = repo or REPO
    files = (glob.glob(f"{repo}/fastreid/**/*.py", recursive=True) +
             glob.glob(f"{repo}/tools/**/*.py", recursive=True))
    for f in files:
        s = o = open(f).read()
        s = re.sub(r"\bnp\.(int|float|bool)\b", r"\1", s)                      # removed NumPy aliases
        s = _FROM.sub(_fix_from, s)                                            # collections -> collections.abc
        s = re.sub(r"\bcollections\.(%s)\b" % "|".join(COLL), r"collections.abc.\1", s)
        if s != o:
            open(f, "w").write(s)
    # old checkpoint format: torch.load(weights_only=False) inside the training script
    p = f"{repo}/tools/train_net.py"
    s = open(p).read()
    if "_orig_torch_load" not in s:
        patch = ("import torch as _t\n_orig_torch_load = _t.load\n"
                 "def _load(*a, **k):\n    k.setdefault('weights_only', False)\n"
                 "    return _orig_torch_load(*a, **k)\n_t.load = _load\n")
        open(p, "w").write(patch + s)
    # contiguous-params optimiser wrapper breaks gradient scaling on current PyTorch
    p = f"{repo}/fastreid/solver/build.py"
    s = open(p).read()
    s2 = s.replace("def build_optimizer(cfg, model, contiguous=True):",
                   "def build_optimizer(cfg, model, contiguous=False):")
    if s2 != s:
        open(p, "w").write(s2)


def prep_repo():
    if not os.path.isdir(f"{REPO}/fastreid"):
        sh(f"git clone --depth 1 https://github.com/JDAI-CV/fast-reid.git {REPO}")
    sh("pip install -q yacs termcolor tabulate gdown tensorboard prettytable h5py "
       "scikit-learn opencv-python-headless Cython")
    sh("pip install -q faiss-cpu", check=False)
    patch_repo()


def find_datasets():
    hits = sorted(set(os.path.dirname(h) for h in
                      glob.glob(f"{INPUT}/**/bounding_box_train", recursive=True)))
    market = duke = None
    for h in hits:
        cams = set()
        for f in os.listdir(f"{h}/bounding_box_train"):
            m = re.search(r"_c(\d)", f)
            if m:
                cams.add(int(m.group(1)))
        if not cams:
            continue
        if max(cams) >= 7:
            duke = h          # DukeMTMC-reID has 8 cameras
        else:
            market = h        # Market-1501 has 6
    if not (market and duke):
        raise RuntimeError(f"Need both datasets attached to the notebook. Found: {hits}")
    return market, duke


def link_datasets():
    market, duke = find_datasets()
    os.makedirs(f"{REPO}/datasets", exist_ok=True)
    for name, src in (("Market-1501-v15.09.15", market), ("DukeMTMC-reID", duke)):
        dst = f"{REPO}/datasets/{name}"
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
        print(name, "->", src)


def get_vit_weights():
    os.makedirs(PRE, exist_ok=True)
    if not (os.path.isfile(VIT_W) and os.path.getsize(VIT_W) > 300e6):
        sh(f"wget -q -O {VIT_W} {VIT_URL}")
    if os.path.getsize(VIT_W) < 300e6:
        raise RuntimeError("ViT weights download looks incomplete")


def get_deit_weights():
    """DeiT-B/16, trained on ImageNet-1k only (no ImageNet-21k). Primary: Facebook's file; fallback: Hugging Face."""
    os.makedirs(PRE, exist_ok=True)
    ok = lambda: os.path.isfile(DEIT_W) and os.path.getsize(DEIT_W) > 300e6
    if not ok():
        sh(f"wget -q -O {DEIT_W} {DEIT_URL}", check=False)
    if not ok():
        print("[deit] direct download failed, trying Hugging Face", DEIT_HF)
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        p = hf_hub_download(DEIT_HF, "model.safetensors", token=hf_token)
        torch.save(load_file(p), DEIT_W)
    if not ok():
        raise RuntimeError("DeiT weights unavailable")


# ----------------------------------------------------------------------------
# Running the experiments
# ----------------------------------------------------------------------------
NOISE = ("UserWarning", "TypedStorage", "ByteStorage", "FutureWarning", "with autocast", "warnings.warn")


ctx = threading.local()           # per-worker: which GPU and log prefix this thread uses
WORKERS = 4                       # data-loader workers per job (lowered when two jobs share the CPU)


def run_stream(cmd):
    env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONUNBUFFERED="1")
    gpu, tag = getattr(ctx, "gpu", None), getattr(ctx, "tag", "")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    p = subprocess.Popen(cmd, shell=True, cwd=REPO, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")
    tail, n = collections.deque(maxlen=60), 0
    for line in p.stdout:
        tail.append(line)
        if any(x in line for x in NOISE):
            continue
        if "epoch/iter" in line:
            n += 1
            if n % 25:
                continue
        print(tag + line, end="")
    return p.wait(), "".join(tail)


def out_dir(name):
    ep = 2 if QUICK else EPOCHS[MODELS[name]["kind"]]
    if name == "r50_market" and not QUICK and os.path.isdir(OLD_R50_MARKET):
        return OLD_R50_MARKET, ep
    return f"{LOGS}/{name}_{ep}ep", ep


def model_opts(name):
    """Command-line config overrides that belong to a model (needed again at evaluation time)."""
    m = MODELS[name]
    if m["kind"] == "vit" and m["pre"] == "deit":
        return DEIT_NORM          # DeiT was trained with ImageNet mean/std, not 0.5/0.5
    return ""


def train(name):
    m = MODELS[name]
    out, ep = out_dir(name)
    final = f"{out}/model_final.pth"
    if os.path.isfile(final):
        print(f"[{name}] training already finished")
        return True
    ds = "" if m["train"] == "Market1501" else DUKE_ONLY
    if m["kind"] in ("r50", "r50ibn"):
        extra = "MODEL.BACKBONE.PRETRAIN True SOLVER.AMP.ENABLED True "
    else:
        extra = f"MODEL.BACKBONE.PRETRAIN_PATH {DEIT_W if m['pre'] == 'deit' else VIT_W} " + model_opts(name)
    ev = 1 if ep <= 5 else 20
    cmd = (f"python tools/train_net.py --config-file {CFG[m['kind']]} --num-gpus 1 --resume "
           f"{extra}{ds}SOLVER.MAX_EPOCH {ep} SOLVER.CHECKPOINT_PERIOD {CKPT_EVERY[m['kind']]} "
           f"TEST.EVAL_PERIOD {ev} DATALOADER.NUM_WORKERS {WORKERS} OUTPUT_DIR {out}")
    for attempt in range(MAX_RETRIES + 1):
        fix_last_checkpoint(out)
        print("=" * 12, f"TRAIN {name}: {ep} epochs -> {out} (attempt {attempt + 1})", "=" * 12)
        t = time.time()
        rc, tail = run_stream(cmd)
        print(f"[{name}] attempt {attempt + 1} ended after {(time.time() - t) / 60:.1f} min (exit {rc})")
        sync(f"{name} after training")
        if os.path.isfile(final):
            return True
        print(f"[{name}] no model_final.pth. Last output:\n{tail}")
    return False


ROW = re.compile(r"^\|\s*(Market1501|DukeMTMC)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|",
                 re.M)


def read_results(ev_out):
    txt = "".join(open(f, errors="replace").read() for f in sorted(glob.glob(f"{ev_out}/log*.txt")))
    last = {}
    for d, r1, r5, r10, mAP in ROW.findall(txt):
        last[d] = (float(r1), float(r5), float(r10), float(mAP))
    return last


def evaluate(name):
    m = MODELS[name]
    out, _ = out_dir(name)
    ev_out = f"{out}/eval_both"
    shutil.rmtree(ev_out, ignore_errors=True)
    os.makedirs(ev_out)
    print("=" * 12, f"EVAL {name} on Market1501 + DukeMTMC", "=" * 12)
    cmd = (f"python tools/train_net.py --config-file {CFG[m['kind']]} --eval-only --num-gpus 1 "
           f"MODEL.WEIGHTS {out}/model_final.pth MODEL.BACKBONE.PRETRAIN False {model_opts(name)}"
           f"DATASETS.TESTS \"{BOTH}\" DATALOADER.NUM_WORKERS {WORKERS} OUTPUT_DIR {ev_out}")
    rc, tail = run_stream(cmd)
    res = read_results(ev_out)
    if len(res) < 2:
        print(f"[{name}] evaluation incomplete (exit {rc}). Last output:\n{tail}")
    rows = []
    for tgt, (r1, r5, r10, mAP) in res.items():
        kind = "same-domain" if tgt == m["train"] else "cross-domain"
        rows.append([name, m["train"], tgt, kind, r1, r5, r10, mAP])
    return rows


def stage(name):
    out, _ = out_dir(name)
    os.makedirs(out, exist_ok=True)
    done = f"{out}/DONE.json"
    if os.path.isfile(done):
        print(f"[{name}] already complete (results restored from backup) -> skipped")
        return
    restore(weights=True, only_prefix=os.path.basename(out))     # pull checkpoints for this stage
    if not train(name):
        print(f"[{name}] FAILED, moving on. Run the cell again to retry from the last checkpoint.")
        return
    rows = evaluate(name)
    if len({r[2] for r in rows}) == 2:
        json.dump({"name": name, "rows": rows}, open(done, "w"))
    sync(f"{name} finished")


ADABN_SCRIPT = r'''import torch as _t
_orig_torch_load = _t.load
def _load(*a, **k):
    k.setdefault('weights_only', False)
    return _orig_torch_load(*a, **k)
_t.load = _load

import sys
sys.path.append('.')
import logging
import torch
from torch import nn

from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer, default_argument_parser, default_setup
from fastreid.utils.checkpoint import Checkpointer
from fastreid.data import build as data_build
from fastreid.data.common import CommDataset
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.transforms import build_transforms


def main():
    parser = default_argument_parser()
    parser.add_argument("--adapt-set", required=True, help="registered name of the target dataset")
    args = parser.parse_args()
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.freeze()
    default_setup(cfg, args)
    log = logging.getLogger("fastreid.adabn")

    model = DefaultTrainer.build_model(cfg)
    Checkpointer(model).load(cfg.MODEL.WEIGHTS)

    # Unlabeled TRAIN images of the target domain, test-time transforms. Labels are never used.
    data = DATASET_REGISTRY.get(args.adapt_set)(root=data_build._root)
    ds = CommDataset(data.train, build_transforms(cfg, is_train=False), relabel=False)
    loader, _ = data_build.build_reid_test_loader(
        test_set=ds, test_batch_size=cfg.TEST.IMS_PER_BATCH, num_query=0, num_workers=3)

    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    log.info("AdaBN: %d BatchNorm layers, %d unlabeled %s train images", len(bns), len(ds), args.adapt_set)
    if not bns:
        raise RuntimeError("model has no BatchNorm layers: AdaBN does not apply")
    model.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None        # cumulative average over all batches
        m.train()                # only BN layers collect statistics
    n = 0
    with torch.no_grad():
        for batch in loader:
            model(batch)
            n += 1
    for m in bns:
        m.eval()
    log.info("AdaBN: statistics recomputed from %d batches", n)

    cfg.defrost()
    cfg.DATASETS.TESTS = (args.adapt_set,)
    cfg.freeze()
    return DefaultTrainer.test(cfg, model)


if __name__ == "__main__":
    main()
'''


def adabn_stage(name):
    """Evaluate a finished ResNet on the OTHER domain after recomputing its BatchNorm statistics on that
    domain's unlabeled training images. No labels, no query/gallery, no retraining."""
    m = MODELS[name]
    if not ADABN or m["kind"] not in ("r50", "r50ibn"):
        return
    out, _ = out_dir(name)
    if not os.path.isfile(f"{out}/DONE.json"):
        return
    done = f"{out}/ADABN.json"
    if os.path.isfile(done):
        print(f"[{name}] AdaBN already done -> skipped")
        return
    if not os.path.isfile(f"{out}/model_final.pth"):
        restore(weights=True, only_prefix=os.path.basename(out))
    target = "DukeMTMC" if m["train"] == "Market1501" else "Market1501"
    ev_out = f"{out}/adabn_to_{target}"
    shutil.rmtree(ev_out, ignore_errors=True)
    os.makedirs(ev_out)
    p_ab = f"{REPO}/tools/adabn_eval.py"
    if not (os.path.isfile(p_ab) and open(p_ab).read() == ADABN_SCRIPT):    # two jobs may call this at once
        open(p_ab, "w").write(ADABN_SCRIPT)
    print("=" * 12, f"ADABN {name}: adapt BN on unlabeled {target} train images, test on {target}", "=" * 12)
    cmd = (f"python tools/adabn_eval.py --config-file {CFG[m['kind']]} --adapt-set {target} "
           f"MODEL.WEIGHTS {out}/model_final.pth DATASETS.TESTS \"('{target}',)\" "
           f"DATALOADER.NUM_WORKERS {WORKERS} OUTPUT_DIR {ev_out}")
    rc, tail = run_stream(cmd)
    res = read_results(ev_out)
    if target not in res:
        print(f"[{name}] AdaBN evaluation failed (exit {rc}). Last output:\n{tail}")
        return
    r1, r5, r10, mAP = res[target]
    rows = [[name + "+AdaBN", m["train"], target, "cross+AdaBN", r1, r5, r10, mAP]]
    json.dump({"name": name, "rows": rows}, open(done, "w"))
    sync(f"{name} adabn")


LABEL = {"r50": "ResNet-50", "r50ibn": "ResNet-50-IBN", "vit": "ViT-B/16"}


def label_of(stage_name):
    base = stage_name.replace("+AdaBN", "")
    m = MODELS[base]
    lab = LABEL[m["kind"]] + (" (IN-1k only)" if m["pre"] == "deit" else "")
    if m["run"] > 1:
        lab += f" run {m['run']}"
    return lab + (" + AdaBN" if stage_name.endswith("+AdaBN") else "")


def group_of(stage_name):
    """Runs of the same configuration: 'vit_market', 'vit_market_r2', 'vit_market_r3' -> 'vit_market'."""
    return re.sub(r"_r\d$", "", stage_name.replace("+AdaBN", "")) + ("+AdaBN" if stage_name.endswith("+AdaBN") else "")


def run_statistics(rows):
    """Mean and sample standard deviation over repeated runs, per configuration and test set."""
    import statistics as st
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(group_of(r[0]), r[2], r[3])].append(r)
    out = []
    for (g, tgt, typ), rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        r1 = [r[4] for r in rs]
        mp = [r[7] for r in rs]
        out.append([g, tgt, typ, len(rs), st.mean(r1), st.stdev(r1), st.mean(mp), st.stdev(mp)])
    return out


def export_paper_files(rows, stats):
    """LaTeX table, markdown table and a run-info file for the paper, written next to the CSV."""
    order = {k: i for i, k in enumerate(MODELS)}
    rows = sorted(rows, key=lambda r: (order[r[0].replace("+AdaBN", "")], r[0].endswith("+AdaBN"), r[3] != "same-domain"))
    short = {"same-domain": "same", "cross-domain": "cross", "cross+AdaBN": "cross"}
    tex = ["\\begin{tabular}{llllrrrr}", "\\toprule",
           "Model & Train & Test & Setting & R-1 & R-5 & R-10 & mAP \\\\", "\\midrule"]
    md = ["| Model | Train | Test | Setting | R-1 | R-5 | R-10 | mAP |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lab = label_of(r[0])
        tex.append(f"{lab} & {r[1]} & {r[2]} & {short[r[3]]} & {r[4]:.1f} & {r[5]:.1f} & {r[6]:.1f} & {r[7]:.1f} \\\\")
        md.append(f"| {lab} | {r[1]} | {r[2]} | {short[r[3]]} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} |")
    tex += ["\\bottomrule", "\\end{tabular}"]
    md += ["", "Mean and sample standard deviation over repeated runs:", "",
           "| Configuration | Test | Setting | n | Rank-1 mean | Rank-1 std | mAP mean | mAP std |", "|---|---|---|---|---|---|---|---|"]
    for g, tgt, typ, n, m1, s1, mm, sm in stats:
        md.append(f"| {g} | {tgt} | {typ} | {n} | {m1:.2f} | {s1:.2f} | {mm:.2f} | {sm:.2f} |")
    finished = {r[0].replace("+AdaBN", "") for r in rows}
    info = {"epochs": {k: (2 if QUICK else EPOCHS[k]) for k in EPOCHS}, "quick": QUICK,
            "queue": QUEUE, "finished_stages": sorted(finished),
            "queued_but_not_finished": sorted(set(QUEUE) - finished),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    tag = "quick" if QUICK else "full"
    for ext, text in (("tex", "\n".join(tex)), ("md", "\n".join(md))):
        for d in (LOGS, WORK):
            open(f"{d}/results_table_{tag}.{ext}", "w").write(text + "\n")
    for d in (LOGS, WORK):
        json.dump(info, open(f"{d}/run_info_{tag}.json", "w"), indent=1)
    print("\n".join(md))
    if info["queued_but_not_finished"]:
        print("\nQUEUE NOT FINISHED:", info["queued_but_not_finished"], "-> press Save & Run All again (it resumes).")
    else:
        print(f"\nQUEUE FINISHED. Files for the paper (in the Output tab): results_table_{tag}.md / .tex / results_summary_{tag}.csv")


def summary():
    rows = []
    for name in MODELS:
        for fn in ("DONE.json", "ADABN.json"):
            d = f"{out_dir(name)[0]}/{fn}"
            if os.path.isfile(d):
                rows += json.load(open(d))["rows"]
    have = {(r[0], r[2], r[3]) for r in rows}
    rows += [r for r in EXTRA_ROWS if (r[0], r[2], r[3]) not in have]
    print("\n" + "=" * 92)
    print(f"{'model':<22}{'trained on':<13}{'tested on':<13}{'type':<14}{'R-1':>8}{'R-5':>8}{'R-10':>8}{'mAP':>8}")
    for r in rows:
        print(f"{r[0]:<22}{r[1]:<13}{r[2]:<13}{r[3]:<14}{r[4]:>8.2f}{r[5]:>8.2f}{r[6]:>8.2f}{r[7]:>8.2f}")
    same = {r[0]: r for r in rows if r[3] == "same-domain"}
    print("\nCross-domain drop (same-domain minus cross-domain):")
    for r in rows:
        if r[3] == "cross-domain" and r[0] in same:
            s_ = same[r[0]]
            print(f"  {r[0]:<22} Rank-1 {s_[4] - r[4]:6.2f}   mAP {s_[7] - r[7]:6.2f}")
    plain = {r[0]: r for r in rows if r[3] == "cross-domain"}
    gains = [(r, plain[r[0][:-len("+AdaBN")]]) for r in rows if r[3] == "cross+AdaBN"
             and r[0][:-len("+AdaBN")] in plain]
    if gains:
        print("\nAdaBN gain over plain cross-domain (adapted minus plain):")
        for a, b in gains:
            print(f"  {a[0]:<22} Rank-1 {a[4] - b[4]:+6.2f}   mAP {a[7] - b[7]:+6.2f}")
    stats = run_statistics(rows)
    if stats:
        print("\nRepeated runs: mean +- sample std (n = number of runs)")
        for g, tgt, typ, n, m1, s1, mm, sm in stats:
            print(f"  {g:<24}{tgt:<12}{typ:<13} n={n}  Rank-1 {m1:6.2f} +- {s1:4.2f}   mAP {mm:6.2f} +- {sm:4.2f}")
    tag = "quick" if QUICK else "full"
    path = f"{LOGS}/results_summary_{tag}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "trained_on", "tested_on", "type", "rank1", "rank5", "rank10", "mAP"])
        w.writerows(rows)
    shutil.copy(path, f"{WORK}/results_summary_{tag}.csv")
    print("saved", path)
    export_paper_files(rows, stats)
    return rows


def count_gpus():
    try:
        out = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout
        n = len([l for l in out.splitlines() if l.startswith("GPU")])
    except Exception:
        n = 0
    return max(n, 1)


def worker(gpu, jobs):
    ctx.gpu = gpu
    while True:
        try:
            name = jobs.get_nowait()
        except queue.Empty:
            return
        ctx.tag = f"[gpu{gpu} {name}] " if NGPU > 1 else f"[{name}] "
        try:
            stage(name)
            adabn_stage(name)
        except Exception:
            print(f"{ctx.tag}ERROR:\n{traceback.format_exc()}")


def main():
    global NGPU, WORKERS
    todo = QUEUE
    print(f"MODE: {'QUICK (2 epochs)' if QUICK else 'FULL'}   queue: {todo}")
    sh("nvidia-smi -L", check=False)
    NGPU = count_gpus() if PARALLEL else 1
    WORKERS = 4 if NGPU == 1 else 3
    print(f"GPUs used in parallel: {NGPU}")
    setup_hf()
    if api:
        restore(weights=False)                       # logs, DONE markers, last_checkpoint files
        sync("startup")                              # immediately protect anything already on disk
    threading.Thread(target=_watcher, daemon=True).start()
    try:
        prep_repo()
        link_datasets()
        if any(MODELS[k]["kind"] == "vit" and MODELS[k]["pre"] == "jx" for k in todo):
            get_vit_weights()
        if any(MODELS[k]["pre"] == "deit" for k in todo):
            get_deit_weights()
        jobs = queue.Queue()
        for name in todo:
            jobs.put(name)
        threads = [threading.Thread(target=worker, args=(g, jobs)) for g in range(NGPU)]
        for t in threads:
            t.start()
            time.sleep(20)        # stagger the starts so the two jobs do not download/compile at the same moment
        for t in threads:
            t.join()
        summary()
    finally:
        _stop.set()
        sync("final")
        if api:
            print("Everything is backed up at https://huggingface.co/" + repo_id)



NGPU = 1


# =============================================================================
# RECIPE-MATCHED RUNS  (answers: "is the CNN/ViT gap just the training recipe?")
# Trains ResNet-50 and ResNet-50-IBN on Market-1501 with the ViT's recipe (SGD, cosine schedule, no AMP,
# no label smoothing, soft-margin triplet, gradient clipping, 60 epochs), then evaluates on Market-1501 and DukeMTMC.
# Optionally (RUN_VIT_WITH_CNN_RECIPE) trains the ViT with the ResNet recipe (Adam, step schedule, AMP, label
# smoothing 0.1, margin 0.3, 120 epochs): the reverse control. The original runs are untouched.
# =============================================================================
RUN_VIT_WITH_CNN_RECIPE = False     # extra ~4-5 h on one T4. Adam at 3.5e-4 may be unstable for a ViT: see notes.

VIT_RECIPE = ("SOLVER.AMP.ENABLED False SOLVER.OPT SGD SOLVER.BASE_LR 0.008 SOLVER.WEIGHT_DECAY 0.0001 "
              "SOLVER.WEIGHT_DECAY_NORM 0.0001 SOLVER.SCHED CosineAnnealingLR SOLVER.ETA_MIN_LR 0.000016 "
              "SOLVER.WARMUP_FACTOR 0.01 SOLVER.WARMUP_ITERS 1000 SOLVER.CLIP_GRADIENTS.ENABLED True "
              "MODEL.LOSSES.CE.EPSILON 0.0 MODEL.LOSSES.TRI.MARGIN 0.0 ")
CNN_RECIPE = ("SOLVER.AMP.ENABLED True SOLVER.OPT Adam SOLVER.BASE_LR 0.00035 SOLVER.WEIGHT_DECAY 0.0005 "
              "SOLVER.WEIGHT_DECAY_NORM 0.0005 SOLVER.SCHED MultiStepLR SOLVER.STEPS \"[40, 90]\" SOLVER.GAMMA 0.1 "
              "SOLVER.WARMUP_FACTOR 0.1 SOLVER.WARMUP_ITERS 2000 SOLVER.CLIP_GRADIENTS.ENABLED False "
              "MODEL.LOSSES.CE.EPSILON 0.1 MODEL.LOSSES.TRI.MARGIN 0.3 ")

EPOCHS.update({"r50m": 60, "r50ibnm": 60, "vitm": 120})
CKPT_EVERY.update({"r50m": 10, "r50ibnm": 10, "vitm": 5})
CFG.update({"r50m": CFG["r50"], "r50ibnm": CFG["r50ibn"], "vitm": CFG["vit"]})
RECIPE = {"r50m": VIT_RECIPE, "r50ibnm": VIT_RECIPE, "vitm": CNN_RECIPE}
MODELS.update({"r50_matched_market": _m("r50m", "Market1501"),
               "r50ibn_matched_market": _m("r50ibnm", "Market1501"),
               "vit_matched_market": _m("vitm", "Market1501")})


def train(name):                      # same as the queue script's train(), plus the recipe overrides
    m = MODELS[name]
    out, ep = out_dir(name)
    final = f"{out}/model_final.pth"
    if os.path.isfile(final):
        print(f"[{name}] training already finished")
        return True
    if m["kind"] in ("r50m", "r50ibnm"):
        extra = "MODEL.BACKBONE.PRETRAIN True " + RECIPE[m["kind"]]
    else:
        extra = f"MODEL.BACKBONE.PRETRAIN_PATH {VIT_W} " + RECIPE[m["kind"]]
    ev = 1 if ep <= 5 else 20
    cmd = (f"python tools/train_net.py --config-file {CFG[m['kind']]} --num-gpus 1 --resume "
           f"{extra}SOLVER.MAX_EPOCH {ep} SOLVER.CHECKPOINT_PERIOD {CKPT_EVERY[m['kind']]} "
           f"TEST.EVAL_PERIOD {ev} DATALOADER.NUM_WORKERS {WORKERS} OUTPUT_DIR {out}")
    for attempt in range(MAX_RETRIES + 1):
        fix_last_checkpoint(out)
        print("=" * 12, f"TRAIN {name}: {ep} epochs -> {out} (attempt {attempt + 1})", "=" * 12)
        t = time.time()
        rc, tail = run_stream(cmd)
        print(f"[{name}] attempt {attempt + 1} ended after {(time.time() - t) / 60:.1f} min (exit {rc})")
        sync(f"{name} after training")
        if os.path.isfile(final):
            return True
        print(f"[{name}] no model_final.pth. Last output:\n{tail}")
    return False


def matched_worker(gpu, jobs):
    ctx.gpu = gpu
    while True:
        try:
            name = jobs.get_nowait()
        except queue.Empty:
            return
        ctx.tag = f"[gpu{gpu} {name}] " if NGPU > 1 else f"[{name}] "
        try:
            stage(name)
        except Exception:
            print(f"{ctx.tag}ERROR:\n{traceback.format_exc()}")


def matched_main():
    global NGPU, WORKERS
    todo = ["r50_matched_market", "r50ibn_matched_market"] + (["vit_matched_market"] if RUN_VIT_WITH_CNN_RECIPE else [])
    print("MODE:", "QUICK (2 epochs)" if QUICK else "FULL", " queue:", todo)
    sh("nvidia-smi -L", check=False)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("STOPPED: no GPU in this session. Set Accelerator to GPU T4 and run again.")
    NGPU = min(count_gpus(), len(todo))
    WORKERS = 4 if NGPU == 1 else 3
    setup_hf()
    if not api:
        raise RuntimeError("Hugging Face token (Kaggle secret Person_Reid) is required.")
    restore(weights=False)
    sync("startup")
    threading.Thread(target=_watcher, daemon=True).start()
    try:
        prep_repo()
        link_datasets()
        if RUN_VIT_WITH_CNN_RECIPE:
            get_vit_weights()
        jobs = queue.Queue()
        for n in todo:
            jobs.put(n)
        threads = [threading.Thread(target=matched_worker, args=(g, jobs)) for g in range(NGPU)]
        for t in threads:
            t.start()
            time.sleep(20)
        for t in threads:
            t.join()
        print("\n==== RESULTS (Rank-1 / mAP, %) ====")
        for n in todo:
            d = f"{out_dir(n)[0]}/DONE.json"
            if not os.path.isfile(d):
                print(f"{n}: NOT FINISHED (run the cell again to resume)")
                continue
            for r in json.load(open(d))["rows"]:
                print(f"{n:28s} train {r[1]:10s} test {r[2]:10s} {r[3]:13s} R1 {r[4]:6.2f}  mAP {r[7]:6.2f}")
    finally:
        _stop.set()
        sync("final")
        print("Everything is backed up at https://huggingface.co/" + repo_id)


matched_main()
