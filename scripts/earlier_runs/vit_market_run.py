# FastReID experiments on Kaggle: ResNet-50, ResNet-50-IBN and ViT-B/16, trained on Market-1501 and
# DukeMTMC-reID, tested same-domain and cross-domain, plus AdaBN adaptation for the ResNets.
# Survives a Kaggle session dying: results are backed up to a private Hugging Face repo; run the same
# cell again to restore, skip finished stages and resume.
import os, sys, re, glob, json, time, csv, shutil, threading, subprocess, collections, traceback

# ================================ SETTINGS ===================================
QUICK = False       # True: 2-epoch smoke test of every stage. False: full runs.
# This commit: ViT on Market-1501 only (about 6.5 h incl. setup and tests). All ResNet results are taken from the
# earlier log (EXTRA_ROWS below), so they are not touched. Next commit (after the weekly GPU quota resets):
# set "vit_market" to False and "vit_duke" to True (about 7.5 h). Finished/partial stages are restored automatically.
RUN = {"r50_market": False, "r50_duke": False, "r50ibn_market": False, "r50ibn_duke": False,
       "vit_market": True, "vit_duke": False}
REQUIRE_BACKUP = True   # stop immediately if the Hugging Face token is missing (a 12 h run without backup is a waste)
EPOCHS = {"r50_market": 120, "r50_duke": 120, "r50ibn_market": 120, "r50ibn_duke": 120,
          "vit_market": 60, "vit_duke": 60}   # used when QUICK=False
CKPT_EVERY = {"r50": 10, "r50ibn": 10, "vit": 5}   # epochs between checkpoints (smaller = less lost on a crash)
HF_REPO_NAME = "reid-results"        # private repo created under your Hugging Face account
SYNC_SECONDS = 300                   # backup interval while training
MAX_RETRIES = 2                      # automatic restarts of a crashed training run
SYNC_QUICK = False                   # also back up the 2-epoch smoke-test runs?
ADABN = True                         # AdaBN cross-domain evaluation of the ResNet models (no retraining)
# =============================================================================

WORK = os.environ.get("REID_WORK", "/kaggle/working")
INPUT = os.environ.get("REID_INPUT", "/kaggle/input")
REPO = f"{WORK}/fast-reid"
LOGS = f"{WORK}/logs"
PRE = f"{WORK}/pretrained"
VIT_W = f"{PRE}/jx_vit_base_p16_224-80ecf9dd.pth"
VIT_URL = ("https://github.com/rwightman/pytorch-image-models/releases/download/"
           "v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth")
CFG = {"r50": "./configs/Market1501/bagtricks_R50.yml",
       "r50ibn": "./configs/Market1501/bagtricks_R50-ibn.yml",
       "vit": "./configs/Market1501/bagtricks_vit.yml"}
MODELS = {
    "r50_market": dict(kind="r50", train="Market1501"),
    "r50_duke":   dict(kind="r50", train="DukeMTMC"),
    "r50ibn_market": dict(kind="r50ibn", train="Market1501"),
    "r50ibn_duke":   dict(kind="r50ibn", train="DukeMTMC"),
    "vit_market": dict(kind="vit", train="Market1501"),
    "vit_duke":   dict(kind="vit", train="DukeMTMC"),
}
BOTH = "('Market1501','DukeMTMC')"
DUKE_ONLY = "DATASETS.NAMES \"('DukeMTMC',)\" DATASETS.TESTS \"('DukeMTMC',)\" "
# Results of the finished ResNet-50 and ResNet-50-IBN runs, copied from the earlier Kaggle log.
# Row format: [stage, trained_on, tested_on, type, rank1, rank5, rank10, mAP]
EXTRA_ROWS = [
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


# ----------------------------------------------------------------------------
# Running the experiments
# ----------------------------------------------------------------------------
NOISE = ("UserWarning", "TypedStorage", "ByteStorage", "FutureWarning", "with autocast", "warnings.warn")


def run_stream(cmd):
    env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONUNBUFFERED="1")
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
        print(line, end="")
    return p.wait(), "".join(tail)


def out_dir(name):
    ep = 2 if QUICK else EPOCHS[name]
    if name == "r50_market" and not QUICK and os.path.isdir(OLD_R50_MARKET):
        return OLD_R50_MARKET, ep
    return f"{LOGS}/{name}_{ep}ep", ep


def train(name):
    m = MODELS[name]
    out, ep = out_dir(name)
    final = f"{out}/model_final.pth"
    if os.path.isfile(final):
        print(f"[{name}] training already finished")
        return True
    ds = "" if m["train"] == "Market1501" else DUKE_ONLY
    extra = ("MODEL.BACKBONE.PRETRAIN True SOLVER.AMP.ENABLED True " if m["kind"] in ("r50", "r50ibn")
             else f"MODEL.BACKBONE.PRETRAIN_PATH {VIT_W} ")
    ev = 1 if ep <= 5 else 20
    cmd = (f"python tools/train_net.py --config-file {CFG[m['kind']]} --num-gpus 1 --resume "
           f"{extra}{ds}SOLVER.MAX_EPOCH {ep} SOLVER.CHECKPOINT_PERIOD {CKPT_EVERY[m['kind']]} "
           f"TEST.EVAL_PERIOD {ev} DATALOADER.NUM_WORKERS 4 OUTPUT_DIR {out}")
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
           f"MODEL.WEIGHTS {out}/model_final.pth MODEL.BACKBONE.PRETRAIN False "
           f"DATASETS.TESTS \"{BOTH}\" DATALOADER.NUM_WORKERS 4 OUTPUT_DIR {ev_out}")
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
        test_set=ds, test_batch_size=cfg.TEST.IMS_PER_BATCH, num_query=0, num_workers=4)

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
    open(f"{REPO}/tools/adabn_eval.py", "w").write(ADABN_SCRIPT)
    print("=" * 12, f"ADABN {name}: adapt BN on unlabeled {target} train images, test on {target}", "=" * 12)
    cmd = (f"python tools/adabn_eval.py --config-file {CFG[m['kind']]} --adapt-set {target} "
           f"MODEL.WEIGHTS {out}/model_final.pth DATASETS.TESTS \"('{target}',)\" "
           f"DATALOADER.NUM_WORKERS 4 OUTPUT_DIR {ev_out}")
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


def export_paper_files(rows):
    """LaTeX table, markdown table and a run-info file for the paper, written next to the CSV."""
    def pretty(r):
        base = r[0].replace("+AdaBN", "")
        lab = LABEL[MODELS[base]["kind"]] + (" + AdaBN" if r[0].endswith("+AdaBN") else "")
        return lab, r[1], r[2], {"same-domain": "same", "cross-domain": "cross", "cross+AdaBN": "cross"}[r[3]]
    order = {k: i for i, k in enumerate(MODELS)}
    rows = sorted(rows, key=lambda r: (order[r[0].replace("+AdaBN", "")], r[0].endswith("+AdaBN"), r[3] != "same-domain"))
    tex = ["\\begin{tabular}{llllrrrr}", "\\toprule",
           "Model & Train & Test & Setting & R-1 & R-5 & R-10 & mAP \\\\", "\\midrule"]
    md = ["| Model | Train | Test | Setting | R-1 | R-5 | R-10 | mAP |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lab, tr, te, st = pretty(r)
        tex.append(f"{lab} & {tr} & {te} & {st} & {r[4]:.1f} & {r[5]:.1f} & {r[6]:.1f} & {r[7]:.1f} \\\\")
        md.append(f"| {lab} | {tr} | {te} | {st} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} |")
    tex += ["\\bottomrule", "\\end{tabular}"]
    info = {"epochs": {k: (2 if QUICK else EPOCHS[k]) for k in MODELS}, "quick": QUICK,
            "finished_stages": sorted({r[0].replace("+AdaBN", "") for r in rows}),
            "missing_stages": sorted(set(MODELS) - {r[0].replace("+AdaBN", "") for r in rows}),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    tag = "quick" if QUICK else "full"
    for ext, text in (("tex", "\n".join(tex)), ("md", "\n".join(md))):
        for d in (LOGS, WORK):
            open(f"{d}/results_table_{tag}.{ext}", "w").write(text + "\n")
    for d in (LOGS, WORK):
        json.dump(info, open(f"{d}/run_info_{tag}.json", "w"), indent=1)
    print("\n".join(md))
    if info["missing_stages"]:
        print("\nNOT FINISHED YET:", info["missing_stages"], "-> run this cell again (it resumes).")
    else:
        print("\nALL STAGES FINISHED. Files for the paper: results_table_full.tex / .md / results_summary_full.csv")


def summary():
    rows = []
    for name in MODELS:
        for fn in ("DONE.json", "ADABN.json"):
            d = f"{out_dir(name)[0]}/{fn}"
            if os.path.isfile(d):
                rows += json.load(open(d))["rows"]
    have = {(r[0], r[2], r[3]) for r in rows}
    rows += [r for r in EXTRA_ROWS if (r[0], r[2], r[3]) not in have]
    print("\n" + "=" * 86)
    print(f"{'model':<20}{'trained on':<13}{'tested on':<13}{'type':<14}{'R-1':>8}{'R-5':>8}{'R-10':>8}{'mAP':>8}")
    for r in rows:
        print(f"{r[0]:<20}{r[1]:<13}{r[2]:<13}{r[3]:<14}{r[4]:>8.2f}{r[5]:>8.2f}{r[6]:>8.2f}{r[7]:>8.2f}")
    same = {r[0]: r for r in rows if r[3] == "same-domain"}
    print("\nCross-domain drop (same-domain minus cross-domain):")
    for r in rows:
        if r[3] == "cross-domain" and r[0] in same:
            s = same[r[0]]
            print(f"  {r[0]:<20} Rank-1 {s[4] - r[4]:6.2f}   mAP {s[7] - r[7]:6.2f}")
    plain = {r[0]: r for r in rows if r[3] == "cross-domain"}
    gains = [(r, plain[r[0][:-len("+AdaBN")]]) for r in rows if r[3] == "cross+AdaBN"
             and r[0][:-len("+AdaBN")] in plain]
    if gains:
        print("\nAdaBN gain over plain cross-domain (adapted minus plain):")
        for a, b in gains:
            print(f"  {a[0]:<20} Rank-1 {a[4] - b[4]:+6.2f}   mAP {a[7] - b[7]:+6.2f}")
    tag = "quick" if QUICK else "full"
    path = f"{LOGS}/results_summary_{tag}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "trained_on", "tested_on", "type", "rank1", "rank5", "rank10", "mAP"])
        w.writerows(rows)
    shutil.copy(path, f"{WORK}/results_summary_{tag}.csv")
    print("saved", path)
    export_paper_files(rows)
    return rows


def main():
    print(f"MODE: {'QUICK (2 epochs)' if QUICK else 'FULL'}   stages: {[k for k, v in RUN.items() if v]}")
    sh("nvidia-smi -L", check=False)
    setup_hf()
    if api:
        restore(weights=False)                       # logs, DONE markers, last_checkpoint files
        sync("startup")                              # immediately protect anything already on disk
    threading.Thread(target=_watcher, daemon=True).start()
    try:
        prep_repo()
        link_datasets()
        if any(RUN[k] for k in MODELS if MODELS[k]["kind"] == "vit"):
            get_vit_weights()
        for name in MODELS:
            if RUN[name]:
                try:
                    stage(name)
                    adabn_stage(name)
                except Exception:
                    print(f"[{name}] ERROR:\n{traceback.format_exc()}")
        summary()
    finally:
        _stop.set()
        sync("final")
        if api:
            print("Everything is backed up at https://huggingface.co/" + repo_id)


if os.environ.get("REID_NO_MAIN") != "1":
    main()
