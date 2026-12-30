# Efficiency benchmark for the re-ID paper: run in ONE Kaggle cell with the GPU on (takes ~2 minutes).
# Measures backbone-only cost at 256x128 for ResNet-50 (last stride 1) and ViT-B/16.
import torch, torchvision, time, json, subprocess, sys
try: import timm
except ImportError:
    subprocess.run([sys.executable,"-m","pip","install","-q","timm"],check=True); import timm
from torch.utils.flop_counter import FlopCounterMode
dev="cuda" if torch.cuda.is_available() else "cpu"
print("device:",dev, torch.cuda.get_device_name(0) if dev=="cuda" else "")
def resnet():
    m=torchvision.models.resnet50(); m.layer4[0].conv2.stride=(1,1); m.layer4[0].downsample[0].stride=(1,1); m.fc=torch.nn.Identity(); return m
def vit(): return timm.create_model("vit_base_patch16_224",pretrained=False,img_size=(256,128),num_classes=0)
def sync():
    if dev=="cuda": torch.cuda.synchronize()
def bench(fn,n,warm):
    for _ in range(warm): fn()
    sync(); t=time.time()
    for _ in range(n): fn()
    sync(); return (time.time()-t)/n
res={}
for name,mk in [("ResNet-50",resnet),("ViT-B/16",vit)]:
    m=mk().to(dev); r={}
    r["params_M"]=round(sum(p.numel() for p in m.parameters())/1e6,2)
    m.eval(); x1=torch.randn(1,3,256,128,device=dev)
    with torch.no_grad(), FlopCounterMode(display=False) as f: m(x1)
    r["GMACs"]=round(f.get_total_flops()/2e9,2)
    N=50 if dev=="cuda" else 3
    for prec in ["fp32","fp16"]:
        if prec=="fp16" and dev!="cuda": continue
        ctx=(lambda: torch.autocast("cuda",dtype=torch.float16)) if prec=="fp16" else (lambda: torch.autocast("cpu",enabled=False))
        with torch.no_grad(), ctx():
            r[f"latency_bs1_ms_{prec}"]=round(1000*bench(lambda:m(x1),N,10 if dev=="cuda" else 1),2)
            B=128 if dev=="cuda" else 8; xb=torch.randn(B,3,256,128,device=dev)
            t=bench(lambda:m(xb),max(N//5,2),3 if dev=="cuda" else 1); r[f"throughput_img_s_{prec}"]=round(B/t,1)
    if dev=="cuda":
        torch.cuda.reset_peak_memory_stats(); 
        with torch.no_grad(): m(torch.randn(128,3,256,128,device=dev))
        r["infer_peak_mem_MB_bs128_fp32"]=round(torch.cuda.max_memory_allocated()/2**20)
        m.train(); opt=torch.optim.SGD(m.parameters(),lr=1e-3); xb=torch.randn(64,3,256,128,device=dev)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        def step():
            opt.zero_grad(); m(xb).float().pow(2).mean().backward(); opt.step()
        r["train_step_s_bs64_fp32"]=round(bench(step,10,3),3)
        r["train_peak_mem_MB_bs64_fp32"]=round(torch.cuda.max_memory_allocated()/2**20)
    res[name]=r; del m; 
    if dev=="cuda": torch.cuda.empty_cache()
print(json.dumps(res,indent=1))
json.dump(res,open("/kaggle/working/efficiency.json" if dev=="cuda" else "efficiency_cpu_test.json","w"),indent=1)
