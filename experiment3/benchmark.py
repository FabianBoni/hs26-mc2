import argparse, csv, hashlib, json, os, platform, random, statistics, time
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity, record_function
from smallvit import Model

parser=argparse.ArgumentParser()
parser.add_argument('--device', choices=['cpu','cuda'],required=True)
parser.add_argument('--threads',type=int,default=4)
parser.add_argument('--steps',type=int,default=100)
parser.add_argument('--warmup',type=int,default=15)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument("--repeats", type=int, default=10)
a=parser.parse_args()
assert min(a.threads,a.steps,a.warmup)>0
gpu=a.device=='cuda'
if gpu and not torch.cuda.is_available():
    raise RuntimeError('Keine GPU verfügbar. Kein CPU-Fallback.')
torch.set_num_threads(a.threads)
torch.set_float32_matmul_precision('highest')
torch.backends.cudnn.allow_tf32=False
device=torch.device('cuda:0' if gpu else 'cpu')
data=torch.load('inputs.pt',map_location='cpu',weights_only=True)
out=a.out
out.mkdir(parents=True,exist_ok=False)
def save(name,obj):
    (out/name).write_text(json.dumps(obj,indent=2,default=str))
def csvout(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def sync():
    if gpu: torch.cuda.synchronize(device)
def cpu_name():
    p=Path('/proc/cpuinfo')
    return next((l.split(':')[-1].strip() for l in p.read_text().splitlines() if 'model name' in l),platform.processor()) if p.exists() else platform.processor()
meta=dict(device=str(device),cpu=cpu_name(),node=platform.node(),python=platform.python_version(),
          torch=torch.__version__,cuda=torch.version.cuda,threads=torch.get_num_threads(),
          precision=torch.get_float32_matmul_precision(),dtype='float32',autocast=False,
          seed=data['seed'],lr=data['lr'],warmup=a.warmup,steps=a.steps,optimizer='Adam',
          hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['smallvit.py','inputs.pt','benchmark.py']},
          slurm={k:os.getenv('SLURM_'+k) for k in ['JOB_ID','CPUS_PER_TASK','JOB_GPUS','MEM_PER_NODE','JOB_PARTITION','JOB_NODELIST']})
if gpu:
    prop=torch.cuda.get_device_properties(device)
    meta.update(gpu=prop.name,vram_bytes=prop.total_memory,visible=os.getenv('CUDA_VISIBLE_DEVICES'))
save('metadata.json',meta)
print(meta,flush=True)
raw=[]
summary=[]
for b in (4,64):
    host,target=data['batches'][b]
    assert host.shape==(b,3,64,64) and host.dtype==torch.float32
    assert target.shape==(b,) and target.dtype==torch.long
    x,y=host.to(device),target.to(device)
    def reset():
        global model,opt
        random.seed(data['seed'])
        torch.manual_seed(data['seed'])
        model=Model(**data['kwargs'])
        model.load_state_dict(data['weights'])
        model=model.float().to(device).train()
        assert all(p.device==x.device==y.device==device for p in model.parameters())
        opt=torch.optim.Adam(model.parameters(),lr=data['lr'])
    def step():
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(model(x),y)
        loss.backward()
        opt.step()
        return loss.detach()
    def measure(kind,fn):
        times=[]
        for rep in range(a.repeats):
            if kind=='step': reset()
            for _ in range(a.warmup): fn()
            sync()
            if gpu: torch.cuda.reset_peak_memory_stats(device)
            t=time.perf_counter()
            for _ in range(a.steps): last=fn()
            sync()
            ms=(time.perf_counter()-t)*1000/a.steps
            if kind=='step' and not torch.isfinite(last): raise ValueError('Loss nicht endlich')
            times.append(ms)
            raw.append(dict(batch=b,kind=kind,rep=rep+1,steps=a.steps,images=b*a.steps,
                            ms=ms,images_s=b*1000/ms,
                            allocated_peak=torch.cuda.max_memory_allocated() if gpu else None,
                            reserved_peak=torch.cuda.max_memory_reserved() if gpu else None))
        rates=[1000*b/t for t in times]
        summary.append(dict(batch=b,kind=kind,ms=statistics.mean(times),sd_ms=statistics.stdev(times),
                            images_s=statistics.mean(rates),sd_images_s=statistics.stdev(rates)))
        print(summary[-1],flush=True)
    measure('step',step)
    if gpu:
        def copy_batch():
            x.copy_(host,non_blocking=True)
            y.copy_(target,non_blocking=True)
        measure('H2D',copy_batch)
    csvout('runs.csv',raw)
    csvout('summary.csv',summary)
    reset()
    for _ in range(a.warmup): step()
    sync()
    acts=[ProfilerActivity.CPU]+([ProfilerActivity.CUDA] if gpu else [])
    with profile(activities=acts,record_shapes=True,profile_memory=True) as prof:
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with record_function('Forward + loss'):
                loss=torch.nn.functional.cross_entropy(model(x),y)
            with record_function('Backward'): loss.backward()
            with record_function('Adam'): opt.step()
            prof.step()
        sync()
    trace=out/f'trace_{b}.json'
    prof.export_chrome_trace(str(trace))
    csvout(f'operators_{b}.csv',[dict(op=e.key,shapes=e.input_shapes,calls=e.count,
        self_cpu_us=e.self_cpu_time_total,cpu_us=e.cpu_time_total,
        self_device_us=e.self_device_time_total,device_us=e.device_time_total,
        cpu_bytes=e.cpu_memory_usage,device_bytes=e.device_memory_usage)
        for e in prof.key_averages(group_by_input_shape=True)])
    if gpu:
        kernels={}
        for event in json.loads(trace.read_text())['traceEvents']:
            if event.get('cat')=='kernel':
                kernels.setdefault(event['name'],[]).append(event['dur'])
        if not kernels: raise RuntimeError('Keine CUDA-Kernel im Trace. CUPTI prüfen.')
        csvout(f'kernels_{b}.csv',[dict(kernel=k,calls=len(v),total_us=sum(v),mean_us=statistics.mean(v))
                                    for k,v in kernels.items()])
(out/'DONE').touch()
