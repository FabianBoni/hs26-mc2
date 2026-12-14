from pathlib import Path
import argparse, importlib
from common import ROOT, load, save_meta

def main():
    p=argparse.ArgumentParser()
    p.add_argument("experiment",choices=["exp4","exp5","exp6","exp7","exp8","opt1","opt2","opt3"])
    p.add_argument("--run",action="store_true",help="Ohne dieses Flag nur den Plan anzeigen")
    p.add_argument("--source",type=Path,default=ROOT.parent/"exp3")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--batches",type=int,nargs="+",default=[4,64])
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--warmup",type=int,default=15)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--trace",action="store_true")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    module=importlib.import_module(a.experiment)
    print(module.__doc__)
    if not a.run: return
    if not hasattr(module,"run"): p.error("Lernvorlage. Erst TODOs ergänzen und run(a,data,reset,out) definieren.")
    if not a.out or a.repeats<3 or min(a.steps,a.warmup,a.threads,*a.batches)<1:
        p.error("Neues --out, positive Werte und mindestens drei Wiederholungen nötig.")
    data,reset=load(a.source,a.device,a.threads)
    a.out.mkdir(parents=True,exist_ok=False)
    save_meta(a.out,a,data)
    module.run(a,data,reset,a.out)
    (a.out/"DONE").touch()

if __name__=="__main__":
    main()
