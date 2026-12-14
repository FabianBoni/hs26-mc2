"""Was passiert mit Schrittzeit und Durchsatz, wenn nur die Batchgrösse variiert?"""
from common import resident, train_step, window, trace, write_csv
import statistics

def run(a, data, reset, out):
    if not 2 <= len(set(a.batches)) == len(a.batches) <= 4:
        raise ValueError("Wähle zwei bis vier verschiedene Batchgrössen.")
    if set(a.batches)-set(data["batches"]):
        raise ValueError("Im Export vorhanden: "+str(list(data["batches"])))
    rows, summary = [], []
    for b in sorted(a.batches):
        x,y = resident(data,b,a.device)
        group=[]
        for rep in range(a.repeats):
            model,opt = reset()
            def step():
                return train_step(model,opt,x,y)
            for _ in range(a.warmup):
                step()
            result=window(step,a.device,a.steps,b)
            group.append(dict(mode="manual",rep=rep+1,**result))
            if a.trace and rep==a.repeats-1 and b in (min(a.batches),max(a.batches)):
                trace(step,a.device,out/f"trace_{b}.json")
            del model,opt
        del x,y
        rows.extend(group)
        s=dict(batch=b,repeats=a.repeats)
        for key in ("ms","images_s","allocated_bytes","reserved_bytes"):
            values=[r[key] for r in group if r[key] is not None]
            if values:
                s[key]=statistics.mean(values)
                s[key+"_sd"]=statistics.stdev(values)
        summary.append(s)
        write_csv(out/"runs.csv",rows)
        write_csv(out/"summary.csv",summary)
    # TODO: GPU-Auslastung separat mit Zeitstempeln erfassen und Messfenstern zuordnen.
