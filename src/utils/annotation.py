import re
import subprocess
from pathlib import Path


# The labels refer only to the five profiled steps in the archived CPU traces.
def annotate(source, run_dir):
    folder = Path(run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    nodes = dict(re.findall(r"(\d+) \[label=<(.*?)</TABLE>>", source, re.S))
    for number, name in [("1", "unfold"), ("3", "Linear"), ("22", "mean")]:
        if f">{name}<BR" not in nodes.get(number, ""):
            raise ValueError(
                f"Expected {name} at node {number}. The graph structure has changed."
            )

    annotations = r"""
    graph [labelloc=t fontname="Helvetica" fontsize=14
           label="SmallViT  |  CPU Profiling\nTensor shapes for batch size 4  ·  Self CPU time over 5 steps per batch size"]
    node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10
          margin="0.16,0.11" color="#238264" fillcolor="#E4F7ED"]
    patch [label="Forward  ·  Patch Extraction\naten::im2col\nB4   2.989 ms (6.08 %)    |    B64   6.852 ms (10.29 %)"]
    projection [label="Forward  ·  Patch Projection\nB64   aten::mm   3.112 ms (4.67 %)\nB4   aten::linear   2.546 ms (5.18 %) across all linear layers"]
    copy_node [label="Memory  ·  reshape / clone\nB64   aten::copy_   3.524 ms (5.29 %)\nTensor shape (64, 64, 192)"
           color="#C56B11" fillcolor="#FFF1D9"]
    gradient [label="Backward  ·  Weight Gradient (16, 192)\nB64   aten::mm   2.261 ms (3.39 %)"
              color="#BF4055" fillcolor="#FDE8ED"]
    pooling [label="Forward  ·  Mean Pooling\nB4   aten::div_   4.004 ms (8.15 %)"]
    {rank=same; 1; patch}
    {rank=same; 3; projection}
    {rank=same; 2; copy_node}
    {rank=same; 4; gradient}
    {rank=same; 22; pooling}
    edge [style=dashed dir=none constraint=false color="#238264"]
    1 -> patch
    3 -> projection
    3 -> copy_node [color="#C56B11"]
    3 -> gradient [color="#BF4055"]
    22 -> pooling
    """
    dot = source.rstrip().removesuffix("}") + annotations + "\n}"
    for extension in ("svg", "pdf"):
        target = folder / f"smallvit_annotated.{extension}"
        subprocess.run(
            ["dot", "-T" + extension, "-o", str(target)],
            input=dot,
            text=True,
            check=True,
        )
        print(target.resolve())
