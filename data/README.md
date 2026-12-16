# Private SmallViT inputs

I need no dataset files for reporting. I keep `data/inputs.pt` (transformed Places365 images and initial weights), the dataset and other exports local. Git ignores everything under `data/` except this guide. Removing the tensor from the index leaves the original file on disk and earlier commits unchanged. The historical Experiment 1 notebook and its preview PNGs also show an example image and a patch.

## Regenerate inputs for a new run

I use Places365-Standard at 256 × 256 pixels. I keep the official file lists, categories, `data_256_standard/` and `val_256/` together in `data/places365/` or set `PLACES365_ROOT` to their parent. I disable automatic downloads. Experiments 1 and 2 use these local splits directly.

From the project root I run only the commands needed for the selected experiment. Each requires a new output file.

```bash
python -m src.utils.prepare data/inputs.pt
python -m src.utils.exp5_inputs data/places.pt
python -m src.utils.exp8_inputs data/train.tar
```

- For 3–8 I use `inputs.pt`. I initialize SmallViT with seed 42 and take the first 4 and 64 images from the same seeded training subset. I resize to 64 × 64 and scale to [0, 1]. I preserve the original serialized layer names. The command compares the SHA256 with the historical export. To check an existing export I can supply a different destination.
- For 5–7 I also use `places.pt` with 4,096 seeded training examples stored as bytes. I compare both hashes with the relevant `provenance.txt`. Dataset order and library versions can affect the export.
- For 8 I also package 24,576 seeded training indices, original JPEGs, categories and a file manifest. I transfer `train.tar` privately to a separate project where the job extracts it into `data/places365/`. Archive metadata can vary between exports.

## Slurm provenance for Experiments 5–8

I prepare one private job directory per experiment with its source, notebook, cluster script and inputs. I set `n` to the experiment number and record the first notebook cell, revision, local changes and hashes before submitting. I keep these files in place until the job has copied them.

```bash
n=5
python -c 'import json,sys; print("".join(json.load(open(sys.argv[1]))["cells"][0]["source"]), end="")' "Experiment $n/experiment_$n.ipynb" > hyp
files=(src/experiments/exp"$n".py src/utils/{benchmarking,smallvit,paths,gpu_samples}.py cluster/exp"$n".sh data/inputs.pt hyp)
if [[ "$n" == 8 ]]; then
    files+=(src/experiments/exp4.py src/utils/{data_loading,exp8_dataset,exp8_inputs,exp8_monitor}.py data/train.tar)
else
    files+=(data/places.pt src/utils/{data_loading,exp5_inputs}.py)
    if [[ "$n" != 5 ]]; then
        files+=(src/experiments/exp5.py)
    fi
fi
{
    git rev-parse HEAD
    git status --short
    sha256sum "${files[@]}"
} > provenance.txt
```

I create the record in my Git checkout before transferring the private job files if the cluster copy has no Git metadata. I keep the dataset, tensor exports and tar archive out of new commits.
