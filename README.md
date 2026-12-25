# AIGCTrustDetect at COLING 2027 | Task 1, Phase 2

This repository contains the submitted V5 detection pipeline and its [technical report](technical_report.pdf). The task is three-way multilingual classification of one text at a time. Label 0 means human-written, 1 means LLM-generated, and 2 means human-written and subsequently refined by an LLM.

## Materials and scope

Follow the [official task rules and data terms](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1). Obtain the [training set](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json) and the [Phase 2 input](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json) from the organizers. No task texts, record-level outputs, private checkpoints or third-party model files are distributed here.

The release rebuilds the five selected base classifiers from all 19,200 official training groups. It includes the fitted two-stage main and fallback coefficients in `evidence/model_lock.json`. These are fixed parameters of the system. They were fitted on four grouped development folds covering 8,863 sources, using the code in `shift5.heads`, `cal5.getbase` and `blend.train`. Neither those predictions nor a historical search over alternative systems is required to reproduce the selected model. The release does not run that search. No Phase 1 inputs or labels are required.

## Environment

Reference setup: Windows 11 x64, CPython 3.12.14, PyTorch 2.11.0 with CUDA 12.8, NVIDIA RTX 3060 Laptop GPU (6 GB), [WinLibs GCC 14.2.0 POSIX UCRT r3](https://github.com/brechtsanders/winlibs_mingw/releases/tag/14.2.0posix-12.0.0-ucrt-r3) with OpenMP. Extract the toolchain and put its `mingw64/bin` on the current shell's PATH before building. Optionally set `CXX` to the full path of g++. Use a CUDA-compatible driver. The native counting tables use several GB of host RAM and scratch files. Allow substantial free disk space for intermediate training arrays and model assets.

Run in PowerShell, in a fresh checkout at the repository root. Git must preserve LF for the configuration file as specified by .gitattributes. Run Python with assertions enabled. Do not use -O or PYTHONOPTIMIZE. PyTorch is installed separately to select the reference CUDA wheel.

~~~powershell
py -3.12 -m venv .venv
$P = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $P -m pip install -r requirements.txt
& $P -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
& $P -m pip check
g++ --version
~~~

## Rebuild, audit and predict

~~~powershell
& $P -B src/assets.py --download
& $P -B -u src/rebuild.py all
& $P -B src/audit_train.py --out output/train_audit
& $P -B src/assets.py --download --include-test
& $P -B -u src/phase2.py
& $P -B src/check_submission.py
~~~

1. The first command downloads only the training data and pinned pretrained assets. For offline use, supply the files in the paths below and omit both occurrences of `--download`. Inference runs locally. Only the separate asset provisioner downloads files.
2. The rebuild command runs six stages in order. They may also be invoked separately as `src/rebuild.py build`, `cache`, `statistical`, `miniRaw`, `xEdit`, and `seal`, one process per stage. First compile four C++17 helpers with -O3 and OpenMP and run synthetic group-exclusion and ordering checks. The cache stage computes styles, token windows and source-excluded features. Next fit the statistical branches and each encoder. Finally bind the eleven trained artifacts to the frozen configuration in `private/export_phase/ready.json`. Keep the training input, run directory, weights and sealed model together. Start from a new checkout when changing the code or configuration.
3. The audit reads official training data only. Use a new output directory. It writes summary.json and four per-label frequency tables for the 78 and 178 style features before and after basic cleaning. Pass `--no-cache` to recompute all style rows directly. It independently counts exact distinct token types and adjacent pairs, excluding the full originating triple from raw reference counts. The training-only reference checks are 3,085 changed rows from basic cleaning and 196 cleaned rows routed to the encoder-only head.
4. Provision the Phase 2 file after fitting. The feature helpers count only the training prefix. Each additional document is queried separately against frozen references. The training blocks are checked for equality with their original training-only values. GPU batches accelerate independent forward passes. Pooling is confined to windows of the same document. There is no comparison of test texts, corpus-dependent preprocessing, retrieval, prediction balancing or adaptation.
5. The predictions are written to `output/prediction.json` in input order. The checker validates the input digest, schema, label types and all original IDs. It optionally accepts `--zip path/to/submission.zip` to check the three filenames, CRCs, URL syntax and report equality. A platform format pass does not determine task performance.

### Asset identities

| Local path | SHA-256 or pinned model revision |
|---|---|
| input/train.json | `621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b` |
| input/testp2.json | `755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139` |
| weights/mini | [microsoft/Multilingual-MiniLM-L12-H384](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384/tree/6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf) at `6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf` |
| weights/xlmr | [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089) at `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |

Each model directory needs config.json, sentencepiece.bpe.model and its weights file (pytorch_model.bin for MiniLM and model.safetensors for XLM-R). Individual digests are recorded in `evidence/weights_mini.json` and `evidence/weights_xlmr.json`.

### Reproducibility scope

Seeds in branch order are 311, 42, 5939, 71929 and 790123. Refer to the report for schedules and objectives. Frozen-model inference and a fresh optimization run have different reproducibility guarantees. A new fit can vary across hardware, compiler, floating-point kernels or package versions. Use the reference environment for comparison. Never tune a model to match evaluation-set outputs. No prediction files belong in this repository.

