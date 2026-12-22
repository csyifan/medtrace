# MedTrace

**Step-Verifiable Data and Reinforcement Learning for Medical Image Reasoning**

[🌐 Project website](https://csyifan.github.io/medtrace/) · [📄 arXiv PDF](https://arxiv.org/pdf/2612.36561) · [🤗 Hugging Face checkpoints](https://huggingface.co/collections/lyfcan/medtrace)

MedTrace trains medical vision-language models to report an examination type, one observation per image, a conclusion, and an answer. It checks the properties supported by the training annotations and routes local rewards to the corresponding response segments. This repository contains the data-building pipeline, the verl training adapters, and evaluation tools for M3CoTBench and MedFrameQA. MedTrace is a research implementation for offline experiments.

## Installation

From the repository root, create a Python 3.11 environment and install the package.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Validate the CPU reward and evaluation paths with synthetic inputs. These checks run without GPU hardware, model downloads, benchmark files, or API credentials.

```bash
python -m unittest discover -s tests -v
python scripts/rl/variant_info.py medtrace credit
```

The repository uses the `twi` Python module and retains the `TWI_*` environment variables. The legacy names `fgrl` and `fgrl_m3mf` resolve to `medtrace` and `medtrace_next`. The `rl-fgrl` evaluation entry supports existing model servers.

## Evaluate the Hugging Face checkpoints

| Evaluation model key | Hugging Face model ID |
| --- | --- |
| `medtrace-4b` | [`lyfcan/MedTrace-4B`](https://huggingface.co/lyfcan/MedTrace-4B) |
| `medtrace-9b` | [`lyfcan/MedTrace-9B`](https://huggingface.co/lyfcan/MedTrace-9B) |
| `medtrace-next-4b` | [`lyfcan/MedTrace-Next-4B`](https://huggingface.co/lyfcan/MedTrace-Next-4B) |
| `medtrace-next-9b` | [`lyfcan/MedTrace-Next-9B`](https://huggingface.co/lyfcan/MedTrace-Next-9B) |

### 1. Prepare the benchmarks

Run the setup helper from the repository root in the benchmark Python environment. It installs the Hugging Face CLI, clones both official implementations, and downloads the datasets. Keep the exported paths in the shell where you run evaluation.

| Benchmark | Official implementation | Data |
| --- | --- | --- |
| M3CoTBench | [GitHub](https://github.com/juntaoJianggavin/M3CoTBench) | [Hugging Face](https://huggingface.co/datasets/APRIL-AIGC/M3CoTBench) |
| MedFrameQA | [GitHub](https://github.com/haojinw0027/MedFrameQA) | [Hugging Face](https://huggingface.co/datasets/SuhaoYu1020/MedFrameQA) |

Set the local data paths before running the setup helper.

```bash
export M3COT_ROOT="$PWD/data/benchmarks/M3CoTBench"
export MEDFRAMEQA_ROOT="$PWD/data/benchmarks/MedFrameQA"
export M3COT_REPO="$PWD/external/M3CoTBench"
export MEDFRAMEQA_REPO="$PWD/external/MedFrameQA"
bash scripts/setup_server.sh
```

### 2. Serve one checkpoint

On a Linux GPU machine, use a [vLLM release with Qwen3.5 multimodal support](https://docs.vllm.ai/en/latest/models/supported_models/). Run the server in a dedicated terminal. Replace `CHECKPOINT` with the absolute directory of your downloaded Hugging Face checkpoint to serve local weights. Use the matching evaluation model key from the table as `--served-model-name`.

```bash
CHECKPOINT=lyfcan/MedTrace-9B
vllm serve "$CHECKPOINT" \
  --served-model-name medtrace-9b \
  --host 127.0.0.1 --port 8013 \
  --max-model-len 32768 --limit-mm-per-prompt '{"image": 6}' --seed 0
```

For a multi-GPU server, set `--tensor-parallel-size` to the number of GPUs to use. For a server on a different host or port, set `MEDTRACE_HF_BASE_URL` in the evaluation shell to its OpenAI-compatible URL, including `/v1`.

### 3. Run inference and score

Once vLLM reports that the server is ready, run these from the benchmark environment. Use the same model key you passed as `--served-model-name`.

```bash
python scripts/evaluate.py --model medtrace-9b --bench medframeqa
python scripts/evaluate.py --model medtrace-9b --bench m3cot
```

The published checkpoint presets disable Qwen3.5 thinking mode. MedFrameQA uses the official multi-image prompt and answer parser and needs no judge API key. M3CoTBench runs the official direct and step-by-step prompts with one request at a time. Its accuracy and step-quality scores use the judges in [`configs/judges.yaml`](configs/judges.yaml). Set `OPENAI_API_KEY` and `TOGETHER_API_KEY` in your shell before scoring, or configure equivalent endpoints and credentials there.

The entry point runs both benchmarks by default. Add `--predict-only` to save predictions for later scoring. To check inference on two items per benchmark, run `python scripts/evaluate.py --model medtrace-9b --predict-only --limit 2 --tag smoke`. Predictions go to `runs/<benchmark>/<model>/` and scores to `eval_results/<benchmark>/<model>/`. Rerunning skips completed predictions and retries failed ones. Use a new `--tag` when changing the weights under the same model key.

## Training data preparation

The training pipeline also uses the local benchmarks for perceptual deduplication. Prepare them as above before building the training data.

Set `PMCVQA_ROOT`, `OMNIMEDVQA_ROOT`, `SLAKE_ROOT`, `VQARAD_ROOT`, `PATHVQA_ROOT`, and `MSD_ROOT` to your local training sources. [The training configuration](configs/rl.yaml) lists the expected files and enabled sources.

```bash
source scripts/rl/server_env.sh
python scripts/rl/check_data.py
python scripts/rl/build_data.py --until compose
```

The builder caches its stages under `TWI_RL_DATA`. Use a separate output directory for each data recipe, or use `--redo <stage>` when changing upstream inputs. The optional knowledge stage needs a configured OpenAI-compatible text generator (`RL_API_MODEL`, `RL_API_BASE`, and `RL_API_KEY`). The training text judge can be configured separately through `RL_JUDGE_MODEL`, `RL_JUDGE_BASE`, and `RL_JUDGE_KEY_ENV`. The reward code uses deterministic matching when a text judge is unconfigured.

The difficulty filter uses a frozen base model. Start the desired number of replicas with `N=8 bash scripts/rl/launch_verifiers.sh` and set `verifier.base_urls` in your configuration to the URLs printed by the launcher. Run `python scripts/rl/build_data.py` to export training and validation data. For a data-pipeline check without inference, set `knowledge.enabled: false`, use a fresh output directory, and run with `--filter-mode none`. The exported Parquet files use shared image paths by default. For self-contained files, pass `--image-field bytes`.

## Training

Install [verl 0.9.1](https://github.com/verl-project/verl/releases/tag/v0.9.1) and a vLLM and PyTorch stack that supports the base model on your Linux GPU system. For multi-node training, install MedTrace on every node and mount the checkout and data at consistent paths. Run Ray on the cluster's private network.

```bash
source scripts/rl/server_env.sh
export TWI_RL_VARIANT=medtrace
bash scripts/rl/ray_cluster.sh head
# On each worker, export the same values and run:
# bash scripts/rl/ray_cluster.sh worker <head-ip>:6379

VARIANT=medtrace NNODES=2 GPUS=8 ROLLOUT_N=16 TOTAL_STEPS=150 \
  bash scripts/rl/train_verl.sh
```

For a short GPU integration run, set `TOTAL_STEPS=3` with your actual node and GPU counts. Pass `--cfg job` to inspect the resolved verl configuration. Logging defaults to the console. The standalone serving scripts bind to `127.0.0.1` by default and accept `VLLM_HOST` for a private cluster interface. Set `TRUST_REMOTE_CODE=1` only for a model whose custom code you intend to run.

Use `MODEL_PATH=Qwen/Qwen3.5-4B` for the 4B model or `MODEL_PATH=Qwen/Qwen3.5-9B` for the 9B model. MedTrace uses the General training data. MedTrace-Next Stage 1 uses the same reward preset (`VARIANT=medtrace`) and the CoT-enhanced training data.

For MedTrace-Next, supply the prepared continuation data through `DATA` and initialize from an exported Stage 1 checkpoint through `MODEL_PATH`. Set `VARIANT=medtrace_next` for partial credit on multi-select and short answers. The paper uses a fresh optimizer at `LR=5e-7` for `TOTAL_STEPS=70`. Choose a separate `CHECKPOINT_DIR` for this run.

## Export and evaluate a training checkpoint

Export a local actor checkpoint and serve it through vLLM.

```bash
bash scripts/rl/export_and_serve.sh /path/to/actor ckpt_hf/medtrace medtrace 8013 0
```

Evaluate the server from a second shell. For a different host or port, set `MEDTRACE_BASE_URL` and `MEDTRACE_SERVED_NAME`. The corresponding MedTrace-Next variables start with `MEDTRACE_NEXT_`.

```bash
python scripts/evaluate.py --model medtrace
```

For individual inference modes, use [`scripts/run.py`](scripts/run.py). The structured `obs_answer` mode is available for MedTrace checkpoints.

## Repository layout

- [`configs/`](configs/) contains data, model, benchmark, judge, and reward settings.
- [`twi/rl/`](twi/rl/) contains the data pipeline, response parsing, rewards, credit routing, and framework adapters.
- [`scripts/`](scripts/) contains the training, evaluation, and export entry points.

## Citation

```bibtex
@misc{lu-medtrace,
  title = {MedTrace: Step-Verifiable Data and Reinforcement Learning for Medical Image Reasoning},
  author = {Lu, Yifan and Yang, Haolin and Zou, Ziyun and Dukre, Adinath Madhavrao
            and Li, Yulong and Liu, Xiwei and Chen, Jianxu and Das, Abhijit
            and Mohamed, Youssef and Li, Huifa and Razzak, Imran},
  year = {2026},
  eprint = {2612.36561},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.36561}
}
```

## License

The MedTrace source code and its software documentation are available under the [MIT License](LICENSE). External benchmarks, datasets, and base models have their own terms. The KiTS23 images on the project site and the social-preview artwork derived from them are available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). [KiTS23 dataset](https://kits-challenge.org/kits23/)
