# Fine-tuning Llama 2 with a Guanaco dataset

A single-notebook experiment that fine-tunes the 7B Llama 2 chat model with QLoRA and supervised fine-tuning (SFT), then runs a text-generation example. It is aimed at developers learning a notebook-based Hugging Face fine-tuning workflow.

> **Status:** Research/demo notebook, not a packaged application. The checked-in notebook contains outputs from a run (including a one-epoch training summary and generated text), but this README does not claim that the run was independently reproduced. Despite the repository description, the notebook currently loads the public `mlabonne/guanaco-llama2-1k` dataset; it does not load a custom dataset from this repository.

## Quick start

The only project file is [`fine_tunning_Llama2.ipynb`](fine_tunning_Llama2.ipynb). The repository has no Python module, dependency lockfile, setup script, tests, or CI workflow.

### Recommended: Google Colab with a GPU

The notebook metadata specifies a Python 3 kernel and GPU accelerator (with a T4 listed in Colab metadata). Use a Colab runtime with GPU enabled and internet access; the metadata is not a guarantee that a GPU is available to every user.

1. Open the notebook in Colab (or clone/download the repository and upload the notebook).
2. Select a GPU runtime.
3. Run the cells from top to bottom. The first cells install the dependencies:

   ```python
   !pip install -q accelerate peft transformers trl
   !pip install -U bitsandbytes --no-cache-dir
   ```

4. If Hugging Face requests authentication, configure an access token in the notebook platform's secret store and authenticate using that platform's recommended method. **Do not paste tokens into notebook cells or commit them.** Llama 2 access may require accepting the model terms and an approved Hugging Face account.
5. The notebook downloads the model and dataset, trains, saves the adapter under `./Llama-2-7b-chat-finetune`, and prints generated text. Check the training cell's `TrainOutput` and the final text-generation cell for a first-run result.

### Local Jupyter

Use a Python 3 environment with Jupyter installed, a compatible PyTorch/CUDA setup, GPU memory sufficient for the configured workload, and network access to Hugging Face. From the repository root, launch Jupyter using your environment's command, for example:

```bash
jupyter lab
```

Then open `fine_tunning_Llama2.ipynb` and run the cells in order. The notebook itself installs its ML packages, but no versions are pinned. Its code was authored for a Colab GPU workflow, so local compatibility is not guaranteed. The model and dataset must be downloaded on first use; offline training from this checkout alone is not supported.

## What the notebook does

The workflow is implemented in one notebook rather than separate application layers:

```mermaid
flowchart TD
    A[Install Python ML dependencies] --> B[Load Guanaco train split from Hugging Face]
    B --> C[Load Llama 2 7B in 4-bit]
    C --> D[Configure LoRA adapter and tokenizer]
    D --> E[Tokenize and truncate training text]
    E --> F[SFTTrainer trains for one epoch]
    F --> G[Save adapter to ./Llama-2-7b-chat-finetune]
    G --> H[Run text-generation pipeline example]
```

### 1. Dependencies, model, and data

The notebook installs `accelerate`, `peft`, `transformers`, `trl`, and `bitsandbytes`, then imports PyTorch, Hugging Face `datasets`, Transformers, PEFT, and TRL. It fetches:

- Base model: `NousResearch/Llama-2-7b-chat-hf`
- Dataset: `mlabonne/guanaco-llama2-1k`, `train` split

The notebook's saved output shows a 1,000-example training split. Dataset content is not included in this repository. Hugging Face access, network connectivity, available storage, and a compatible accelerator are runtime dependencies; package installation alone does not provide model access.

### 2. QLoRA and SFT training

The notebook loads the base model with `BitsAndBytesConfig` in 4-bit mode using NF4 quantization, nested/double quantization, and bfloat16 compute. It configures a LoRA adapter with rank (`r`) 16, alpha 16, and dropout 0.05 for causal language modeling. The tokenizer uses the end-of-sequence token for padding and right padding.

The dataset text is passed to `SFTTrainer` with a maximum sequence length of 512 and packing disabled. Training is configured for one epoch, per-device batch size 1, gradient accumulation 8, gradient checkpointing, learning rate `2e-4`, cosine scheduling, 3% warmup, weight decay `0.001`, max gradient norm `0.3`, and the 8-bit paged AdamW optimizer. These values are experimental settings from the notebook, not recommended defaults for arbitrary datasets or hardware.

The saved output reports 125 training steps and a final training loss of about `1.4254` for that run. This is training telemetry, not a held-out evaluation or evidence of generalization. No validation split or evaluation metric is configured.

### 3. Save and generate

After `trainer.train()`, the notebook calls `trainer.model.save_pretrained(new_model)` with `new_model` set to `Llama-2-7b-chat-finetune`. It then creates a Transformers text-generation pipeline and runs a synthetic prompt asking for Taylor Swift-style song lyrics. Generated text is printed; it is not written to a tracked output file.

The final generation cell uses the in-memory `model` variable rather than explicitly reloading the saved adapter from `new_model`. Because the notebook does not separately demonstrate loading the saved artifact in a fresh process, verify adapter loading and inference behavior before relying on the output as a standalone deployment workflow.

## Repository layout

```text
.
├── README.md
└── fine_tunning_Llama2.ipynb   # Colab/Jupyter setup, data loading, training, save, and demo generation
```

There are no application routes, persistent database, user accounts, API, CLI, or separate inference service. The notebook is both the entry point and the complete implementation. Its outputs are notebook execution records; the fetched model and dataset are remote, not project data.

## Configuration and external access

| Setting / integration | Where it is set | Requirement and behavior |
| --- | --- | --- |
| Hugging Face model ID | Notebook variable `model_name` | Required to load the base model. The notebook fetches weights/config from Hugging Face. Account approval/terms may be required for Llama 2. |
| Hugging Face dataset ID | Notebook variable `dataset_name` | Required to load the Guanaco train split. Dataset is downloaded at runtime. |
| Hugging Face token | Not configured as a project environment variable | No token value is committed. A token may be needed for gated model access or rate limits; authenticate securely through the runtime. |
| GPU / CUDA | Colab metadata says GPU; model configuration uses 4-bit quantization and bfloat16 compute | A compatible GPU/runtime is expected for the notebook's configured run. CPU-only execution and alternate accelerator support are not established by this repository. |
| Output directory | `./results` for training arguments; adapter saved to `./Llama-2-7b-chat-finetune` | These are notebook-relative paths in the current working directory. Outputs are local to the runtime unless explicitly copied elsewhere. |
| Package versions | Inline `pip install` cells | Not pinned or locked. Dependency resolution may change over time and may produce compatibility issues. |

There are no project-defined environment variables or configuration files. Avoid storing credentials in notebook source or outputs; clear sensitive outputs before sharing notebook copies.

## Development and verification

- **Run:** open `fine_tunning_Llama2.ipynb` in Jupyter or Colab and execute top to bottom.
- **Tests/lint/build:** none are present in the repository; no test command is defined.
- **Source review:** inspect the notebook's code cells for model/dataset IDs, quantization and training settings, and output locations before starting an expensive run.
- **Safe experiment:** change output directories if you want to keep a run separate, and use only data you are permitted to upload or send to an external model/data host.

The checked-in notebook has saved outputs showing package setup, dataset loading, model download, training, adapter saving, and text generation. These outputs document a past notebook execution only. This README update did not install the ML stack or repeat model training, which would require external downloads and GPU resources.

## Known limitations and gaps

- **Dataset mismatch:** the project description says “custom dataset,” but the notebook fetches the public Guanaco 1k dataset. No custom data file or dataset-preparation step is tracked.
- **No reproducible environment:** dependencies are unpinned; no `requirements.txt`, environment file, or lockfile is included.
- **External prerequisites:** model/data download and first-time package setup require network access. The 7B model is large, and the notebook's GPU-oriented setup is not verified for CPU or other hardware.
- **No evaluation:** the notebook reports training loss but does not define a held-out validation/evaluation workflow, compare against the base model, or assess quality/safety.
- **Artifact handling:** the trained adapter is saved in the notebook runtime's local directory. The repository does not include that trained artifact, an upload/export procedure, or a tested standalone inference script.
- **Inference handoff needs verification:** the generation example does not explicitly reload the saved adapter in a clean runtime, so it is not proof that the saved adapter can be deployed independently.
- **Notebook maintenance:** training, installation, and demo inference are interleaved in one notebook, with no automated tests or CI.

Potential future improvements (not implemented) include documenting the actual custom dataset schema and preparation, pinning a tested dependency set, adding held-out evaluation, and providing a separate inference example that reloads the saved adapter.

## License and contributions

No license or contribution guidelines are present in the repository. Check with the repository owner before redistributing this code, model artifacts, or data.
