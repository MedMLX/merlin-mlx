# Third-party notices

The Merlin image encoder and CT preparation follow the [Stanford MIMI
implementation](https://github.com/StanfordMIMI/Merlin/tree/e1552df771367aa2589ec7dcfd3151dc91f8ce74).
The translated code retains the Stanford MIMI Lab [MIT license](UPSTREAM_LICENSE).
The original source credits inflated_convnets_pytorch. The new MLX implementation
and package code use the [Apache License 2.0](LICENSE).

The [original checkpoints](https://huggingface.co/stanfordmimi/Merlin/tree/66dd07585de79e4d8d70d67806da88f3ccaa5a0c),
image-text and five-year disease prediction, retain their publisher’s MIT terms.
The package downloads each converted image backbone and its classifier on first
use. `phenotypes.csv` is Stanford's phecode table from the same implementation,
unchanged, under the same MIT license.

The report encoder translates Hugging Face Transformers' Longformer self-attention
and RoBERTa layers ([Apache License 2.0](https://github.com/huggingface/transformers/blob/v4.57.6/LICENSE)).
The text bundle's `tokenizer.json` is the byte-level BPE tokenizer of
[allenai/longformer-base-4096](https://huggingface.co/allenai/longformer-base-4096/tree/301e6a42cb0d9976a6d6a26a079fef81c18aa895),
unchanged, under the Apache License 2.0. Its vocabulary and merges equal those of
yikuan8/Clinical-Longformer, the tokenizer Merlin loads.

The report generator translates Hugging Face Transformers' LLaMA decoder and its
repetition penalty (Apache License 2.0). The report-generation checkpoint holds
[StanfordAIMI/RadLLaMA-7b](https://huggingface.co/StanfordAIMI/RadLLaMA-7b/tree/bf6783d7d4a845159ebb6c2cccca0001cd1336cb)
with Stanford's LoRA fine-tuning. RadLLaMA derives from Llama 2, so the converted
decoder and its `tokenizer.json`, converted from RadLLaMA's `tokenizer.model`,
follow the [Llama 2 Community License](https://ai.meta.com/llama/license/).
Llama 2 is licensed under the LLAMA 2 Community License, Copyright © Meta
Platforms, Inc. All Rights Reserved.

The documentation shows coronal projections of CT s1366 and derived Merlin
features from Jakob Wasserthal’s [TotalSegmentator v2.0.1 subset](https://doi.org/10.5281/zenodo.10047263),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
