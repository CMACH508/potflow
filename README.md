# POTFlow for Therapeutic Peptide Design

This repository provides an implementation and documentation project based on the paper **“Generative design and validation of therapeutic peptides for glioblastoma based on a potential target ATP5A”**.

The paper proposes **POTFlow**, a lead-conditioned generative framework for therapeutic peptide optimization. The main application in the study is peptide design for **glioblastoma (GBM)**, using **ATP5A** as a potential therapeutic target.

## Overview

POTFlow is designed to optimize peptides around a known lead sequence, rather than generating peptides completely from scratch. The method uses structural information from the lead peptide to guide generation toward more relevant candidate peptides.

The paper combines:

* lead-conditioned peptide generation
* structure-aware flow matching
* secondary-structure-based priors
* optimal transport-based refinement
* computational screening
* experimental validation

![POTFlow pipeline](assets/pipeline.png)

*Figure 1. Overview of the POTFlow framework for lead-conditioned therapeutic peptide optimization.*

## Method

POTFlow stands for:

**Prior and Optimal Transport-based Flow-matching**

At a high level, the framework works as follows:

1. Start from a target protein and a known lead peptide.
2. Use the lead peptide as prior information.
3. Generate optimized peptide candidates with a flow-matching model.
4. Refine generation using optimal transport.
5. Rank and filter candidates computationally.
6. Validate selected peptides experimentally.

## Installation

Clone the repository:

```bash id="7zdb58"
git clone https://github.com/CMACH508/potflow.git
cd potflow
```

## Training

A training command may look like:

```bash id="zjau9v"
python train.py --config configs/learn_angle.yaml
```

## Generation

A peptide generation command may look like:

```bash id="2g5lve"
python models_con/inference.py --config configs/learn_angle.yaml
```

## Citation

If you use this repository or build on POTFlow, please cite the original paper:

```bibtex id="p8zuyr"
@article{qian2026potflow,
  title   = {Generative design and validation of therapeutic peptides for glioblastoma based on a potential target ATP5A},
  author  = {Qian, Hao and You, Pu and Zeng, Lin and Zhou, Jingyuan and Huang, Dengdeng and Li, Kaicheng and Tu, Shikui and Xu, Lei},
  journal = {Briefings in Bioinformatics},
  year    = {2026},
  doi     = {10.1093/bib/bbag188}
}
```

