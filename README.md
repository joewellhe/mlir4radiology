# SeMLI-RAG: Semantics-Guided Multimodal Late Interaction for Retrieval-Augmented Radiology Report Generation

Official code for the EMNLP 2026 paper [*SeMLI-RAG*](https://aclanthology.org/2026.emnlp-main.2379/). SeMLI-RAG retrieves similar cases with a semantics-guided late-interaction retriever and conditions an LLM-based report generator on them.

![framework](images/framework.png)

## Training stages

1. **Backbone.** A Swin-Base image encoder aligned to a frozen Llama-2-7B for report generation (R2GenGPT).
2. **Retriever.** The SeMLI retriever, distilled from a frozen CXR-BERT teacher with weighted late interaction. It builds the retrieval index of the training set.
3. **RAG.** The image-adaptive RAG module, trained on retrieved reports. At test time, post-hoc validation chooses between the outputs with and without RAG.

The LLM and CXR-BERT stay frozen in all stages; the image encoder is frozen in stages 2 and 3.

## Setup

```bash
pip install -r requirements.txt
```

Put the datasets under `./data` (or set `DATA_ROOT`):

```
data/
├── iu_xray/      annotation.json, images/
├── mimic-cxr/    mimic_annotation_all.json, files/
└── rocov2/
```

- IU X-Ray and MIMIC-CXR annotations follow [R2GenGPT](https://github.com/wang-zhanyu/R2GenGPT). MIMIC-CXR images come from [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.0.0/).
- **MIMIC-CXR backbone:** we do not train it. We use the pretrained deep-alignment checkpoint released by [R2GenGPT](https://github.com/wang-zhanyu/R2GenGPT). Place it at `save/mimic_cxr/semli/checkpoints/deep_checkpoint_step42310.pth`, then start from step 2.

## Scripts

Scripts are in `scripts_iuxray/`, `scripts_mimic/` and `scripts_roco/`. They are Slurm jobs; submit them from the repository root, in this order:

| Step | Script | Function |
|---|---|---|
| 0 | `0_make_roro_annotation.sh` | ROCOv2 only: build `annotation.json` |
| 1 | `1_semli_backbone_train.sh` | Train the backbone (skipped for MIMIC-CXR) |
| 2 | `2_semli_backbone_test.sh` | Test the backbone |
| 3 | `3_semli_retriever_train.sh` (`..._roco.sh` for ROCOv2) | Train the SeMLI retriever |
| 4_1 | `4_1_semli_index_build.sh` | Build the retrieval index |
| 4_2 | `4_2_semli_index_test.sh` | Retrieve for one test case in `test_case/` |
| 4_3 | `4_3_semli_index_similar_data_create.sh` | Retrieve similar cases for the train/val and test splits |
| 5 | `5_semli_rag_train.sh` | Fine-tune with retrieved reports (RAG) |
| 6 | `6_semli_rag_test.sh` | Test the RAG model |
| 7 | `7_semli_late_validation.sh` | Post-hoc validation: choose between the backbone and RAG outputs |

Checkpoints and results are written to `save/<dataset>/semli/`.

## Evaluation

The scripts report BLEU, METEOR, ROUGE-L and CIDEr. Other metrics are computed separately:

- **BERTScore, BLEURT and MedCAT (Concept F1):** see [clef-caption-evaluation-2026](https://github.com/taubsity/clef-caption-evaluation-2026).
- **Clinical efficacy (MIMIC-CXR only):** label the generated and reference reports with the official [CheXbert](https://github.com/stanfordmlgroup/CheXbert) labeler (14 observations), then compute Micro-F1 and Macro-F1 between the two label sets.

## Citation

```bibtex
@inproceedings{he-etal-2026-semli,
    title = "{S}e{MLI}-{RAG}: Semantics-Guided Multimodal Late Interaction for Retrieval-Augmented Radiology Report Generation",
    author = {He, Jiawei  and
      Feng, Weibo  and
      Ferdowsi, Sohrab  and
      Yazdani, Anthony  and
      Zhang, Boya  and
      {\c{C}}inar-Kora{\c{s}}, Osman Alperen  and
      Khattab, Sameh  and
      Corbeil, Jean-Philippe  and
      M{\"u}ller, Henning  and
      Teodoro, Douglas},
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.2379/",
    doi = "10.18653/2026.emnlp-main.2379",
    pages = "54040--54055",
    ISBN = "979-8-89176-459-0"
}
```

## Acknowledgement

This code builds on [R2GenGPT](https://github.com/wang-zhanyu/R2GenGPT) and uses [Llama 2](https://github.com/facebookresearch/llama), [Swin Transformer](https://huggingface.co/microsoft/swin-base-patch4-window7-224) and [CXR-BERT](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized).

## License

BSD 3-Clause License, see [LICENSE](LICENSE).
