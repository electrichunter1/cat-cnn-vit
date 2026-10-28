# Cat vision project map

[Poster PDF](</Users/maxnguyen/Desktop/Bruh Moment/docs/pdf/cat_vision_architecture_poster.pdf>) · [Poster PNG](</Users/maxnguyen/Desktop/Bruh Moment/docs/diagrams/cat_vision_architecture_poster.png>)

```mermaid
flowchart TD
    subgraph DATA["<b>DATA</b>"]
        A["Annotations + source URLs"] --> B["Cat downloads + integrity audit"]
        B --> D["Official train / validation / test splits"]
        X["Existing explicitly labeled<br/>not-cat images"] --> D
        D --> P["RGB → resize → normalize<br/>Train only: flip + color jitter"]
        P --> L["Separate DataLoaders<br/>Images + known labels"]
    end

    subgraph TRAIN["<b>TRAIN</b>"]
        M["CNN: local filters<br/>OR ViT: patch tokens + attention"] --> G["Two logits<br/>not-cat / cat"]
        G --> U["Labels + weighted cross-entropy<br/>Backpropagation → AdamW"]
        U -->|Update weights; repeat| M
    end
    L -->|Training images| M
    L -->|Training labels| U

    subgraph VALIDATE["<b>VALIDATE</b>"]
        V["Current model; no updates<br/>Measure balanced accuracy"] --> K["Select best epoch<br/>Save weights + config in best.pt"]
    end
    L -->|Validation batches| V
    M -. Current weights .-> V

    subgraph TEST["<b>TEST</b>"]
        T["Chosen checkpoint + held-out test<br/>No updates → final metrics"]
    end
    L -->|Test batches; after selection| T
    K --> T

    subgraph INFERENCE["<b>INFERENCE</b>"]
        N["New image<br/>Same evaluation transforms"] --> I["Reload model → softmax<br/>Cat / not-cat scores"]
    end
    K --> I

    E["Supporting runtime<br/>Root .venv + PyTorch<br/>CPU / Apple MPS / CUDA"] -. Model execution .-> M
```

| Stage | Inputs → action → outputs | Relevant files |
| --- | --- | --- |
| **DATA** | Annotations, URLs, existing negatives → download, verify, preserve official splits, transform → labeled batches | `data/dataset_picker.py`, `data/build_cat_sources.py`, `data/recover_cat_public_urls.py`, `data/prepare_cats.py`, `data/cat_data.py` |
| **TRAIN** | Training batches → CNN or ViT forward pass, loss, backpropagation, AdamW → updated weights and logs | `training/train.py`, `models/cat_CNN.py`, `models/cat_ViT.py`, `runs/` |
| **VALIDATE** | Validation batches + current weights → evaluate without updates → best checkpoint by balanced accuracy | `training/train.py`, `runs/.../best.pt` |
| **TEST** | Chosen checkpoint + test batches → separate evaluation without updates → final performance metrics | `evaluation/evaluate.py --split test` |
| **INFERENCE** | Saved checkpoint + new image → shared transforms, model, softmax → predicted class and scores | `inference/predict.py`, `data/cat_data.py` |

Only **TRAIN** changes weights. CNN filters learn local patterns; ViT attention connects patches across an image. Both start from scratch and output the same two logits. All model stages use the project runtime; validation, test, and inference disable training behavior. Softmax scores are not calibrated confidence estimates.

This maps the implemented pipeline; full training has not run. Download coverage and missing images remain separately recorded in `data/assets/dataset_status.json`.
