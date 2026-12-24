# PyTorch Image Classifier 🖼️

Train, evaluate and run an image classifier with **PyTorch** using **transfer learning** (ResNet-18 on CIFAR-10).

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

## 🎯 Goal

A clean, reproducible deep learning project: data pipeline → fine-tuning a pretrained model → evaluation → inference script.

## 🗂️ Structure

```
pytorch-image-classifier/
├── configs/             # training hyperparameters (YAML)
├── src/
│   ├── data.py          # datasets, transforms, dataloaders
│   ├── model.py         # pretrained backbone + new head
│   ├── train.py         # training loop with checkpoints
│   ├── evaluate.py      # accuracy, F1, confusion matrix
│   ├── predict.py       # run the model on new images
│   └── export.py        # ONNX export with an output check
├── tests/               # pipeline tests with pytest
├── requirements.txt
└── README.md
```

## 🛣️ Roadmap

- [x] Pick a dataset (CIFAR-10) and build dataloaders with augmentation
- [x] Fine-tune a pretrained ResNet-18 as a baseline
- [x] Training loop with checkpoints, early stopping and LR scheduling
- [x] Evaluation: accuracy, per-class F1, confusion matrix
- [x] Experiment tracking (TensorBoard)
- [x] `predict.py` for single-image inference
- [x] Export to ONNX
- [x] Results table in this README

## ⚡ Quick start

```bash
pip install -r requirements.txt
python -m src.train            # downloads CIFAR-10 and saves checkpoints/best.pt
python -m src.evaluate         # writes the test metrics and plots to reports/
python -m src.predict photo.jpg
python -m src.export           # writes checkpoints/model.onnx
tensorboard --logdir runs      # view the training curves
```

Training uses a GPU if there is one. The run below took about 25 minutes on a 2-core CPU.

## 📊 Results

**93.8% accuracy** on the 10,000 CIFAR-10 test images after 4 epochs. Images are upscaled to 96x96, and only `layer3`, `layer4` and the new head are trained. The checkpoint was chosen by validation accuracy, not test accuracy.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| airplane | 0.944 | 0.953 | 0.949 |
| automobile | 0.957 | 0.974 | 0.965 |
| bird | 0.945 | 0.924 | 0.934 |
| cat | 0.874 | 0.855 | 0.865 |
| deer | 0.932 | 0.943 | 0.937 |
| dog | 0.890 | 0.890 | 0.890 |
| frog | 0.946 | 0.974 | 0.960 |
| horse | 0.965 | 0.945 | 0.955 |
| ship | 0.963 | 0.970 | 0.967 |
| truck | 0.962 | 0.951 | 0.956 |

Cats and dogs are the hardest classes: of 1,000 test images each, 79 cats were labelled as dogs and 74 dogs as cats.

## 📄 License

MIT
