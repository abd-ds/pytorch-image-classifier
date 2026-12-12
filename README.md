# PyTorch Image Classifier 🖼️

> 🚧 **Work in progress.** Being built step by step. See the roadmap below.

Train, evaluate and run an image classifier with **PyTorch** using **transfer learning** (e.g. ResNet / EfficientNet).

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

## 🎯 Goal

A clean, reproducible deep learning project: data pipeline → fine-tuning a pretrained model → evaluation → inference script.

## 🗂️ Planned structure

```
pytorch-image-classifier/
├── configs/             # training hyperparameters (YAML)
├── src/
│   ├── data.py          # datasets, transforms, dataloaders
│   ├── model.py         # pretrained backbone + new head
│   ├── train.py         # training loop with checkpoints
│   ├── evaluate.py      # accuracy, F1, confusion matrix
│   └── predict.py       # run the model on new images
├── notebooks/           # exploration and results
├── requirements.txt
└── README.md
```

## 🛣️ Roadmap

- [ ] Pick a dataset (e.g. CIFAR-10 or a Kaggle dataset) and build dataloaders with augmentation
- [ ] Fine-tune a pretrained ResNet-18 as a baseline
- [ ] Training loop with checkpoints, early stopping and LR scheduling
- [ ] Evaluation: accuracy, per-class F1, confusion matrix
- [ ] Experiment tracking (TensorBoard or MLflow)
- [ ] `predict.py` for single-image inference
- [ ] Export to ONNX / TorchScript
- [ ] Results table and sample predictions in this README

## 📊 Results

_Coming soon._

## 📄 License

MIT
