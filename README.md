# AI 100 Final Project: GenAI as a Cognitive Partner

**Author:** Faisal Almutlaq
**Course:** AI 100, Spring 2026
**Submission:** I worked alone

This repository contains my final project for AI 100. I reused my midterm
Fashion-MNIST CNN classifier and intentionally introduced 10 bugs into it.
For each bug I wrote a self-reflection, asked Claude to evaluate it under the
Socratic prompt from the assignment, and then debugged the system back to a
working state.

## Repository contents

| File | What's in it |
|------|--------------|
| `fashion_mnist_cnn.py` | The original working CNN system (baseline from midterm). |
| `buggy_versions/bug01_*.py` ... `bug10_*.py` | One file per bug case showing the original line and the modification. |
| `AI100_Final_Project_Cases.xlsx` | The 10 cases in the assignment's required table format. |
| `AI100_Final_Project_Report.pdf` | The 2-section reflection report (GenAI lessons + AI system lessons). |

## The 10 bugs at a glance

| # | What I changed | What broke |
|---|----------------|------------|
| 1 | `CrossEntropyLoss` → `MSELoss` | Shape mismatch between predictions and labels |
| 2 | Removed `x.view(...)` flatten | `Linear` got a 4D input |
| 3 | Removed `optimizer.zero_grad()` | Gradients accumulated across batches, accuracy collapsed |
| 4 | Added `F.softmax` before `CrossEntropyLoss` | Vanishing gradients, model barely learned |
| 5 | `labels.long()` → `labels.float()` | CE rejected float targets |
| 6 | `Linear(128, 10)` → `Linear(128, 9)` | CUDA assert when label 9 appeared |
| 7 | Removed `model.eval()` | Dropout active at test time, noisy accuracy |
| 8 | `lr=0.001` → `lr=1.0` | Loss went `nan` after a few batches |
| 9 | `Normalize((0.5,), (0.5,))` → `Normalize((0.5,), (0.0,))` | Division by zero, `nan` from batch one |
| 10 | `total_loss += loss.item()` → `total_loss += loss` | Autograd graph kept alive, GPU OOM |

## How to reproduce

```bash
pip install torch torchvision
python fashion_mnist_cnn.py
```

To reproduce a specific bug case, open the matching file in `buggy_versions/`
and apply the indicated modification to `fashion_mnist_cnn.py`, then rerun.
