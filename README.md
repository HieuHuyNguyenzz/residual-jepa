# Unified JEPA Vision Benchmark (ViT Track & Sparse ResNet Track)

Codebase Pure PyTorch tổ chức thành **2 Track so sánh công bằng độc lập** (ViT so ViT, ResNet so ResNet) để kiểm chứng kiến trúc đề xuất **Res-JEPA (Progressive Context Expansion + Deep Supervision)** là độc lập với backbone (*backbone-agnostic*) trên cùng dataset, seed, thiết bị (CUDA / Apple Silicon MPS / CPU + DDP) và cùng giao thức đánh giá (**Online Probe**, **k-NN**, **Offline Linear Probing**).

## Track 1: Masked ViT JEPA (`--track vit`, 7 phương pháp)

| Method (`--method`) | Paper / Nguồn | Đặc trưng thuật toán |
| :--- | :--- | :--- |
| **`res_jepa`** *(Đề xuất)* | **JEPA + ResNet** (Progressive Context Expansion) | Mở rộng vòng đồng tâm $1 \to 9 \to 25 \to 49$, Residual Fusion, `[CLS]` token + Deep Supervision (`Pred_k`) |
| **`ijepa`** | Assran et al., CVPR 2023 | Baseline gốc: Multi-block masking + EMA Target + Smooth L1 |
| **`pijepa`** | Gogos et al., PRL 2026 | I-JEPA + **PKT** (Cosine KDE + KL-divergence) |
| **`cjepa`** | Mo & Tong, NeurIPS 2024 | I-JEPA + **VICReg** (Variance + Covariance regularization) |
| **`sjepa`** | Giakoumoglou et al., 2026 | I-JEPA + **biến tiềm ẩn ngẫu nhiên $z$** (Posterior / Prior + KL) |
| **`iwm`** | Garrido, LeCun et al., 2024 | **Image World Models** — Predictor có *action conditioning* theo biến đổi ảnh |
| **`djepa`** | Chen et al., 2024 | **Denoising JEPA** — Flow-Matching denoising MLP head trên token liên tục |

## Track 2: Sparse ResNet JEPA (`--track resnet`, 4 phương pháp)

| Method (`--method`) | Paper / Nguồn | Đặc trưng thuật toán |
| :--- | :--- | :--- |
| **`cnn_res_jepa`** *(Đề xuất)* | **JEPA + ResNet** (trên Sparse ResNet thuần) | Mở rộng vòng đồng tâm $1 \to 9 \to 25 \to 49$ qua 4 stage `layer1..layer4` + Residual Fusion + Deep Supervision |
| **`cnn_ijepa`** | Kalapos & Gyires-Tóth, ICMLA 2024 | Sparse ResNet + Multi-block/Random masking + Depthwise Separable Conv Predictor + EMA |
| **`cnn_pijepa`** | Gogos et al., PRL 2026 (Bảng 2) | `cnn_ijepa` + **PKT** (Cosine KDE + KL-divergence) |
| **`cnn_cjepa`** | Mo & Tong, NeurIPS 2024 (bản ResNet) | `cnn_ijepa` + **VICReg** (Variance + Covariance regularization) |

* **Quy chuẩn công bằng chung cho cả 2 Track:**
  * Lưới đặc trưng tự động đạt $\ge 12 \times 12$ trên mọi dataset (`CIFAR-10/100`: `48px → 12×12`; `STL-10`: `96px → 12×12`; `ImageNette`: `128px → 16×16` hoặc `224px → 14×14`), bảo đảm vòng tối đa `7×7 = 49` chỉ chiếm `19%–34%` ảnh.
  * Predictor tự co giãn theo backbone (`predictor_embed_dim: "auto"`), đổi thoải mái `--backbone vit_tiny/small/base/large` (Track ViT) hoặc `--backbone resnet18/34/50` (Track ResNet).
  * Các baseline giữ đúng nguyên bản paper (`num_register_tokens: 0`); chỉ riêng `res_jepa` bật `[CLS]` token (`num_register_tokens: 1`).

## Cách chạy nhanh

```bash
source .venv/bin/activate

# Track 1: So sánh công bằng 7 phương pháp trên ViT (Tiny / Small / Base)
python compare.py --track vit --backbone vit_tiny --dataset cifar10 --epochs 50 --batch-size 128 --seed 42
python compare.py --track vit --backbone vit_small --dataset imagenette --epochs 100 --batch-size 128 --seed 42

# Track 2: So sánh công bằng 4 phương pháp trên Sparse ResNet (ResNet-18 / 34 / 50)
python compare.py --track resnet --backbone resnet18 --dataset cifar10 --epochs 50 --batch-size 128 --seed 42
python compare.py --track resnet --backbone resnet50 --dataset imagenette --epochs 100 --batch-size 128 --seed 42

# Chạy riêng 1 phương pháp hoặc đánh giá Transfer Learning
python train.py --method cnn_res_jepa --backbone resnet18 --dataset cifar10 --epochs 50
python eval.py --checkpoint runs/compare_resnet_cifar10_resnet18_ep50_s42/cnn_res_jepa/last.pt --dataset stl10
```
