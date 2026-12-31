# VISTA-VLM V8.2 Research Roadmap

Completed locally on RTX 2050 (4 GB VRAM): canonical shared benchmark, fast GEMM memory search, per-category 4k `[4,8,12]` memory guide for `VISTA-Full`, tiny-defect Guided Filter + Stride-7 + Adaptive ROI 2.0 + Hysteresis, and pretrained Track D `VISTA-Edge` STFPM.

Remaining cloud/external priorities (require authorized user sessions or manual dataset licenses):
1. Full 6,701-image VisA training sweep on Colab G4 (RTX PRO 6000 Blackwell) or Kaggle T4x2.
2. Blind external evaluation on MVTec AD / BTAD / MPDD under non-commercial research licenses.
3. >=299 zero-fail defect samples per category for formal `<1%` Clopper-Pearson certification.
