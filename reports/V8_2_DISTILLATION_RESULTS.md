# VISTA-VLM V8.2 Track D (`VISTA-Edge`) Pretrained Compact Student Results

| Model | Backbone | License | Img AUROC | Pix AUROC | AUPRO | IoU | Dice |
|---|---|---|---:|---:|---:|---:|---:|
| `V8.1 VISTATinyStudent` | Scratch CNN (176K) | Internal | 0.5156 | 0.7256 | 0.5256 | 0.0100 | 0.0198 |
| `V8.2 stfpm_mobilenet_v3_small_256` | `mobilenet_v3_small` | BSD-3-Clause (torchvision official ImageNet-1K) | 0.6467 | 0.9387 | 0.7437 | 0.0401 | 0.0754 |
| `V8.2 stfpm_resnet18_256` | `resnet18` | BSD-3-Clause (torchvision official ImageNet-1K) | 0.6517 | 0.9512 | 0.7734 | 0.0440 | 0.0787 |

![VISTA-Edge vs V8.1 Student](../experiments/v8_2/figures/v8_2_vista_edge_vs_v8_1_student.png)
