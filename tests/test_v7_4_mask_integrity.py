import numpy as np
import pytest
import torch
from PIL import Image

from vista_vlm.data.transforms import VISTATransform, canonicalize_binary_mask


def test_pil_instance_id_masks_including_high_ids():
    arr = np.zeros((100, 100), dtype=np.uint8)
    arr[10:20, 10:20] = 1
    arr[30:40, 30:40] = 2
    arr[50:60, 50:60] = 150
    arr[70:80, 70:80] = 255
    mask = Image.fromarray(arr, mode="L")

    tf = VISTATransform(image_size=100)
    img = Image.fromarray(np.full((100, 100, 3), 120, dtype=np.uint8))
    _, m_t = tf(img, mask)
    assert set(torch.unique(m_t).tolist()) == {0.0, 1.0}
    assert int(m_t.sum().item()) == 400


def test_numpy_and_tensor_mask_formats():
    tf = VISTATransform(image_size=64)
    img = np.full((64, 64, 3), 80, dtype=np.uint8)

    # bool numpy mask
    m_bool = np.zeros((64, 64), dtype=bool)
    m_bool[5:10, 5:10] = True
    _, t_bool = tf(img, m_bool)
    assert int(t_bool.sum().item()) == 25

    # int32 instance-ID tensor
    m_int = torch.zeros((64, 64), dtype=torch.int32)
    m_int[20:25, 20:25] = 7
    _, t_int = tf(img, m_int)
    assert int(t_int.sum().item()) == 25

    # float [0, 1] mask
    m_flt = np.zeros((64, 64), dtype=np.float32)
    m_flt[30:35, 30:35] = 0.75
    m_flt[40:45, 40:45] = 0.1
    _, t_flt = tf(img, m_flt)
    assert int(t_flt.sum().item()) == 25


def test_all_zero_and_single_pixel_and_thin_line():
    tf = VISTATransform(image_size=128)
    img = Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8))

    # All-zero normal mask
    _, t_zero = tf(img, Image.fromarray(np.zeros((128, 128), dtype=np.uint8)))
    assert float(t_zero.sum().item()) == 0.0

    # Single-pixel defect
    m_sp = np.zeros((128, 128), dtype=np.uint8)
    m_sp[64, 64] = 1
    _, t_sp = tf(img, Image.fromarray(m_sp))
    assert float(t_sp.sum().item()) == 1.0

    # Thin horizontal line
    m_line = np.zeros((128, 128), dtype=np.uint8)
    m_line[32, 10:110] = 3
    _, t_line = tf(img, Image.fromarray(m_line))
    assert float(t_line.sum().item()) == 100.0


def test_ambiguous_fractional_float_mask_rejected():
    m_bad = np.array([[0.0, 1.5], [0.2, 2.3]], dtype=np.float32)
    with pytest.raises(ValueError, match="Ambiguous non-integer float mask"):
        canonicalize_binary_mask(m_bad, strict_multiclass_float=True)


def test_16bit_pil_mask_preserved():
    arr16 = np.zeros((64, 64), dtype=np.uint16)
    arr16[10:20, 10:20] = 500
    pil16 = Image.fromarray(arr16)
    canon = canonicalize_binary_mask(pil16)
    assert int((np.array(canon) > 0).sum()) == 100
