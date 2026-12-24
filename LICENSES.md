# Third-Party Licenses and Attribution

This project uses the following code, model weights and dependencies. None of them are included in this repository.

## Robust Video Matting (RVM)
- **Repository**: [PeterL1n/RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting)
- **Paper**: *Robust High-Resolution Video Matting with Temporal Guidance*, WACV 2022
- **Authors**: Shanchuan Lin, Linjie Yang, Imran Saleemi, Soumyadip Sengupta
- **License**: [GNU General Public License v3.0](https://github.com/PeterL1n/RobustVideoMatting/blob/master/LICENSE)
- **Used for**: model code and weights, imported by every script; metric code, used by the evaluation scripts

## Segment Anything Model 2 (SAM 2)
- **Repository**: [facebookresearch/sam2](https://github.com/facebookresearch/sam2)
- **Authors**: Meta AI (FAIR)
- **License**: [Apache License 2.0](https://github.com/facebookresearch/sam2/blob/main/LICENSE)
- **Used for**: the optional baseline in `src/benchmark_sam2.py`

## Dependencies
- **PyTorch**, **Torchvision**, **NumPy**: BSD-style licenses
- **OpenCV (opencv-python)**, **Kornia**: Apache License 2.0
- **XlsxWriter**: BSD 2-Clause license
