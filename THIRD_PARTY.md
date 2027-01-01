# Third-party software

This repository contains no third-party code. Installing it downloads these packages, each under its own licence:

| Package | Used for | Licence |
|---|---|---|
| [NumPy](https://numpy.org) | arrays | BSD 3-Clause |
| [SciPy](https://scipy.org) | assignment solver, FFT | BSD 3-Clause |
| [OpenCV](https://opencv.org) (`opencv-python-headless`) | image operations, video reading | Apache 2.0 |
| [Pillow](https://python-pillow.org) | writing the animation | MIT-CMU |

The packages also bundle components with other licences, such as FFmpeg (LGPL) in the OpenCV wheels. Their full notices are installed with them. If this project is ever shipped together with those packages, their notices must be included.
