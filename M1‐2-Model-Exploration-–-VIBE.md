# Installations and Compatability
VIBE has been implemented and tested on **Ubuntu 18.04 with python >= 3.7**. It supports both GPU and CPU inference. If you don't have a suitable device, try running our **Colab demo**.  
Possibly compatibility issues. 

### Under Windows and Colab (two separate descriptions)
[Link to description and installation](https://github.com/mkocabas/VIBE?tab=readme-ov-file#windows-installation-tutorial)

## Usability
In general seems to give a more detailed entire body registration. In comparison to MediaPipe Pose however I'm not sure if it registers marker which would be interesting in our case to estimate any problems in the body movement and to determine the points of importance.
Here, we get a full 3D body surface indication, but no registration points. It might be better to determine the registration points (body markers) for more accurate anaylsis of motion. Even if the surface analysis seems quite accurate one needs to extract the body landmarks afterwards for further analysis. 

## Features
Video Inference for Body Pose and Shape Estimation (VIBE) is a video pose and shape estimation method. It predicts the parameters of SMPL body model for each frame of an input video. Pleaser refer to our [arXiv report](https://arxiv.org/abs/1912.05656) for further details.

This implementation:

has the demo and training code for VIBE implemented purely in PyTorch,
can work on arbitrary videos with multiple people,
supports both CPU and GPU inference (though GPU is way faster),
is fast, up-to 30 FPS on a RTX2080Ti (see [this table](https://github.com/mkocabas/VIBE/blob/master/doc/demo.md#runtime-performance)),
achieves SOTA results on 3DPW and MPI-INF-3DHP datasets,
includes Temporal SMPLify implementation.
includes the training code and detailed instruction on how to train it from scratch.
can create an FBX/glTF output to be used with major graphics softwares.

### License
This code is available for non-commercial scientific research purposes as defined in the [LICENSE file](https://github.com/mkocabas/VIBE/blob/master/LICENSE). By downloading and using this code you agree to the terms in the [LICENSE](https://github.com/mkocabas/VIBE/blob/master/LICENSE). Third-party datasets and software are subject to their respective licenses.