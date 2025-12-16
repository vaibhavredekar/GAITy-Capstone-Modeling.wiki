# MediaPipe Pose

### Features

* Input image processing - Processing includes image rotation, resizing, normalization, and color space conversion.
* Score threshold - Filter results based on prediction scores.

| Task inputs | Task outputs | 
|:------|:-----|
| The Pose Landmarker accepts an input of one of the following data types: | The Pose Landmarker outputs the following results:  | 
| * Still images  | * Pose landmarks in normalized image coordinates| 
| * Decoded video frames | * Pose landmarks in world coordinates  | 
| * Live video feed | * Optional: a segmentation mask for the pose. | 

## Example of how to integrate it into pyhton:
[Python integration](https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/pose_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Pose_Landmarker.ipynb)

## Model flavors
| Model bundle | Input shape | Data type | Model Cards | Versions | Performance / Accuracy notes |
|-------------|-------------|-----------|-------------|----------|------------------------------|
| Pose landmarker (Lite) | Pose detector: 224 × 224 × 3<br>Pose landmarker: 256 × 256 × 3 | float16 | [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Latest | Fastest inference, lowest compute cost.<br>Suitable for real-time mobile/edge devices.<br>Lower landmark stability and precision, especially for small joints and occlusions. |
| Pose landmarker (Full) | Pose detector: 224 × 224 × 3<br>Pose landmarker: 256 × 256 × 3 | float16 | [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Latest | Balanced trade-off between speed and accuracy.<br>Good landmark stability for most poses.<br>Recommended default for desktop and general applications. |
| Pose landmarker (Heavy) | Pose detector: 224 × 224 × 3<br>Pose landmarker: 256 × 256 × 3 | float16 | [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Latest | Highest accuracy and landmark consistency.<br>Better performance on complex poses and occlusions.<br>Slower inference and higher compute requirements; best suited for offline analysis or powerful hardware. |



![Markers](https://ai.google.dev/static/mediapipe/images/solutions/pose_landmarks_index.png)

[Link to markers](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#pose_landmarker_model)


0 - nose  
1 - left eye (inner)  
2 - left eye  
3 - left eye (outer)  
4 - right eye (inner)  
5 - right eye  
6 - right eye (outer)  
7 - left ear  
8 - right ear  
9 - mouth (left)  
10 - mouth (right)  
11 - left shoulder  
12 - right shoulder  
13 - left elbow  
14 - right elbow  
15 - left wrist  
16 - right wrist  
17 - left pinky  
18 - right pinky  
19 - left index  
20 - right index  
21 - left thumb  
22 - right thumb  
23 - left hip  
24 - right hip  
25 - left knee  
26 - right knee  
27 - left ankle  
28 - right ankle  
29 - left heel  
30 - right heel  
31 - left foot index  
32 - right foot index  

## Model Details
Lite (3MB size), Fu l (6 MB size) and Heavy (26 MB size) models, to estimate the full 3D body pose of an individual in videos captured by a sma phone or web camera. Optimized for on-device, real-time tness applications: Lite model runs ~44 FPS on a CPU via [XNNPack](https://github.com/google/XNNPACK) TFLite and ~49 FPS via TFLite GPU on a Pixel 3. Ful model runs ~18 FPS on a CPU via XNNPack TFLiteand ~40 FPS via TFLite GPU on a Pixel 3. Heavy model runs ~4 FPS on a CPU via XNNPack TFLite and ~19 FPS via TFLite GPU on a Pixel 3.

## Inputs
Regions in the video frames where a person has been detected. Represented as a 256x256x3 array with aligned human ful body pa , centered by mid-hip in ve ical body pose and rotation disto ion of (-10, 10) . Channels order: RGB with values in [0.0, 1.0].

## Outputs
33x5 array corresponding to (x, y, z, visibility, presence).
* X, Y coordinates are local to the region of interest and range from [0.0, 255.0].
* Z coordinate is measured in "image pixels" like the X and Y coordinates and represents the distance relative to the plane of the subject's hips, which is the origin of the Z axis. Negative values are between the hips and the camera; positive values are behind the hips. Z coordinate scale is similar with X, Y scales but has different nature as obtained not via human annotation, by fitting synthetic data ([GHUM](https://openaccess.thecvf.com/content_CVPR_2020/papers/Xu_GHUM__GHUML_Generative_3D_Human_Shape_and_Articulated_Pose_CVPR_2020_paper.pdf) model) to the 2D annotation. Note, that Z is not metric but up to scale.
* Visibility is in the range of [min_ oat, max_ oat] and a er user-applied sigmoid denotes the probability that a keypoint is located within the frame and not occluded by another bigger body pa or another object.
* Presence is in the range of [min_ oat, max_ oat] and a er user-applied sigmoid denotes the probability that a keypoint is located within the frame.

