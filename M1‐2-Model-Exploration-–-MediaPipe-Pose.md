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
