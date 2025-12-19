Stand Up -  Fr 19.12.25
•	Pierre: Discuss design and data needs
•	Luise: Data processing
o	Vaibhav suggested: duckdb
o	Data contains:
•	Vaibhav: Checked AlphaPose and Yolo
o	Tyring to generate video
•	Marc:  Open pose still open, reviewed 


Discussion
-	Design
o	Videos can be short sequences
o	Identify poses we want to predict: Imitate them with videos ourselves. Use for refinement
o	Train on more general model abnormal/normal 
o	Use deviation from norm 

-	Data
o	Average speed / Fast speed
o	Camera position: 

o	Which layer to use?
o	What should the input look like?

-	Download (yt -dl) vs Stream could cause issue for processing, not to 

-	Pose Model decision
o	Media Pipe is ready
o	OpenPose is out!
o	Marc: Video displayer a challenge to run on windows
o	

-	Next steps
o	Models to recognise small differences in recognising join position
	1 simpler
	1 more complexer, maintains connection lines

Tasks:
-	Check the japan dataset for labels (Pierre)
-	Identify the patterns we want / can predict (Pierre to start, everyone to add when time.
o	Define the key joint points to use in prediction
	Check scientific papers
	Test different points within in the model
o	Feature engineering – is there are model or do we run predictions ourselves? Which features matter for what?
-	Data: Test different layers with mediapose (Luise providing data - 
-	Make mediaPipe operable (Marc w vaibhav)
-	Check on existing classification models to prepare building pipeline (After the break)

Timeline
