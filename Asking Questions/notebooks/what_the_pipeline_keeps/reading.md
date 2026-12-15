# What the pipeline keeps of a person: reading

*2026-12-14, nycmancolumbuspark_20261202_cam01c_01aa, 499-505 s (notebook `what_the_pipeline_keeps.ipynb`).*

**What the GIF shows.** Left: cam01c's footage around the A-B bench (crop (830, 153, 2294, 1251)),
heads blurred (1554 detections; 29 without any head keypoint (box top + shoulders only), the rest by head keypoints + box top + shoulders). Right, the same instant and pixel
coordinates: everything 4.0 keeps of each person, which is the 17 pose keypoints, the box, the foot point
(yellow dot), the track_id, and one colour summary each for torso, upper legs and lower legs (drawn in the dominant
bin's colour). Head and arms are white because 4.0 stores no colour for them. 58 of 4.0's processed
frames (9.59 per second), played at 10.00 fps (1.04x real time); nothing
is interpolated. At the bench: median 5.0 tracked people, walking
[2038, 2040, 2074], nearly still [406, 1109, 2021].

**The answer.** The pipeline keeps a person as numbers, from the moment of detection. 4.0 runs YOLO-pose on each
processed frame and writes keypoints, box, foot point, ground position and track_id (nycmancolumbuspark_20261202_cam01c_01aa_tracks.csv), plus a
19-bin colour count for three body parts (nycmancolumbuspark_20261202_cam01c_01aa_hue.csv.gz): 113 MB, 2.8% of the 4.0 GB clip.
No pixels, face, shape or texture are stored: the colour count says how much of a part fell in each hue bin, not
where. Anonymization is therefore not a separate process; it is what detection does. Where camera pixels are read
(38 lines): measurement 1 file(s) (4.0 only), calibration 7
(frames of the empty site), visual review 4 (re-opening footage for a person to look). From
4.2 on, every step that makes data reads only 4.0's numbers.

**Limits.** A person the detector misses is not in the numbers, and that person's head is not blurred in the left
panel (the blur follows 4.0's detections). Track ids are 4.0's raw ids for this clip, not 7.0's person_id.
The colour summary is coarse on purpose (it helps join broken tracks): it holds no face or image. Clothing colour with
time and place still describes a person, so this is anonymization at the image level, not a claim that no one could
ever be re-identified from the numbers.
