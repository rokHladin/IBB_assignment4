# Oral defense · What changed when I aligned the face?

## Start with the experiment

I kept the previous split, all four extractors and the same 100 galleries. I compared YuNet and SCRFD with Viola–Jones. Calibrated YuNet had the highest mean IoU, 0.9051. It returned a face in every test image. I then used its detections for all six extractors. Stretching those rectangles to squares hurt all three networks. Using YuNet's landmarks to place the features consistently gave the best result, 99.55% Rank-1 with InsightFace R50.

## Questions to practice

**Why did calibration help Viola–Jones more?** The cascade outputs square boxes, while the annotations tend to be taller. For each training detection I divided the target's horizontal offset and width by predicted width, and the vertical offset and height by predicted height. I took the four medians and applied them to test detections. For VJ the width and height factors were 0.833 and 1.145. For YuNet they were already close to one. See Table I.

**What if the examiner prefers raw YuNet?** It reached IoU 0.80 on 388 images versus 385 after calibration. I used the mean over all 395 images to choose the winner. The lead in mean IoU is small. This is a comparison on the assigned test set, with detector selection on that same set. A separate validation set would be preferable for estimating performance on new data.

**What happens if there is more than one face?** The largest annotation defines the evaluation target. Independently, VJ keeps the largest detection from the first successful cascade, and each neural detector keeps the highest confidence candidate. SCRFD can take the maximum directly because greedy non-maximum suppression always retains the top candidate. Selecting by best overlap with the annotation would leak the answer.

**How can a good box give bad recognition?** Show Fig. 3. Image 14573 has IoU 0.823. Its crop is about 481 pixels wide and 807 tall. Direct resizing stretches the face horizontally relative to its height. R50 got 8/87 trials correct with that crop. On the whole and aligned versions it got 87/87. Alignment fits one rotation, one scale and a translation from the eye centers, nose and mouth corners to a common 112-pixel template. It also changes the amount of surrounding context, so this comparison cannot attribute the gain to geometry alone.

**Did alignment help handcrafted features?** Compared with resized boxes, none improved at Rank-1. HOG and RootSIFT came close and gained 2.59 and 0.89 percentage points at Rank-5. LBP lost 2.95 points at Rank-1 and 4.09 at Rank-5. All three still beat whole images at both ranks. A plausible explanation for LBP is that interpolation changes comparisons between neighboring pixels. We did not isolate that effect from changes in face scale or background.

**How did I keep the comparison fair?** I kept the original grid settings, the same YuNet points and the same gallery draws. OpenCV's alignment helper produces a 112 × 112 image for the networks. For the handcrafted methods I scaled those template coordinates by 128/112 and fitted one rotation, uniform scale and translation to all five points by least squares. I sampled the original grayscale image directly at 128 × 128 to avoid a second resize.

**Where are the new models?** SCRFD and YuNet detect. InsightFace R50 and SFace recognize. MobileNetV3 is the baseline from A3. SFace lets me compare a compact 128-value face embedding with the other two networks' 512 values. The outputs describe faces and can compare previously unseen labels. No classifier predicts the 50 class IDs. I use the SFace alignment helper with YuNet landmarks. That step performs a geometric warp without running another detector.

**Why use separate preprocessing?** OpenCV reads BGR. YuNet consumes BGR directly. SCRFD uses RGB with (pixel − 127.5)/128. R50 and MobileNetV3 use RGB with (pixel − 127.5)/127.5. SFace's wrapper converts BGR to RGB and the graph handles the scale. A3's LBP, HOG and RootSIFT all use grayscale at 128 by 128.

**How do I calculate Rank-5?** A gallery contains one image for each of 50 identities. A probe is one of the remaining 345 images. After L2 normalization the dot product equals cosine similarity. Count all gallery scores at least as large as the genuine one, including the genuine score itself. If two impostors score higher and one ties, the rank is four. That is a Rank-5 hit and a Rank-1 miss. CMC at rank k is the share of probes with rank at most k.

**How do I count detector misses?** A missing box scores zero IoU. A missing probe or genuine gallery image gives infinite rank, so the trial remains in the denominator at every cutoff. A missing impostor cannot win. YuNet covered this test split, so the unit tests exercise the missing-pair rules explicitly.

**What can I say about the last errors?** Fig. 4 shows label 118. When image 3694 was a probe it failed 62 times. When enrolled, it yielded two failed probes on each of 38 draws. That gives 62 + 2 × 38 = 138 of 156 aligned R50 errors. This suggests checking the annotation, but does not prove a labeling error. All trials remain in the reported score. The draws reuse the same 395 images and external pretraining overlap is unknown.
