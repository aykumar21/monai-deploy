Batch input for the 4-operator app.
- `test_<Class>_<id>.jpeg`: first image of each class in the held-out test split (never seen in training).
- `blend_<A>_<B>.jpeg`: 50/50 pixel blend of two test images - deliberately ambiguous.
- `ood_brain_mr.jpeg`: the Lab 1 brain MR resized to 64x64; MR head is not one of the six classes.
- `lowconf_correct_Hand_006610.jpeg`: the lowest-confidence *correct* test image (Hand, p=0.42).
- `lowconf_misclassified_AbdomenCT_004344.jpeg`: the lowest-confidence *wrong* test image (AbdomenCT predicted as ChestCT, p=0.38).
