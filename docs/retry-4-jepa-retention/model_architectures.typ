#figure(
  image("model_architectures.svg", width: 100%),
  caption: [
    Blue marks the prediction path, with Predictor P as the focal component. Grey edges show arm-specific attachments. J, J-reg, R, and S train transitions 0 → 1, 1 → 2, and 2 → 3. R-mae reconstructs the current scan. The default state dimension is $d = 256$, with a capacity sweep at $d = 64$ and $d = 1024$. Trainable parameter counts are matched within 5%. Frozen probes read $z(2)$, $s(2)$, and $hat(z)(3)$; R-mae supplies only $z(2)$.
  ],
) <fig:model-architectures>

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr),
    stroke: none,
    inset: 4pt,
    align: (left, left, left, left),
    table.header([*Arm*], [*Target*], [*Loss*], [*Notes*]),
    [J],
    [Channel-layer-normalized EMA target tokens],
    [MSE],
    [EMA momentum 0.996 → 1.],
    [J-reg],
    [Online channel-layer-normalized tokens],
    [25 MSE + 25 variance + VICReg covariance],
    [Online target with gradients; no EMA target.],
    [R],
    [Next-scan T2 and FLAIR voxels],
    [Next-image MSE],
    [Decoder D uses two upsampling stages.],
    [R-mae],
    [Current-scan voxels],
    [Masked-brain voxel MSE],
    [Mask 50% of 8 mm blocks. Skip T and P.],
    [S],
    [Next lesion fraction and 12 spot-family masks],
    [Block-level BCE],
    [1×1 convolution with 13 logits.],
  ),
  caption: [
    Each arm has separate weights. The shared input has four visits of two T2 and FLAIR stand-in channels at $64^3$ voxels, with interval gaps and actions. Encoder E is a 3D CNN with two stride-2 stages and a $d times 16^3$ token map. Temporal state T and Predictor P each use two depthwise-separable residual blocks with FiLM conditioning. T receives the preceding gap; P receives the prediction gap and action.
  ],
) <tab:model-arms>

*Evaluation controls.* Copy/persistence, mean-shrunk persistence, and a frozen random-initialized encoder provide reference scores. Decoded-anatomy comparisons also include current $z(2)$, history $s(2)$, and lesion-distance geometry.
