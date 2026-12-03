#figure(
  image("synthetic_generator.svg", width: 100%),
  caption: [
    Blue marks the main generation path. The grey side edge supplies the nuisance random stream. The blue outline marks lesion growth.
    #table(
      columns: (auto, 1fr),
      stroke: none,
      inset: 4pt,
      align: (left, left),
      table.header([*Element*], [*Specification*]),
      [Sequence spec],
      [Each sequence is indexed by split, sequence index, $rho$, and nuisance level. Independent random streams control content, foci, and nuisance.],
      [Anatomy],
      [Anatomy is fixed across visits. A brain ellipsoid, ventricles, and smooth tissue fields form two T2 and FLAIR stand-in channels.],
      [Lesion growth],
      [The lesion is a fixed-direction capsule of radius 4 voxels. Its front step is $r times g times a$ for rate $r$, gap $g$, and action factor $a$. The factor is 0.5 when action is on and 1 otherwise. New foci counts follow $"Poisson"((1 - rho) / rho)$.],
      [Spot families],
      [Twelve families combine per-visit survival $tau$ of 1, 0.9, 0.5, or 0 with amplitudes of 0.5, 1, or 2 SD. Each family has three spots. Each spot persists with probability $tau$ or is redrawn.],
      [Clean renderer],
      [Each of four visits has a variable gap. The renderer adds Gaussian spots with $sigma = 1.2$ voxels and lesion intensity of 2.5 SD to the base anatomy. Spots and lesions are constrained to tissue.],
      [Acquisition nuisance],
      [Nuisance is sampled independently for each visit at a low or high level. The order is shift, blur, multiplicative bias, gamma, noise, skull-stripping, and within-brain z-scoring for each channel. Labels move with the shift.],
      [Longitudinal sequence],
      [Each output has four visits of two-channel $64^3$ images at 2 mm isotropic resolution. Pooling over $4^3$-voxel blocks produces $16^3$ block grids. Outputs comprise brain and lesion labels, lesion distance, 12 spot masks and amplitudes, gaps, actions, rate, and nuisance parameters.],
    )
    $rho$ targets the predictable share of new lesion; $tau$ is per-visit spot survival. \
    Changing $rho$ or nuisance preserves anatomy, spots and rates (paired design). \
    NumPy draws per sequence; GPU fields, rendering and labels. \
    A CPU reference implements the same distributions.
  ],
) <fig:synthetic-generator>
