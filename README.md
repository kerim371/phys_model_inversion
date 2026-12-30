# Application of 3D physical modeling to assess the potential of full waveform inversion in fractured zones and thin layers: Insights from laboratory experiments

This repository accompanies the paper:

> Khemraev, K., Popov, D., Polovkov, V., & Rakhimov, E. (2026). Application of 3D physical modeling to assess the potential of full waveform inversion in fractured zones and thin layers: Insights from laboratory experiments. *Journal of Applied Geophysics*, 106525. https://doi.org/10.1016/j.jappgeo.2026.106525

[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.jappgeo.2026.106525-blue)](https://doi.org/10.1016/j.jappgeo.2026.106525)

## Data

[Physical modeling data in SEG-Y format is available here](https://disk.yandex.ru/d/c8xOUurJTBPtlA)

## Data license

The physical modeling data in SEG-Y format are licensed under the
**Creative Commons Attribution 4.0 International License (CC BY 4.0)**.

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

You may use, share, and adapt the data for any purpose, including
commercial use, provided that you give appropriate credit, link to the license, and indicate if changes were made.

### How to attribute the data

When using the data, please include the following attribution (TASL:
Title, Author, Source, License)[reference:2]:

> Khemraev, K., Popov, D., Polovkov, V., & Rakhimov, E. (2026).
> *Physical modeling data for "Application of 3D physical modeling to
> assess the potential of full waveform inversion in fractured zones
> and thin layers"* [Data set]. https://disk.yandex.ru/d/c8xOUurJTBPtlA.
> Licensed under CC BY 4.0.

## Scripts and reproducibility

The work was performed several years ago. The scripts used for:

- initial velocity model preparation,
- data filtering,
- source wavelet preparation,
- FWI,
- RTM,
- LSRTM,
- and SLURM job submission

are kept in the `phys_mod_scripts` folder in a "dirty"/legacy form. They are provided as-is and are not production-quality. We are sorry for that but it is hard to make clean them after such a long time. Nevertheless in our opinion it should be enough to do the computation with a little effort.

The `*.sbatch` files were used to run the scripts on a SLURM cluster. They differ mainly in the resource configuration (number of nodes/cores, memory, walltime, etc.).

To reproduce the results, it is necessary to:

1. Filter the original SEG-Y data in the specified frequency bands and create new SEG-Y files.
2. Prepare the initial velocity model.
3. Prepare the source wavelet file.
4. Run FWI for the specified frequencies using the filtered data.
5. Run RTM and LSRTM in the same way, using the corresponding filtered data and prepared inputs.

> **Note:** Make sure that Julia SegyIO package is able to read the SEG-Y file (check the format, the endian, and the coordinate and elevation scaler). Don't forget that with a free surface enabled you cannot place sources or receivers on the surface, but rather set them several meters below the water.

The exact frequency ranges, filtering parameters, velocity-model settings, source-wavelet parameters, and inversion/migration parameters are defined in the scripts and/or in the paper. Because the scripts are legacy, some paths and cluster-specific settings may need to be adapted before running.

## Citation

If you use this code or data, please cite:

> Khemraev, K., Popov, D., Polovkov, V., & Rakhimov, E. (2026). Application of 3D physical modeling to assess the potential of full waveform inversion in fractured zones and thin layers: Insights from laboratory experiments. *Journal of Applied Geophysics*, 106525. https://doi.org/10.1016/j.jappgeo.2026.106525

BibTeX:

```bibtex
@article{Khemraev2026,
  author  = {Khemraev, Kerim and Popov, Dmitrii and Polovkov, Viacheslav and Rakhimov, Emil},
  title   = {Application of 3D physical modeling to assess the potential of full waveform inversion in fractured zones and thin layers: Insights from laboratory experiments},
  journal = {Journal of Applied Geophysics},
  year    = {2026},
  pages   = {106525},
  doi     = {10.1016/j.jappgeo.2026.106525},
  url     = {https://doi.org/10.1016/j.jappgeo.2026.106525}
}
```

[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.jappgeo.2026.106525-blue)](https://doi.org/10.1016/j.jappgeo.2026.106525)
