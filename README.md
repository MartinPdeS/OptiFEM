# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                         |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|----------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py      |       40 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/\_dispersion.py      |       37 |        1 |        6 |        1 |     95.35% |        27 |
| OptiFEM/\_edge\_system.py    |       21 |        1 |       10 |        1 |     93.55% |        72 |
| OptiFEM/auxiliary.py         |       61 |        4 |       14 |        2 |     92.00% |27-28, 61, 90 |
| OptiFEM/backends.py          |      161 |       24 |       76 |       15 |     81.01% |18-27, 45, 86, 92, 100, 102-103, 105-106, 129, 131, 140, 152-\>150, 171, 192-\>179, 194, 198, 204 |
| OptiFEM/bands3d.py           |       77 |        2 |       26 |        2 |     96.12% |    53, 75 |
| OptiFEM/box\_solver.py       |       43 |        1 |       14 |        1 |     96.49% |        67 |
| OptiFEM/cad.py               |       23 |       17 |        4 |        0 |     22.22% |41-42, 63-77 |
| OptiFEM/continuum.py         |      111 |       15 |       34 |       11 |     80.69% |41, 44, 59, 93, 97, 115, 121, 164, 177, 180-184, 206 |
| OptiFEM/core/\_\_init\_\_.py |        0 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/core/arrays.py       |       29 |        1 |       12 |        1 |     95.12% |        11 |
| OptiFEM/core/geometry.py     |      213 |      189 |      100 |        0 |      7.67% |25-27, 31-51, 55-58, 62-71, 75-76, 80-81, 85, 89, 93-97, 101-110, 114-117, 135-154, 166-186, 190-201, 205-208, 212-217, 225-237, 270-323 |
| OptiFEM/core/operators.py    |      346 |       24 |      146 |       26 |     89.84% |75, 148, 188, 198, 212, 227, 274, 276, 362, 365, 371, 375, 384, 392, 409-411, 423, 462, 464, 471-\>473, 473-\>468, 494, 558, 568, 571, 575 |
| OptiFEM/core/tetrahedra.py   |       84 |       61 |       34 |        5 |     23.73% |25, 27, 30, 42-59, 69, 72, 80-117 |
| OptiFEM/coupling.py          |      199 |       22 |       98 |       18 |     86.53% |33, 65, 72, 108, 111, 117, 145, 148, 157-\>159, 198, 200, 204, 208, 212, 233, 259-260, 286, 292, 297-299, 308 |
| OptiFEM/design.py            |      140 |       21 |       60 |       15 |     81.00% |61, 133, 136, 141, 148, 159-161, 166-167, 175, 222, 224, 227, 230, 235, 244-246, 256, 273 |
| OptiFEM/distributed.py       |      155 |      100 |       74 |        5 |     30.57% |26, 33, 43, 70, 82, 126-229 |
| OptiFEM/eme.py               |       71 |        5 |       20 |        5 |     89.01% |77, 82, 84, 87, 94 |
| OptiFEM/envelope.py          |       25 |        3 |       12 |        3 |     83.78% |38, 42, 55 |
| OptiFEM/evolution.py         |      131 |       11 |       56 |       12 |     87.70% |86, 96, 104, 106, 112, 128, 145, 151, 171-\>173, 185, 205, 240 |
| OptiFEM/experiments.py       |       40 |        4 |       30 |        4 |     88.57% |33, 35, 45, 76 |
| OptiFEM/feedback.py          |       30 |        2 |       10 |        2 |     90.00% |    46, 49 |
| OptiFEM/forms.py             |      111 |        8 |       36 |        8 |     89.12% |20, 44, 62, 80, 99, 120, 140, 162 |
| OptiFEM/fullwave.py          |      186 |        6 |       50 |        6 |     94.92% |66, 218, 230, 233, 253, 303 |
| OptiFEM/geometries.py        |      172 |       18 |       62 |       18 |     84.62% |31, 65, 88, 101, 104, 127, 134, 156, 159, 175, 187, 201, 221, 234, 255, 260, 272, 294 |
| OptiFEM/inverse\_design.py   |      132 |       11 |       56 |       15 |     86.17% |57, 59, 61, 63, 72, 74-\>exit, 109, 121, 143-\>145, 170, 172, 175-\>178, 194, 198-\>215, 214 |
| OptiFEM/laboratory.py        |      231 |        4 |       42 |        4 |     97.07% |63, 68, 269, 413 |
| OptiFEM/materials.py         |       70 |        7 |       26 |        6 |     86.46% |28, 35, 37-38, 75, 136, 140 |
| OptiFEM/maxwell.py           |      224 |       20 |      104 |       20 |     87.80% |146, 149, 153, 193, 196, 199, 202, 235, 240, 255, 321, 334, 340, 344, 352, 367, 440, 442, 446, 449 |
| OptiFEM/mechanics.py         |      234 |       21 |       74 |       21 |     86.36% |44, 56, 60, 108, 111, 117, 134, 142, 152, 184, 209, 213, 236, 251, 277, 284, 312, 318, 332, 371-373 |
| OptiFEM/meshes.py            |      156 |       38 |       58 |       12 |     71.96% |36, 38, 72, 75, 77, 125-138, 155, 173, 192, 209, 350, 360, 445, 477, 493-504, 527 |
| OptiFEM/mixed.py             |      149 |        4 |       54 |        3 |     96.55% |72, 202, 235-236 |
| OptiFEM/multigrid.py         |       90 |       11 |       34 |       11 |     82.26% |35, 40, 49, 64, 84, 111, 118, 121, 138, 146-147 |
| OptiFEM/multiphysics.py      |      253 |       34 |      100 |       17 |     82.72% |37, 64, 65-\>exit, 147, 154, 161, 187-208, 235, 257, 278, 283, 307, 339, 341-\>343, 344, 347, 351, 460 |
| OptiFEM/optimization.py      |      111 |       12 |       44 |       12 |     84.52% |32, 35, 38, 94, 99, 101, 149, 157-158, 161-\>164, 192, 197, 200 |
| OptiFEM/photonics.py         |      190 |       16 |       64 |       15 |     87.80% |53, 77, 84, 90-91, 94, 128, 139, 145, 201, 217, 235, 260, 285, 290, 313 |
| OptiFEM/photothermal.py      |       67 |        5 |       18 |        5 |     88.24% |63, 70, 74, 102, 107 |
| OptiFEM/plotting.py          |      177 |      177 |       56 |        0 |      0.00% |     3-387 |
| OptiFEM/potential.py         |       33 |        6 |       14 |        7 |     72.34% |33, 36, 62, 66, 68-\>72, 70, 73 |
| OptiFEM/refinement.py        |      131 |        8 |       42 |        7 |     91.33% |28, 30, 44, 50, 63, 167, 197, 201 |
| OptiFEM/resonator.py         |      321 |       37 |       94 |       35 |     81.69% |48, 61, 72, 83, 86, 102, 105, 112, 116, 118-123, 129, 154, 181, 183, 198, 207, 215, 226, 229, 255, 259, 279, 286, 313, 336, 352, 358, 386, 389-\>404, 405, 408-\>410, 419, 456, 486, 492 |
| OptiFEM/ring.py              |       84 |        5 |       16 |        5 |     90.00% |54, 71, 90, 138, 144 |
| OptiFEM/scattering.py        |      178 |       10 |       52 |       10 |     91.30% |82, 84, 138, 217, 219, 224, 231, 242, 245, 251 |
| OptiFEM/schwarz.py           |       67 |       11 |       28 |        9 |     78.95% |29, 32, 42, 76, 79, 89, 94-96, 102, 104 |
| OptiFEM/solvers.py           |      152 |        9 |       62 |       11 |     90.65% |65, 178, 265, 299-\>335, 323-\>325, 432, 434, 465, 467, 476, 485 |
| OptiFEM/space.py             |      136 |        7 |       26 |        7 |     91.36% |39, 124, 145, 151, 300, 322, 352 |
| OptiFEM/symmetry.py          |       81 |        2 |       22 |        2 |     96.12% |   49, 109 |
| OptiFEM/tracking.py          |      115 |        9 |       42 |        6 |     90.45% |62-63, 71-72, 111, 120, 138, 145, 153 |
| OptiFEM/transport.py         |       37 |        5 |       12 |        5 |     79.59% |29, 33, 68, 70, 78 |
| OptiFEM/vector\_modes.py     |      191 |       12 |       54 |       10 |     91.02% |75-77, 140, 142, 157, 176, 200, 210, 252, 289, 369, 391 |
| OptiFEM/verification.py      |       61 |        2 |       18 |        1 |     96.20% |    99-100 |
| OptiFEM/waveguide.py         |      344 |       29 |      148 |       22 |     88.82% |54, 58, 68, 98, 106, 114, 117, 126, 185-193, 214, 231, 243, 252, 257, 306, 311, 334, 335-\>337, 391, 396, 441, 457, 469 |
| **TOTAL**                    | **6521** | **1052** | **2344** |  **439** | **80.07%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/MartinPdeS/OptiFEM/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/MartinPdeS/OptiFEM/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FOptiFEM%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.