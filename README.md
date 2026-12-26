# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                         |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|----------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py      |       46 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/\_dispersion.py      |       37 |        1 |        6 |        1 |     95.35% |        27 |
| OptiFEM/\_edge\_system.py    |       21 |        1 |       10 |        1 |     93.55% |        74 |
| OptiFEM/auxiliary.py         |       61 |        4 |       14 |        2 |     92.00% |27-28, 61, 90 |
| OptiFEM/backends.py          |      161 |       24 |       76 |       15 |     81.01% |18-27, 45, 86, 92, 100, 102-103, 105-106, 129, 131, 140, 152-\>150, 171, 192-\>179, 194, 198, 204 |
| OptiFEM/bands3d.py           |       77 |        2 |       26 |        2 |     96.12% |    53, 75 |
| OptiFEM/box\_solver.py       |       80 |        2 |       30 |        2 |     96.36% |   67, 109 |
| OptiFEM/cad.py               |       87 |       80 |       50 |        0 |      5.11% |38-104, 142-143, 164-178 |
| OptiFEM/continuum.py         |      157 |       18 |       50 |       14 |     83.57% |41, 44, 59, 93, 97, 115, 121, 175, 188, 195, 199, 204, 207-211, 273 |
| OptiFEM/core/\_\_init\_\_.py |        0 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/core/arrays.py       |       29 |        1 |       12 |        1 |     95.12% |        11 |
| OptiFEM/core/geometry.py     |      297 |      268 |      156 |        0 |      6.40% |25-27, 31-54, 58-61, 65-74, 78-79, 83-84, 88, 92, 96-100, 104-113, 117-120, 138-157, 169-189, 193-196, 213-216, 220-232, 236-239, 243-248, 252-257, 273-277, 298-312, 320-332, 371-468 |
| OptiFEM/core/operators.py    |      346 |       24 |      146 |       26 |     89.84% |75, 148, 188, 198, 212, 227, 274, 276, 362, 365, 371, 375, 384, 392, 409-411, 423, 462, 464, 471-\>473, 473-\>468, 494, 558, 568, 571, 575 |
| OptiFEM/core/tetrahedra.py   |      201 |       97 |       72 |       17 |     45.79% |25, 27, 30, 42-59, 90-93, 123-145, 155, 158, 189, 191, 193, 202, 208-\>227, 219, 258, 260, 262, 273, 279-\>281, 286-323 |
| OptiFEM/coupling.py          |      244 |       26 |      116 |       21 |     86.94% |74, 97, 105, 112, 151, 154, 160, 188, 191, 195, 204-\>206, 247, 249, 253, 257, 261, 282, 310-311, 329-330, 356, 362, 367-369, 378 |
| OptiFEM/design.py            |      140 |       21 |       60 |       15 |     81.00% |61, 133, 136, 141, 148, 159-161, 166-167, 175, 222, 224, 227, 230, 235, 244-246, 256, 273 |
| OptiFEM/distributed.py       |      155 |      100 |       74 |        5 |     30.57% |26, 33, 43, 70, 82, 126-229 |
| OptiFEM/electromagnetics.py  |        4 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/electrostatics.py    |        2 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/eme.py               |       71 |        5 |       20 |        5 |     89.01% |77, 82, 84, 87, 94 |
| OptiFEM/envelope.py          |       25 |        3 |       12 |        3 |     83.78% |38, 42, 55 |
| OptiFEM/evolution.py         |      131 |       11 |       56 |       12 |     87.70% |86, 96, 104, 106, 112, 128, 145, 151, 171-\>173, 185, 205, 240 |
| OptiFEM/experiments.py       |       40 |        4 |       30 |        4 |     88.57% |33, 35, 45, 76 |
| OptiFEM/feedback.py          |       30 |        2 |       10 |        2 |     90.00% |    46, 49 |
| OptiFEM/flowcell.py          |      289 |       24 |      106 |       25 |     87.59% |62, 64, 68, 82, 85, 90, 103, 131, 154, 203, 250, 278, 312, 316, 318, 323, 332, 340, 365, 406, 409, 419, 425-\>428, 431, 459 |
| OptiFEM/fluidics.py          |        5 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/focusing.py          |       56 |        3 |       14 |        4 |     90.00% |33, 61, 108, 118-\>122 |
| OptiFEM/forms.py             |      111 |        8 |       36 |        8 |     89.12% |20, 44, 62, 80, 99, 120, 140, 162 |
| OptiFEM/fullwave.py          |      238 |        9 |       76 |        9 |     94.27% |72, 260, 274, 277, 297, 347, 371, 375, 423 |
| OptiFEM/geometries.py        |      172 |       18 |       62 |       18 |     84.62% |31, 65, 88, 101, 104, 127, 134, 156, 159, 175, 187, 201, 221, 234, 255, 260, 272, 294 |
| OptiFEM/inverse\_design.py   |      139 |       11 |       62 |       16 |     86.57% |59, 61, 63, 65, 74, 76-\>exit, 111, 123, 150-\>152, 152-\>154, 179, 181, 184-\>187, 203, 207-\>224, 223 |
| OptiFEM/laboratory.py        |      511 |        7 |       86 |        8 |     97.49% |51-\>53, 64, 124, 286, 291, 492, 645, 942 |
| OptiFEM/materials.py         |       70 |        7 |       26 |        6 |     86.46% |28, 35, 37-38, 75, 136, 140 |
| OptiFEM/maxwell.py           |      224 |       20 |      104 |       20 |     87.80% |146, 149, 153, 193, 196, 199, 202, 235, 240, 255, 321, 334, 340, 344, 352, 367, 440, 442, 446, 449 |
| OptiFEM/mechanics.py         |      234 |       21 |       74 |       21 |     86.36% |44, 56, 60, 108, 111, 117, 134, 142, 152, 184, 209, 213, 236, 251, 277, 284, 312, 318, 332, 371-373 |
| OptiFEM/meshes.py            |      160 |       35 |       62 |       14 |     74.32% |36, 38, 72, 75, 77, 125-138, 155, 173, 192, 209, 350, 360, 445, 477, 496-\>500, 503-511, 534 |
| OptiFEM/mixed.py             |      149 |        4 |       54 |        3 |     96.55% |72, 202, 235-236 |
| OptiFEM/multigrid.py         |       90 |       11 |       34 |       11 |     82.26% |35, 40, 49, 64, 84, 111, 118, 121, 138, 146-147 |
| OptiFEM/multiphysics.py      |      261 |       35 |      104 |       18 |     82.74% |37, 64, 65-\>exit, 147, 154, 161, 187-208, 235, 257, 279, 301, 306, 330, 362, 364-\>366, 367, 370, 374, 483 |
| OptiFEM/optimization.py      |      127 |       14 |       54 |       14 |     84.53% |33, 36, 39, 95, 100, 102, 150, 158-159, 162-\>165, 193, 198, 201, 240, 245 |
| OptiFEM/photonics.py         |      204 |       16 |       66 |       15 |     88.52% |76, 100, 107, 113-114, 117, 151, 162, 168, 224, 240, 258, 283, 308, 313, 341 |
| OptiFEM/photothermal.py      |       87 |        7 |       28 |        7 |     87.83% |69, 76, 80, 106, 114, 122, 127 |
| OptiFEM/plotting.py          |      177 |      177 |       56 |        0 |      0.00% |     3-387 |
| OptiFEM/polarimetry.py       |       29 |        1 |        6 |        1 |     94.29% |        48 |
| OptiFEM/potential.py         |       53 |        8 |       20 |        8 |     78.08% |33, 36, 62, 66, 70, 73, 104, 121 |
| OptiFEM/refinement.py        |      169 |       11 |       58 |       12 |     89.87% |28, 30, 44, 50, 63, 167, 224-\>226, 229, 236-\>257, 249-250, 254-\>236, 263, 267 |
| OptiFEM/resonator.py         |      329 |       38 |       96 |       36 |     81.65% |48, 61, 72, 83, 86, 102, 105, 112, 116, 118-123, 129, 154, 181, 183, 198, 207, 215, 236, 248, 251, 277, 281, 301, 308, 335, 358, 374, 380, 408, 411-\>426, 427, 430-\>432, 441, 480, 510, 516 |
| OptiFEM/ring.py              |       95 |        5 |       18 |        5 |     91.15% |54, 71, 118, 169, 175 |
| OptiFEM/scattering.py        |      258 |       15 |       80 |       16 |     90.83% |83, 85, 88, 146, 148, 202, 212, 219, 310, 312, 319, 322, 332, 336, 448, 460-\>469 |
| OptiFEM/schwarz.py           |       67 |       11 |       28 |        9 |     78.95% |29, 32, 42, 76, 79, 89, 94-96, 102, 104 |
| OptiFEM/solvers.py           |      152 |        9 |       62 |       11 |     90.65% |65, 178, 265, 299-\>335, 323-\>325, 432, 434, 465, 467, 476, 485 |
| OptiFEM/space.py             |      136 |        7 |       26 |        7 |     91.36% |39, 124, 145, 151, 300, 322, 352 |
| OptiFEM/symmetry.py          |       81 |        2 |       22 |        2 |     96.12% |   49, 109 |
| OptiFEM/thermal.py           |        4 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/time\_domain.py      |       51 |        7 |       30 |        9 |     80.25% |43-\>45, 46, 53, 58, 61, 63, 69, 86-\>73, 89 |
| OptiFEM/tracking.py          |      115 |        9 |       42 |        6 |     90.45% |62-63, 71-72, 111, 120, 138, 145, 153 |
| OptiFEM/transport.py         |       37 |        5 |       12 |        5 |     79.59% |29, 33, 68, 70, 78 |
| OptiFEM/vector\_modes.py     |      191 |       12 |       54 |       10 |     91.02% |75-77, 140, 142, 157, 176, 200, 210, 252, 289, 369, 391 |
| OptiFEM/verification.py      |      202 |       17 |       86 |       16 |     88.54% |106-107, 172, 174, 231, 234, 236, 238, 240, 247-\>314, 251-252, 277, 315, 342, 378, 380, 397 |
| OptiFEM/wake.py              |      167 |       14 |       64 |       17 |     86.58% |47, 76, 135, 137, 140, 143, 146-147, 156-\>158, 164-\>167, 175-\>167, 182, 196, 199, 202, 218-\>254, 222, 229 |
| OptiFEM/waveguide.py         |      356 |       30 |      154 |       22 |     89.02% |54, 58, 68, 98, 106, 114, 117, 126, 185-193, 214, 231, 243, 252, 257, 322, 327, 332, 360, 420, 425, 470, 486, 498 |
| **TOTAL**                    | **8238** | **1322** | **2988** |  **557** | **79.82%** |           |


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