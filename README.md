# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                       |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|--------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py    |       37 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/\_edge\_system.py  |       16 |        0 |        6 |        0 |    100.00% |           |
| OptiFEM/backends.py        |      161 |       24 |       76 |       15 |     81.01% |18-27, 45, 86, 92, 100, 102-103, 105-106, 129, 131, 140, 152-\>150, 171, 192-\>179, 194, 198, 204 |
| OptiFEM/cad.py             |      148 |      127 |       58 |        0 |     10.19% |25-27, 31-51, 55-58, 62-68, 72-73, 77-78, 82, 86, 90-94, 98-107, 111-114, 118-129, 157-199, 220-234 |
| OptiFEM/continuum.py       |      110 |       15 |       34 |       11 |     80.56% |40, 43, 58, 92, 96, 114, 120, 163, 176, 179-183, 205 |
| OptiFEM/coupling.py        |      156 |       19 |       68 |       15 |     84.82% |31, 63, 70, 97, 101, 110-\>112, 149, 151, 155, 159, 163, 178, 202-203, 229, 235, 240-242, 251 |
| OptiFEM/design.py          |      139 |       21 |       60 |       15 |     80.90% |60, 132, 135, 140, 147, 158-160, 165-166, 174, 221, 223, 226, 229, 234, 243-245, 255, 272 |
| OptiFEM/distributed.py     |      155 |      100 |       74 |        5 |     30.57% |26, 33, 43, 70, 82, 126-229 |
| OptiFEM/eme.py             |       71 |        5 |       20 |        5 |     89.01% |77, 82, 84, 87, 94 |
| OptiFEM/envelope.py        |       25 |        3 |       12 |        3 |     83.78% |38, 42, 55 |
| OptiFEM/evolution.py       |      130 |       11 |       56 |       12 |     87.63% |85, 95, 103, 105, 111, 127, 144, 150, 170-\>172, 184, 204, 239 |
| OptiFEM/experiments.py     |       40 |        4 |       30 |        4 |     88.57% |33, 35, 45, 76 |
| OptiFEM/feedback.py        |       30 |        2 |       10 |        2 |     90.00% |    46, 49 |
| OptiFEM/forms.py           |      110 |        8 |       36 |        8 |     89.04% |19, 43, 61, 79, 98, 119, 139, 161 |
| OptiFEM/fullwave.py        |      185 |        6 |       50 |        6 |     94.89% |65, 213, 225, 228, 248, 298 |
| OptiFEM/geometries.py      |      172 |       18 |       62 |       18 |     84.62% |31, 65, 88, 101, 104, 127, 134, 156, 159, 175, 187, 201, 221, 234, 255, 260, 272, 294 |
| OptiFEM/inverse\_design.py |      101 |        8 |       38 |       11 |     86.33% |53, 55, 57, 65, 67-\>exit, 102, 114, 129-\>131, 152, 156-\>173, 172 |
| OptiFEM/laboratory.py      |      189 |        4 |       38 |        4 |     96.48% |61, 66, 267, 318 |
| OptiFEM/materials.py       |       70 |        7 |       26 |        6 |     86.46% |28, 35, 37-38, 75, 136, 140 |
| OptiFEM/maxwell.py         |      440 |       33 |      164 |       31 |     89.40% |78-80, 143, 145, 160, 179, 203, 213, 255, 292, 372, 394, 531, 534, 538, 578, 581, 584, 587, 620, 625, 640, 706, 719, 725, 729, 737, 752, 794, 851, 853, 857, 860 |
| OptiFEM/mechanics.py       |      233 |       21 |       74 |       21 |     86.32% |43, 55, 59, 107, 110, 116, 133, 141, 151, 183, 208, 212, 235, 250, 276, 283, 311, 317, 331, 370-372 |
| OptiFEM/meshes.py          |      172 |       59 |       68 |       12 |     62.08% |34, 36, 70, 73, 75, 121, 139, 158, 175, 316, 326, 411, 443-491, 514 |
| OptiFEM/mixed.py           |      148 |        4 |       54 |        3 |     96.53% |71, 201, 234-235 |
| OptiFEM/multigrid.py       |       89 |       11 |       34 |       11 |     82.11% |34, 39, 48, 63, 83, 110, 117, 120, 137, 145-146 |
| OptiFEM/multiphysics.py    |      252 |       34 |      100 |       17 |     82.67% |36, 63, 64-\>exit, 146, 153, 160, 186-207, 234, 256, 277, 282, 306, 338, 340-\>342, 343, 346, 350, 459 |
| OptiFEM/photonics.py       |      179 |       15 |       60 |       14 |     87.87% |47, 54, 60-61, 64, 98, 109, 115, 171, 187, 205, 230, 255, 260, 283 |
| OptiFEM/photothermal.py    |       66 |        5 |       18 |        5 |     88.10% |62, 69, 73, 101, 106 |
| OptiFEM/plotting.py        |      177 |      177 |       56 |        0 |      0.00% |     3-387 |
| OptiFEM/potential.py       |       32 |        6 |       14 |        7 |     71.74% |32, 35, 61, 65, 67-\>71, 69, 72 |
| OptiFEM/refinement.py      |       94 |        6 |       36 |        5 |     91.54% |26, 28, 42, 48, 61, 165 |
| OptiFEM/resonator.py       |      320 |       37 |       94 |       35 |     81.64% |47, 60, 71, 82, 85, 101, 104, 111, 115, 117-122, 128, 153, 180, 182, 197, 206, 214, 225, 228, 254, 258, 278, 285, 312, 335, 351, 357, 385, 388-\>403, 404, 407-\>409, 418, 455, 485, 491 |
| OptiFEM/ring.py            |       83 |        5 |       16 |        5 |     89.90% |53, 70, 89, 137, 143 |
| OptiFEM/scattering.py      |      177 |       10 |       52 |       10 |     91.27% |81, 83, 137, 214, 216, 221, 228, 239, 242, 248 |
| OptiFEM/schwarz.py         |       66 |       11 |       28 |        9 |     78.72% |28, 31, 41, 75, 78, 88, 93-95, 101, 103 |
| OptiFEM/solvers.py         |      151 |        9 |       62 |       11 |     90.61% |64, 177, 264, 298-\>334, 322-\>324, 431, 433, 464, 466, 475, 484 |
| OptiFEM/space.py           |      500 |       32 |      184 |       34 |     90.35% |14, 111, 184, 224, 234, 248, 263, 323, 408, 429, 435, 584, 606, 636, 682, 684, 770, 773, 779, 783, 792, 800, 817-819, 831, 870, 872, 879-\>881, 881-\>876, 902, 966, 976, 979, 983 |
| OptiFEM/symmetry.py        |       80 |        2 |       22 |        2 |     96.08% |   48, 108 |
| OptiFEM/tracking.py        |      115 |        9 |       42 |        6 |     90.45% |62-63, 71-72, 111, 120, 138, 145, 153 |
| OptiFEM/transport.py       |       36 |        5 |       12 |        5 |     79.17% |28, 32, 67, 69, 77 |
| OptiFEM/verification.py    |       61 |        2 |       18 |        1 |     96.20% |    99-100 |
| OptiFEM/waveguide.py       |      343 |       29 |      148 |       22 |     88.80% |53, 57, 67, 97, 105, 113, 116, 125, 184-192, 213, 230, 242, 251, 256, 305, 310, 333, 334-\>336, 390, 395, 440, 456, 468 |
| **TOTAL**                  | **5859** |  **904** | **2110** |  **406** | **80.85%** |           |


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