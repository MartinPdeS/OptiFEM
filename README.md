# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                         |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|----------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py      |       54 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/\_dispersion.py      |       48 |        1 |        8 |        1 |     96.43% |        27 |
| OptiFEM/\_edge\_system.py    |       29 |        2 |       16 |        2 |     91.11% |    60, 99 |
| OptiFEM/auxiliary.py         |       62 |        4 |       14 |        2 |     92.11% |28-29, 62, 91 |
| OptiFEM/backends.py          |      162 |       24 |       76 |       15 |     81.09% |19-28, 46, 87, 93, 101, 103-104, 106-107, 130, 132, 141, 153-\>151, 172, 193-\>180, 195, 199, 205 |
| OptiFEM/bands3d.py           |       77 |        2 |       26 |        2 |     96.12% |    53, 75 |
| OptiFEM/box\_solver.py       |       80 |        2 |       30 |        2 |     96.36% |   67, 109 |
| OptiFEM/cad.py               |      134 |      126 |       74 |        0 |      3.85% |40-118, 139-174, 212-213, 234-248 |
| OptiFEM/contact.py           |      131 |      126 |       52 |        0 |      2.73% |    38-170 |
| OptiFEM/continuation.py      |       93 |       12 |       34 |       10 |     82.68% |37, 77, 79, 83, 88, 118-119, 125-126, 130, 138-139, 146-\>150 |
| OptiFEM/continuum.py         |      222 |       31 |       82 |       22 |     81.25% |42, 45, 60, 94, 98, 116, 122, 165-168, 172, 175, 178, 233, 237, 248, 255, 259, 265, 272-273, 281, 284-288, 308, 344, 373 |
| OptiFEM/core/\_\_init\_\_.py |        0 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/core/arrays.py       |       29 |        1 |       12 |        1 |     95.12% |        11 |
| OptiFEM/core/geometry.py     |      395 |      363 |      212 |        0 |      5.27% |25-27, 31-54, 58-61, 65-74, 78-79, 83-84, 88, 92, 96-100, 104-113, 117-120, 129-160, 181-216, 234-253, 265-285, 289-292, 311-318, 335-338, 342-354, 358-361, 365-370, 374-379, 395-403, 427-459, 467-479, 518-615 |
| OptiFEM/core/operators.py    |      347 |       24 |      146 |       26 |     89.86% |76, 149, 189, 199, 213, 228, 275, 277, 363, 366, 372, 376, 385, 393, 410-412, 424, 463, 465, 472-\>474, 474-\>469, 495, 559, 569, 572, 576 |
| OptiFEM/core/planar.py       |      127 |       16 |       60 |       16 |     82.89% |13, 16, 36, 43, 49-50, 53, 60, 64, 92, 95, 114, 145, 147-\>191, 150, 155-\>161, 176, 186 |
| OptiFEM/core/tetrahedra.py   |      346 |      197 |      146 |       23 |     37.40% |26, 28, 31, 43-60, 125-142, 154, 172, 185, 195, 200-201, 220-242, 252, 255, 289, 291, 293, 300-306, 312, 318-\>337, 329, 358-375, 392-418, 439-466, 496, 498, 500, 511, 517-\>519, 524-561 |
| OptiFEM/coupling.py          |      245 |       24 |      116 |       20 |     87.81% |75, 98, 106, 113, 152, 155, 161, 189, 192, 196, 205-\>207, 248, 250, 254, 258, 262, 283, 311-312, 357, 363, 368-370, 379 |
| OptiFEM/design.py            |      146 |       22 |       64 |       17 |     80.48% |61, 133, 136, 141, 148, 159-161, 166-167, 173-\>175, 176, 183, 230, 232, 235, 238, 243, 252-254, 264, 281 |
| OptiFEM/devices.py           |      118 |       12 |       44 |       12 |     85.19% |30, 55, 57, 81, 113, 130, 135, 169, 173, 176, 205, 207 |
| OptiFEM/distributed.py       |      212 |      148 |      108 |        6 |     26.88% |27, 34, 44, 78, 83, 96, 152-307 |
| OptiFEM/electromagnetics.py  |        5 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/electrostatics.py    |        2 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/eme.py               |       71 |        5 |       20 |        5 |     89.01% |77, 82, 84, 87, 94 |
| OptiFEM/engineering.py       |      151 |       12 |       48 |       12 |     87.94% |22, 24, 35, 45, 61, 92, 113, 116, 145, 153, 182, 203 |
| OptiFEM/envelope.py          |       25 |        3 |       12 |        3 |     83.78% |38, 42, 55 |
| OptiFEM/equations.py         |       88 |       13 |       40 |        9 |     82.81% |34, 41, 44-45, 47, 57, 68-69, 81, 83, 97-98, 129, 144-\>142 |
| OptiFEM/evolution.py         |      131 |       11 |       56 |       12 |     87.70% |86, 96, 104, 106, 112, 128, 145, 151, 171-\>173, 185, 205, 240 |
| OptiFEM/experiments.py       |       40 |        4 |       30 |        4 |     88.57% |33, 35, 45, 76 |
| OptiFEM/feedback.py          |       31 |        2 |       10 |        2 |     90.24% |    47, 50 |
| OptiFEM/flowcell.py          |      353 |       31 |      126 |       30 |     86.85% |65, 67, 71, 85, 88, 93, 95-97, 110, 138, 161, 175, 212, 265, 296, 305, 341, 345, 347, 352, 361, 369, 394, 435, 438, 448, 454-\>457, 460, 488, 511, 556 |
| OptiFEM/fluidics.py          |      237 |       31 |       88 |       32 |     80.62% |73, 77, 80, 97, 108, 114, 146, 148, 153, 196, 198, 202, 227, 230, 256, 259, 263, 268, 296, 302, 306, 348, 351, 353, 358, 383, 410, 415, 419, 422, 440-\>442, 444 |
| OptiFEM/focusing.py          |       93 |        4 |       22 |        5 |     92.17% |33, 108, 118-\>122, 169, 174 |
| OptiFEM/forms.py             |      111 |        8 |       36 |        8 |     89.12% |20, 44, 62, 80, 99, 120, 140, 162 |
| OptiFEM/fullwave.py          |      253 |       10 |       86 |       12 |     93.51% |73, 133, 139-\>143, 141-\>143, 291, 305, 308, 328, 378, 404, 408, 456 |
| OptiFEM/geometries.py        |      172 |       18 |       62 |       18 |     84.62% |31, 65, 88, 101, 104, 127, 134, 156, 159, 175, 187, 201, 221, 234, 255, 260, 272, 294 |
| OptiFEM/interfaces.py        |      153 |       14 |       44 |       15 |     85.28% |45, 51, 54, 61-\>60, 66, 81, 83, 119, 128, 141, 173, 179, 205, 223, 227 |
| OptiFEM/inverse\_design.py   |      146 |       11 |       68 |       16 |     87.38% |61, 63, 65, 67, 81, 83-\>exit, 118, 130, 159-\>161, 161-\>163, 188, 190, 193-\>196, 212, 216-\>233, 232 |
| OptiFEM/laboratory.py        |      554 |        7 |       98 |        8 |     97.70% |63-\>65, 76, 191, 353, 358, 559, 712, 1026 |
| OptiFEM/material\_design.py  |       43 |        3 |       12 |        3 |     89.09% |58, 61, 69 |
| OptiFEM/materials.py         |       70 |        7 |       26 |        6 |     86.46% |28, 35, 37-38, 75, 136, 140 |
| OptiFEM/maxwell.py           |      231 |       21 |      106 |       19 |     88.13% |148, 151, 155, 195, 198, 201, 204, 239, 244, 259, 298-299, 328, 341, 347, 359, 374, 447, 449, 453, 456 |
| OptiFEM/mechanics.py         |      235 |       21 |       74 |       21 |     86.41% |45, 57, 61, 109, 112, 118, 135, 143, 153, 185, 210, 214, 237, 252, 278, 285, 313, 319, 333, 372-374 |
| OptiFEM/meshes.py            |      246 |       44 |       98 |       21 |     76.45% |37, 39, 73, 76, 78, 126-139, 156, 174, 193, 210, 351, 361, 446, 478, 499-\>507, 541, 578, 584, 591, 614-622, 649, 662, 666, 670 |
| OptiFEM/mixed.py             |      149 |        4 |       54 |        3 |     96.55% |72, 202, 235-236 |
| OptiFEM/multigrid.py         |       91 |       11 |       34 |       11 |     82.40% |36, 41, 50, 65, 85, 112, 119, 122, 139, 147-148 |
| OptiFEM/multiphysics.py      |      280 |       42 |      116 |       21 |     81.57% |39, 66, 67-\>exit, 149, 156, 163, 189-210, 237, 259, 281, 303, 308, 332, 370, 373, 377-381, 385, 387-\>389, 390, 393, 397, 509 |
| OptiFEM/optimization.py      |      127 |       14 |       54 |       14 |     84.53% |33, 36, 39, 95, 100, 102, 150, 158-159, 162-\>165, 193, 198, 201, 240, 245 |
| OptiFEM/photonics.py         |      204 |       16 |       66 |       15 |     88.52% |76, 100, 107, 113-114, 117, 151, 162, 168, 224, 240, 258, 283, 308, 313, 341 |
| OptiFEM/photothermal.py      |       87 |        7 |       28 |        7 |     87.83% |71, 78, 82, 108, 116, 124, 129 |
| OptiFEM/plotting.py          |      177 |      177 |       56 |        0 |      0.00% |     3-387 |
| OptiFEM/polarimetry.py       |       29 |        1 |        6 |        1 |     94.29% |        48 |
| OptiFEM/potential.py         |       54 |        8 |       20 |        8 |     78.38% |34, 37, 63, 67, 71, 74, 105, 122 |
| OptiFEM/refinement.py        |      203 |       15 |       68 |       16 |     88.56% |28, 30, 44, 50, 63, 167, 224-\>226, 229, 236-\>257, 249-250, 254-\>236, 263, 267, 324, 326, 331, 347 |
| OptiFEM/resonator.py         |      392 |       45 |      116 |       43 |     81.89% |48, 61, 72, 83, 86, 102, 105, 112, 116, 118-123, 129, 154, 181, 183, 198, 207, 215, 236, 248, 251, 277, 281, 301, 308, 335, 360, 367, 396, 417, 424, 453, 456-\>471, 472, 475-\>477, 487-\>500, 503, 510, 517-518, 521, 532, 573, 603, 609 |
| OptiFEM/ring.py              |       95 |        5 |       18 |        5 |     91.15% |54, 71, 118, 169, 175 |
| OptiFEM/scattering.py        |      258 |       15 |       80 |       16 |     90.83% |83, 85, 88, 146, 148, 202, 212, 219, 311, 313, 320, 323, 333, 337, 449, 461-\>470 |
| OptiFEM/schwarz.py           |       67 |       11 |       28 |        9 |     78.95% |29, 32, 42, 76, 79, 89, 94-96, 102, 104 |
| OptiFEM/solvers.py           |      153 |        9 |       62 |       11 |     90.70% |66, 179, 266, 300-\>336, 324-\>326, 433, 435, 466, 468, 477, 486 |
| OptiFEM/space.py             |      136 |        6 |       26 |        6 |     92.59% |39, 124, 145, 151, 300, 322 |
| OptiFEM/symmetry.py          |       81 |        2 |       22 |        2 |     96.12% |   49, 109 |
| OptiFEM/thermal.py           |        4 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/time\_domain.py      |       51 |        7 |       30 |        9 |     80.25% |43-\>45, 46, 53, 58, 61, 63, 69, 86-\>73, 89 |
| OptiFEM/tracking.py          |      169 |       11 |       58 |        8 |     91.63% |59-60, 68-69, 109, 121, 129, 151, 158, 212, 214 |
| OptiFEM/transport.py         |       37 |        5 |       12 |        5 |     79.59% |29, 33, 68, 70, 78 |
| OptiFEM/vector\_modes.py     |      215 |       14 |       66 |       12 |     90.75% |87, 95, 117-119, 182, 184, 199, 218, 242, 252, 294, 331, 411, 433 |
| OptiFEM/verification.py      |      234 |       23 |      106 |       23 |     86.47% |48, 50, 119, 122, 145-146, 211, 213, 270, 273, 275, 277, 279, 286-\>353, 290-291, 316, 354, 381, 417, 419, 436, 464, 466, 471-\>473 |
| OptiFEM/wake.py              |      167 |       13 |       64 |       16 |     87.45% |76, 135, 137, 140, 143, 146-147, 156-\>158, 164-\>167, 175-\>167, 182, 196, 199, 202, 218-\>254, 222, 229 |
| OptiFEM/waveguide.py         |      397 |       34 |      182 |       28 |     88.60% |56, 60, 70, 100, 108, 116, 119, 128, 187-195, 216, 234, 246, 257, 262, 345, 350, 355, 359, 362, 376-\>382, 378, 383, 411, 471, 476, 506-\>510, 532, 548, 560 |
| OptiFEM/workflows.py         |      111 |       36 |       48 |       11 |     64.15% |30, 33, 58, 66, 74, 94-101, 105-124, 138, 141, 142-\>146, 144, 155, 163-\>165 |
| **TOTAL**                    | **10466** | **1948** | **3902** |  **738** | **76.99%** |           |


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