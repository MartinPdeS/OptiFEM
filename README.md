# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                            |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|-------------------------------- | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py         |       54 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/\_dispersion.py         |       48 |        1 |        8 |        1 |     96.43% |        27 |
| OptiFEM/\_edge\_system.py       |       29 |        2 |       16 |        2 |     91.11% |    60, 99 |
| OptiFEM/absorption.py           |       46 |        3 |       18 |        3 |     90.62% |27, 54, 62 |
| OptiFEM/adaptive\_fiber.py      |       87 |        4 |       26 |        4 |     92.92% |65, 68, 109, 134 |
| OptiFEM/adaptive\_thermal.py    |      101 |       10 |       36 |        5 |     89.05% |78, 92, 102-\>exit, 117-118, 125, 133, 135-136, 165-166 |
| OptiFEM/auxiliary.py            |       62 |        4 |       14 |        2 |     92.11% |28-29, 62, 91 |
| OptiFEM/backends.py             |      162 |       24 |       76 |       15 |     81.09% |19-28, 46, 87, 93, 101, 103-104, 106-107, 130, 132, 141, 153-\>151, 172, 193-\>180, 195, 199, 205 |
| OptiFEM/bands3d.py              |       77 |        2 |       26 |        2 |     96.12% |    53, 75 |
| OptiFEM/box\_solver.py          |       80 |        2 |       30 |        2 |     96.36% |   67, 109 |
| OptiFEM/cad.py                  |      134 |      126 |       74 |        0 |      3.85% |40-118, 139-174, 214-215, 236-250 |
| OptiFEM/cad\_blocks.py          |       82 |       70 |       44 |        0 |      9.52% |25-30, 34-48, 58-106 |
| OptiFEM/cad\_bounds.py          |      147 |      132 |       62 |        0 |      7.18% |23-24, 29-64, 69-81, 86-123, 127, 132-134, 138-140, 154-205 |
| OptiFEM/cad\_conduction.py      |       72 |        5 |       30 |        5 |     90.20% |53, 74, 89, 92, 97 |
| OptiFEM/cad\_contacts.py        |       81 |       67 |       34 |        0 |     12.17% |22, 28-51, 59-80, 86-108 |
| OptiFEM/cad\_curved.py          |       60 |       50 |       26 |        0 |     11.63% |     33-85 |
| OptiFEM/cad\_import.py          |      133 |      118 |       64 |        0 |      7.61% |27-40, 44-108, 114-139, 151-177 |
| OptiFEM/cad\_projection.py      |      130 |      124 |       54 |        0 |      3.26% |7-53, 58-74, 79-85, 94-131, 141-164 |
| OptiFEM/cad\_repair.py          |      230 |      209 |      116 |        0 |      6.07% |32-46, 50-63, 68-86, 90-107, 111-154, 159-190, 194-196, 200-232, 244-287 |
| OptiFEM/cad\_selections.py      |      138 |      126 |       78 |        0 |      5.56% |13, 17, 27-49, 53-82, 86-100, 105-150, 160-185 |
| OptiFEM/cad\_verification.py    |      418 |      384 |      218 |        0 |      5.35% |46-82, 93-95, 101-145, 189-303, 319-325, 351-450, 488-617 |
| OptiFEM/constrained\_quality.py |       31 |        3 |       10 |        3 |     85.37% |39, 42, 44 |
| OptiFEM/contact.py              |      131 |      126 |       52 |        0 |      2.73% |    38-170 |
| OptiFEM/continuation.py         |       93 |       12 |       34 |       10 |     82.68% |37, 77, 79, 83, 88, 118-119, 125-126, 130, 138-139, 146-\>150 |
| OptiFEM/continuum.py            |      239 |       28 |       90 |       23 |     83.89% |42, 45, 60, 94, 98, 116, 122, 165-168, 172, 175, 181, 189, 248, 252, 263, 270, 274, 280, 287-288, 296, 302, 326, 367, 396 |
| OptiFEM/core/\_\_init\_\_.py    |        0 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/core/arrays.py          |       29 |        1 |       12 |        1 |     95.12% |        11 |
| OptiFEM/core/geometry.py        |      447 |      414 |      240 |        0 |      4.80% |25-27, 31-54, 58-61, 65-74, 78-79, 83-84, 88, 92, 96-100, 104-113, 117-120, 129-160, 181-216, 234-253, 265-285, 289-292, 311-318, 335-338, 342-354, 358-361, 365-370, 374-379, 395-403, 427-459, 467-479, 488-517, 565-687 |
| OptiFEM/core/operators.py       |      347 |       24 |      146 |       26 |     89.86% |76, 149, 189, 199, 213, 228, 275, 277, 363, 366, 372, 376, 385, 393, 410-412, 424, 463, 465, 472-\>474, 474-\>469, 495, 559, 569, 572, 576 |
| OptiFEM/core/planar.py          |      127 |       16 |       60 |       16 |     82.89% |13, 16, 36, 43, 49-50, 53, 60, 64, 92, 95, 114, 145, 147-\>191, 150, 155-\>161, 176, 186 |
| OptiFEM/core/tetrahedra.py      |      485 |      242 |      208 |       40 |     44.59% |26, 28, 31, 44, 125-142, 154, 172, 185, 195, 200-201, 220-242, 252, 255, 289, 291, 293, 300-306, 316, 320, 334-\>362, 339, 342, 374, 377-\>384, 380, 383, 387, 396, 418-431, 447, 457-487, 497-519, 523, 525, 530, 534-\>exit, 537, 541, 544, 566-592, 613-640, 670, 672, 674, 685, 691-\>693, 698-735 |
| OptiFEM/coupling.py             |      294 |       24 |      138 |       20 |     89.81% |76, 99, 107, 114, 153, 156, 162, 190, 193, 197, 254, 261, 265, 269, 294, 324, 333-\>348, 371-372, 417, 423, 428-430, 439 |
| OptiFEM/curved\_blocks.py       |      144 |        6 |       54 |        6 |     93.94% |52, 99, 119, 160, 177, 194 |
| OptiFEM/design.py               |      146 |       22 |       64 |       17 |     80.48% |61, 133, 136, 141, 148, 159-161, 166-167, 173-\>175, 176, 183, 230, 232, 235, 238, 243, 252-254, 264, 281 |
| OptiFEM/device\_physics.py      |      219 |       24 |       96 |       25 |     84.44% |12, 18, 35, 37, 46, 52, 61, 72, 85, 99, 106, 142, 146, 154, 165, 185, 205, 207, 209, 221, 228, 239, 242, 282-\>279, 286 |
| OptiFEM/devices.py              |      118 |       12 |       44 |       12 |     85.19% |30, 55, 57, 81, 113, 130, 135, 169, 173, 176, 205, 207 |
| OptiFEM/distributed.py          |      212 |      148 |      108 |        6 |     26.88% |27, 34, 44, 78, 83, 96, 152-307 |
| OptiFEM/electromagnetics.py     |        5 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/electrostatics.py       |        2 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/eme.py                  |       71 |        5 |       20 |        5 |     89.01% |77, 82, 84, 87, 94 |
| OptiFEM/engineering.py          |      151 |       11 |       48 |       11 |     88.94% |22, 24, 35, 45, 61, 92, 113, 145, 153, 182, 203 |
| OptiFEM/envelope.py             |       25 |        3 |       12 |        3 |     83.78% |38, 42, 55 |
| OptiFEM/equations.py            |       88 |       13 |       40 |        9 |     82.81% |34, 41, 44-45, 47, 57, 68-69, 81, 83, 97-98, 129, 144-\>142 |
| OptiFEM/evolution.py            |      131 |       11 |       56 |       12 |     87.70% |86, 96, 104, 106, 112, 128, 145, 151, 171-\>173, 185, 205, 240 |
| OptiFEM/experiments.py          |       40 |        4 |       30 |        4 |     88.57% |33, 35, 45, 76 |
| OptiFEM/feedback.py             |       31 |        2 |       10 |        2 |     90.24% |    47, 50 |
| OptiFEM/field\_loads.py         |       96 |       13 |       32 |       11 |     79.69% |27, 32-34, 47, 49, 61, 89, 107, 110, 124, 145, 147 |
| OptiFEM/fitted\_fiber.py        |       83 |        7 |       32 |        7 |     87.83% |48, 64, 93, 101, 112, 116, 122 |
| OptiFEM/fitted\_spheres.py      |      103 |        8 |       34 |        8 |     88.32% |55, 77, 82, 90, 103, 105, 109, 137 |
| OptiFEM/flowcell.py             |      370 |       32 |      132 |       31 |     87.05% |65, 67, 71, 85, 88, 93, 95-97, 110, 138, 161, 175, 212, 272, 303, 322, 331, 367, 371, 373, 378, 387, 395, 420, 461, 464, 474, 480-\>483, 486, 514, 537, 582 |
| OptiFEM/fluidics.py             |      237 |       31 |       88 |       32 |     80.62% |73, 77, 80, 97, 108, 114, 146, 148, 153, 196, 198, 202, 227, 230, 256, 259, 263, 268, 296, 302, 306, 348, 351, 353, 358, 383, 410, 415, 419, 422, 440-\>442, 444 |
| OptiFEM/focusing.py             |       93 |        4 |       22 |        5 |     92.17% |33, 108, 118-\>122, 169, 174 |
| OptiFEM/forms.py                |      111 |        8 |       36 |        8 |     89.12% |20, 44, 62, 80, 99, 120, 140, 162 |
| OptiFEM/fullwave.py             |      253 |       10 |       86 |       12 |     93.51% |73, 133, 139-\>143, 141-\>143, 291, 305, 308, 328, 378, 404, 408, 456 |
| OptiFEM/geometries.py           |      172 |       18 |       62 |       18 |     84.62% |31, 65, 88, 101, 104, 127, 134, 156, 159, 175, 187, 201, 221, 234, 255, 260, 272, 294 |
| OptiFEM/hybrid.py               |      146 |        3 |       54 |        3 |     97.00% |37, 47, 142 |
| OptiFEM/hybrid\_quadratic.py    |      143 |        4 |       56 |        4 |     95.98% |69, 114, 124, 179 |
| OptiFEM/interfaces.py           |      153 |       14 |       44 |       15 |     85.28% |45, 51, 54, 61-\>60, 66, 81, 83, 119, 128, 141, 173, 179, 205, 223, 227 |
| OptiFEM/inverse\_design.py      |      168 |       13 |       74 |       16 |     88.02% |61, 63, 65, 67, 81, 118, 130, 159-\>161, 188, 190, 193-\>196, 212, 216-\>233, 232, 249, 258 |
| OptiFEM/laboratory.py           |      554 |        7 |       98 |        8 |     97.70% |63-\>65, 76, 191, 353, 358, 559, 712, 1026 |
| OptiFEM/layer\_mesh.py          |       82 |        0 |       36 |        0 |    100.00% |           |
| OptiFEM/material\_design.py     |       59 |        5 |       16 |        5 |     86.67% |63, 66, 75, 77, 117 |
| OptiFEM/materials.py            |       82 |        8 |       28 |        7 |     86.36% |28, 35, 37-38, 75, 136, 140, 166 |
| OptiFEM/maxwell.py              |      231 |       21 |      106 |       19 |     88.13% |148, 151, 155, 195, 198, 201, 204, 239, 244, 259, 298-299, 328, 341, 347, 359, 374, 447, 449, 453, 456 |
| OptiFEM/mechanics.py            |      245 |       22 |       82 |       22 |     86.54% |45, 57, 61, 113, 116, 122, 132, 149, 157, 167, 199, 224, 228, 251, 266, 292, 299, 327, 333, 347, 386-388 |
| OptiFEM/mesh\_checks.py         |      303 |       16 |      142 |       14 |     93.26% |12, 14, 38, 52, 58, 216, 218, 220, 226, 241, 262, 289, 305-306, 351, 385 |
| OptiFEM/meshes.py               |      260 |       47 |      106 |       23 |     76.50% |37, 39, 73, 76, 78, 126-139, 156, 174, 193, 210, 351, 361, 366, 371, 459, 466, 498, 561, 598, 604, 611, 634-642, 669, 682, 686, 690 |
| OptiFEM/metric\_blocks.py       |      170 |       14 |       76 |       14 |     88.62% |33, 44, 65, 117, 122, 142, 146, 152, 155, 179, 182, 205, 215, 223 |
| OptiFEM/mixed.py                |      161 |        5 |       60 |        4 |     95.93% |72, 205, 240-241, 256 |
| OptiFEM/multigrid.py            |       91 |       11 |       34 |       11 |     82.40% |36, 41, 50, 65, 85, 112, 119, 122, 139, 147-148 |
| OptiFEM/multiphysics.py         |      302 |       41 |      128 |       20 |     83.49% |39, 66, 67-\>exit, 149, 156, 163, 189-210, 237, 259, 281, 303, 332, 373, 376, 380-384, 388, 390-\>392, 393, 396, 400, 535 |
| OptiFEM/optical\_sizing.py      |      152 |       19 |       66 |       12 |     83.94% |63, 65-68, 70, 84, 93, 99, 109, 118, 170, 187-189, 199, 207, 214-215 |
| OptiFEM/optimization.py         |      127 |       14 |       54 |       14 |     84.53% |33, 36, 39, 95, 100, 102, 150, 158-159, 162-\>165, 193, 198, 201, 240, 245 |
| OptiFEM/photonics.py            |      204 |       16 |       66 |       15 |     88.52% |76, 100, 107, 113-114, 117, 151, 162, 168, 224, 240, 258, 283, 308, 313, 341 |
| OptiFEM/photothermal.py         |       87 |        7 |       28 |        7 |     87.83% |71, 78, 82, 108, 116, 124, 129 |
| OptiFEM/plotting.py             |      177 |      177 |       56 |        0 |      0.00% |     3-387 |
| OptiFEM/polarimetry.py          |       29 |        1 |        6 |        1 |     94.29% |        48 |
| OptiFEM/potential.py            |       54 |        8 |       20 |        8 |     78.38% |34, 37, 63, 67, 71, 74, 105, 122 |
| OptiFEM/predicates.py           |      179 |        3 |       72 |        3 |     97.61% |145, 179, 187 |
| OptiFEM/prism\_layers.py        |      154 |       14 |       72 |       14 |     87.61% |29, 46, 59, 72, 82, 85, 129, 142, 149, 162, 164, 172, 183, 194 |
| OptiFEM/probe\_refinement.py    |       75 |        4 |       28 |        5 |     91.26% |35, 41, 52, 77, 85-\>99 |
| OptiFEM/refinement.py           |      203 |       15 |       68 |       16 |     88.56% |28, 30, 44, 50, 63, 167, 224-\>226, 229, 236-\>257, 249-250, 254-\>236, 263, 267, 324, 326, 331, 347 |
| OptiFEM/resonator.py            |      434 |       49 |      142 |       47 |     82.64% |54, 67, 70, 81, 102, 115, 120, 129, 132, 148, 151, 158, 162, 164-169, 175, 200, 227, 229, 244, 253, 261, 282, 294, 297, 323, 327, 347, 354, 381, 406, 411, 442, 464, 471, 500, 503-\>518, 519, 522-\>524, 534-\>547, 550, 557, 564-565, 568, 579, 623, 653, 659 |
| OptiFEM/ring.py                 |       95 |        5 |       18 |        5 |     91.15% |54, 71, 118, 169, 175 |
| OptiFEM/ring\_adaptation.py     |      164 |        7 |       60 |        8 |     93.30% |50, 103, 113, 118, 125, 141, 144-\>146, 154 |
| OptiFEM/scattering.py           |      258 |       15 |       80 |       16 |     90.83% |83, 85, 88, 146, 148, 202, 212, 219, 311, 313, 320, 323, 333, 337, 449, 461-\>470 |
| OptiFEM/schwarz.py              |      114 |       10 |       52 |       10 |     87.95% |42, 45, 52, 64, 126-\>110, 130, 134, 141-\>170, 158-160, 168 |
| OptiFEM/selections.py           |      118 |        7 |       52 |       10 |     90.00% |16, 49, 62, 88, 116, 126, 142 |
| OptiFEM/solvers.py              |      153 |        9 |       62 |       11 |     90.70% |66, 179, 266, 300-\>336, 324-\>326, 433, 435, 466, 468, 477, 486 |
| OptiFEM/space.py                |      136 |        6 |       26 |        6 |     92.59% |39, 124, 145, 151, 300, 322 |
| OptiFEM/spatial\_metric.py      |       34 |        1 |       10 |        1 |     95.45% |        63 |
| OptiFEM/swept\_mesh.py          |       41 |        2 |       14 |        2 |     92.73% |    37, 61 |
| OptiFEM/symmetry.py             |       81 |        2 |       22 |        2 |     96.12% |   49, 109 |
| OptiFEM/thermal.py              |        4 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/thermal\_refinement.py  |       69 |        4 |       24 |        5 |     90.32% |44, 56, 68, 93-\>100, 103 |
| OptiFEM/time\_domain.py         |       51 |        7 |       30 |        9 |     80.25% |43-\>45, 46, 53, 58, 61, 63, 69, 86-\>73, 89 |
| OptiFEM/topology.py             |       74 |        5 |       26 |        5 |     90.00% |20, 23, 53, 66, 71 |
| OptiFEM/tracking.py             |      169 |       11 |       58 |        8 |     91.63% |59-60, 68-69, 109, 121, 129, 151, 158, 212, 214 |
| OptiFEM/transport.py            |       37 |        5 |       12 |        5 |     79.59% |29, 33, 68, 70, 78 |
| OptiFEM/vector\_modes.py        |      215 |       14 |       66 |       12 |     90.75% |87, 95, 117-119, 182, 184, 199, 218, 242, 252, 294, 331, 411, 433 |
| OptiFEM/verification.py         |      234 |       23 |      106 |       23 |     86.47% |48, 50, 119, 122, 145-146, 211, 213, 270, 273, 275, 277, 279, 286-\>353, 290-291, 316, 354, 381, 417, 419, 436, 464, 466, 471-\>473 |
| OptiFEM/wake.py                 |      167 |       13 |       64 |       16 |     87.45% |76, 135, 137, 140, 143, 146-147, 156-\>158, 164-\>167, 175-\>167, 182, 196, 199, 202, 218-\>254, 222, 229 |
| OptiFEM/waveguide.py            |      397 |       34 |      182 |       28 |     88.60% |56, 60, 70, 100, 108, 116, 119, 128, 187-195, 216, 234, 246, 257, 262, 345, 350, 355, 359, 362, 376-\>382, 378, 383, 411, 471, 476, 506-\>510, 532, 548, 560 |
| OptiFEM/workflows.py            |      164 |       41 |       76 |       16 |     72.08% |30, 33, 58, 66, 74, 94-101, 105-124, 138, 141, 142-\>146, 144, 155, 163-\>165, 192, 195, 222, 235, 242 |
| **TOTAL**                       | **15295** | **3524** | **6004** |  **949** | **72.60%** |           |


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