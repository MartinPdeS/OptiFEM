# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                    |    Stmts |     Miss |   Branch |   BrPart |      Cover |   Missing |
|------------------------ | -------: | -------: | -------: | -------: | ---------: | --------: |
| OptiFEM/\_\_init\_\_.py |        8 |        0 |        0 |        0 |    100.00% |           |
| OptiFEM/forms.py        |       68 |        8 |       16 |        8 |     80.95% |19, 43, 61, 79, 98, 119, 139, 161 |
| OptiFEM/maxwell.py      |      241 |       17 |       68 |       18 |     88.67% |45, 52-\>59, 142, 164, 222, 224, 227, 232, 235, 251, 257, 328, 389, 401, 429, 467, 512, 515 |
| OptiFEM/meshes.py       |      142 |       43 |       56 |       10 |     65.15% |31, 33, 59, 62, 64, 111, 128, 269, 279, 364, 396-427, 450 |
| OptiFEM/plotting.py     |       84 |       84 |       26 |        0 |      0.00% |     3-216 |
| OptiFEM/refinement.py   |       94 |        6 |       36 |        5 |     91.54% |26, 28, 42, 48, 61, 165 |
| OptiFEM/solvers.py      |      120 |        5 |       48 |        7 |     92.86% |58, 162, 249, 283-\>319, 307-\>309, 411, 413 |
| OptiFEM/space.py        |      414 |       26 |      144 |       26 |     90.68% |12, 101, 166, 206, 216, 230, 245, 305, 390, 509, 531, 561, 606, 651, 657, 660, 666, 671, 681-683, 695, 726, 788, 802, 805, 809 |
| **TOTAL**               | **1171** |  **189** |  **394** |   **74** | **80.51%** |           |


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