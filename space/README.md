---
title: FutbolEye
emoji: ⚽
colorFrom: blue
colorTo: yellow
sdk: static
license: agpl-3.0
short_description: Football clips with players, ball and possession marked
---

# FutbolEye demo

This page shows four short football clips analysed by
[FutbolEye](https://github.com/francoMarini/futbol-eye). The players, the referee and the ball are
marked on the video, and the teams are split by kit colour. Next to each clip you can read an
estimate of who had the ball and how long each track was visible.

The clips were processed ahead of time on a GitHub Actions runner without a GPU. The Space only
serves the results, so you cannot upload a video here. To analyse your own clip, run the Docker
image from the repository.

## Credits and licences

The four match videos are by NK Nafta 1903, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Each clip on the page links to its
source video. They were cut to short segments and re-encoded, the sound was removed and the
analysis was drawn on top.

The code is licensed under AGPL-3.0. That licence does not cover the videos, which stay under
CC BY 3.0.
