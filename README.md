<!-- PORTFOLIO_VISUAL_START -->
<p align="center">
  <img src="assets/portfolio-header.gif" width="960" alt="Satellite Change Captioning · Evaluate directional captions on dated image pairs and reversed controls.">
</p>
<!-- PORTFOLIO_VISUAL_END -->

# Satellite Change Captioning

Directional captions from satellite image pairs.

[Satellite imagery and pilot summary](assets/cover.webp)

## Results

3/6 correct across three SpaceNet 7 pairs and their reversed versions. Scores a more/fewer question with SmolVLM and places the answer in a sentence template. Reference directions come from annotated footprint counts. The six cases include three real image pairs and their reversed versions. [Recorded outputs](evidence/captions.json)

![Animated replay of actual pilot outputs](assets/demo.gif)

## Reproduce

Use Python 3.12. The initial checkpoint download is about 500 MB.

```bash
python -m pip install -r requirements.txt
python fetch.py
python run.py
```

See [data and model credits](DATA_SOURCES.md).
