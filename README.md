# ascii-scenes

Small animated ASCII scenes that play in your terminal, written in plain Python with numpy.

- `globe.py`: a snow globe. Every character fires a ray into a little 3D scene: glass that reflects and bends light, a wooden stand, a turning Christmas tree with baubles and fairy lights, and snow that swirls each time the globe is shaken.
- `tree.py`: a glowing Christmas tree with twinkling lights and falling snow.
- `gnarp.py`: gnarp gnarp, the green alien cat meme. A map of letters lands, lights up by how dense each letter is, then a paint bucket pours the room colour in from the edges and lime from his nose. It reads `gnarp.txt`, so keep the two together.

## Run

```
pip install numpy
python globe.py
python tree.py
python gnarp.py
```

Press Ctrl+C to quit. Use a terminal with 24-bit colour (most are). The scene fits your window, so a bigger window shows more detail.

These come from [Afterglow](https://github.com/wajenaqv/afterglow), live ASCII wallpapers for Windows & macOS.
