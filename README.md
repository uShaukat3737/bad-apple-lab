# bad-apple-lab

A small neural network trained so that it *is* the Bad Apple!! video. Instead of storing frames, it stores a
32-number code per frame and a decoder that turns each code into a 128×96 black-and-white image. Quantized to
int8, the whole video is a **201 KB** file that a browser can decode live, frame by frame, on the visitor's device.

This repo holds the training and measurement side. The browser player lives on my portfolio.

## How it works

- **Frames:** the source video is read at every 2nd frame (12 fps, 3,889 frames), resized with area averaging
  and thresholded to 0/1.
- **Auto-decoder:** every frame gets a learned latent vector. A shared decoder (Linear → ConvTranspose2d stages
  with ReLU, logits out) turns a latent into a frame. Latents and decoder weights train together with BCE loss
  (Adam, Apple MPS).
- **int8 export:** symmetric per-channel int8 for weights and latents, per-tensor for biases. The browser file
  is `b"BAPL"`, a JSON header and the int8 tensors (format in `export.py`). Test vectors (decoded logits for a
  few frames) let the JavaScript port prove it matches PyTorch.
- **Polarity:** Bad Apple swaps between dark figures on white and white figures on black. The header lists the
  frame ranges with a dark background (judged from the frame's border, with a 25%/75% band so borderline frames
  don't flicker), so a player can always draw the character as the lit part.
- **Baseline:** a lossless XOR-with-previous-frame + run-length + zlib codec, so the network has an honest
  number to beat.

## Results

All numbers come from `results/*.json`. IoU is mean intersection-over-union of the white pixels per frame,
after thresholding the output.

### Chosen model: `lat32_128` (128×96)

| | |
|---|---|
| Latent per frame | 32 |
| Decoder params | 77,497 |
| Latent values | 124,448 |
| Training time (M1, MPS, 2,000 epochs) | 1,647 s |
| fp32 IoU / pixel accuracy | 0.9763 / 0.9919 |
| fp32 size | 807,780 B |
| **int8 file** | **206,177 B** |
| **int8 IoU** | **0.9731** |
| Lossless XOR+RLE+zlib baseline | 729,747 B |
| Decode speed, M1 CPU (batch 1) | 3,351 fps |
| Decode speed, M1 MPS (batch 1) | 494 fps |

The int8 network is about 28% of the lossless baseline's size. It is lossy (IoU 0.973), so this is a
trade, not a free win. The GPU is slower than the CPU here: at batch 1 the model is too small to cover MPS
launch overhead.

![decoded vs original, lat32_128](results/preview_lat32_128.png)

### Capacity sweep at 64×48

| Run | Latent | Decoder stages | Decoder params | fp32 IoU | int8 file | int8 IoU |
|---|---|---|---|---|---|---|
| base | 16 | 32,16,8,1 | 36,505 | 0.9565 | 101,053 B | 0.9511 |
| wide | 16 | 64,32,16,1 | 93,489 | 0.9767 | 158,581 B | 0.9692 |
| grid2 | 24 (2×2 grid) | 64,32,16,1 | 43,377 | 0.9544 | 140,805 B | 0.9411 |
| lat32 | 32 | 32,16,8,1 | 61,081 | 0.9823 | 188,573 B | 0.9781 |

At this size the lossless baseline is 262,153 B. A bigger latent per frame (lat32) helped more per KB than a
wider decoder (wide). Giving each frame a small spatial grid of latents (grid2) did worse than both.

### What didn't work

- **Per-tensor int8:** the first export used one scale per tensor and dropped `base` from 0.9565 to 0.9314 IoU
  (commit e50c72c). Per-channel scales brought it to 0.9511 for a ~1 KB larger file.
- **grid2:** spatial latents cost more bytes and scored lowest of the sweep.
- **Fine detail:** the decoder rounds off thin features. In the preview above, wing spikes and jagged hair
  edges come out smooth, and a 1-pixel horizontal bar (last frame) disappears.

## Reproduce

Needs Python 3.11 with `torch`, `numpy` and `opencv-python`, and your own copy of the video.

```sh
python extract.py path/to/bad_apple.mp4 128x96   # data/frames_128x96.npy (git-ignored)
python codec.py 128x96                           # results/baseline_128x96.json
python train.py lat32_128 --latent 32 --up 32,32,16,8,1 --size 128x96 --epochs 2000
python export.py lat32_128                       # artifacts/lat32_128.bin + test vectors + quantize results
python bench.py lat32_128                        # results/bench_lat32_128.json
python preview.py lat32_128                      # results/preview_lat32_128.png
python -m unittest                               # tests
```

## Credits

Bad Apple!! is by Alstroemeria Records (arrangement of ZUN's Touhou song), sung by nomico; the shadow-art
video is by Anira. The video and its frames are **not** included in this repo. Bring your own copy to train.
