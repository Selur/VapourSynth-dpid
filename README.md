# VapourSynth-dpid
Copyright© 2019 WolframRhodium

Rapid, Detail-Preserving Image Downscaler for VapourSynth

## Description

[dpid](http://www.gcc.tu-darmstadt.de/home/proj/dpid/) is an algorithm that preserves visually important details in downscaled images and is especially suited for large downscaling factors.

It acts like a convolutional filter where input pixels contribute more to the output image the more their color deviates from their local neighborhood, which preserves visually important details.

## Supported Formats

sample type & bps: RGB/YUV/GRAY 8-16 bit integer or floating point.

## Usage

```python
dpid.Dpid(clip clip[, int width=0, int height=0, float lambda=1.0, float[] src_left=0, float[] src_top=0, bool read_chromaloc=True, int opt=-1])
```

- clip:

    The input clip.

- width & height: (Default: clip.width / clip.height)

    The width and height of the output clip. 

    One of which can be 0, and the downscaling will keep the aspect ratio.

- lambda: (Default: 1.0)

    The power factor of range kernel. 

    It can be used to tune the amplification of the weights of pixels that represent detail—from a box filter over an emphasis of distinct pixels towards a selection of only the most distinct pixels. 

    This parameter happens to be a python keyword, so you may need to refer to the [doc](http://www.vapoursynth.com/doc/pythonreference.html#python-keywords-as-filter-arguments).

- src_left, src_top: (Default: 0)

    Used to select the source region of the input to use. 

    They can be arrays to specify different shifting for each plane. The last value is used for the unspecified planes.

    Only the first value in the array is passed to `resize.Bilinear()`, i.e.

    ```Python3
    clip = core.dpid.Dpid(src, width, height, lambda_, src_lefts, src_tops)
    ```

    is equivalent to

    ```Python3
    down = core.resize.Bilinear(
        src, width, height, 
        src_left=src_lefts[0], src_top=src_tops[0])

    clip = core.dpid.DpidRaw(src, down, lambda_, src_lefts, src_tops)
    ```

- read_chromaloc: (Default: True)

    Whether to read `_ChromaLocation` property.

- opt: (Default: -1)

    Instruction set: -1 = best available, 0 = C++, 1 = SSE2, 2 = AVX2, 3 = NEON. All give the same output; an instruction set the CPU or build lacks is an error.

---

```python
dpid.DpidRaw(clip clip[, clip clip2, float lambda=1.0, float[] src_left=0, float[] src_top=0, bool read_chromaloc=True, int[] planes=[0, 1, 2], int opt=-1])
```

- clip:
    (Same as `dpid.Dpid()`)

- clip2:

    User-defined downsampled clip. 

    Should be of the same format and number of frames as `clip`.

- lambda: (Default: 1.0)

    (Same as `dpid.Dpid()`)

- src_left, src_top: (Default: 0)

    Used to select the source region of the input to use. 

    It can also be used to shift the image.

- read_chromaloc: (Default: True)

    (Same as `dpid.Dpid()`)

- planes: (Default: [0, 1, 2])

    Sets which planes will be processed. 

    Any unprocessed planes will be simply copied from `clip2`.

- opt: (Default: -1)

    (Same as `dpid.Dpid()`)

## Fork changes (Selur/VapourSynth-dpid)

- VapourSynth API 4 (`VapourSynthPluginInit2`), plugin version 8.2; arguments and results unchanged (8.2 adds `opt`).
- Meson build at the top level with vendored API 4 headers (`include/vapoursynth`), used when no system headers are found.
- meson-python wheels for Windows x64, Linux x86_64 and macOS arm64; the wheel puts the plugin into `site-packages/vapoursynth/plugins`:

    ```
    pip install .
    ```

- SSE2, AVX2 and NEON kernels, chosen at runtime (`opt`). Each lane computes one output pixel with the operations of the C++ path in the same order, so every instruction set gives the same bytes. For integer input the range kernel `pow(distance, lambda)` comes from a table: the distance is always a multiple of 1/16.
- Built with `-ffp-contract=off`: GCC and Clang no longer fuse multiply and add, so Linux and macOS give the same output as Windows except where the C library's `pow` differs (lambda other than 1).
- `test/test_dpid.py` compares the output with a Python reference of the algorithm (float rounding of different compilers may differ by one step) and every available instruction set with `opt=0`.
