<p align="center">
  <img alt="tsunami" src="web/demo/assets/hero-banner.svg" width="320">
</p>

Tsunami is an inference engine for the edge: WebGPU, WebNN, iOS/CoreML. It’s built as a set of alternative backends for [Magnitude](https://github.com/magnitudedev/magnitude), an existing local inference product that has excellent handling of MoE streaming, memory planning on light hardware, and existing/mature handling of GGUFs, tokenization, and a variety of model families.

Tsunami plugs into Magnitude’s `seismic` runtime, and each of our providers implements the `seismic-compat` API they define upstream. The goal here is to vendor as little code as possible and use as much upstream as we can, only providing new backends. To that end, there’s a handful of patches (see `patches`) on the source, but we plan to upstream these as PRs over time.

Examples of a WebGPU/WebNN implementations are in the `web` folder. I’m also close to releasing an iOS app that will live in `iOS`.

<p align="center">
  <a href="web/demo/IMG_2603_square_hdr.mp4">
    <img alt="Tsunami on iPhone writing a playable ski game in airplane mode" src="web/demo/assets/IMG_2603_square.gif" width="480">
  </a>
</p>

<p align="center">
  <a href="web/demo/lfm3-2stream-3way-comparison.mp4">
    <img alt="LFM 3 1.7B 2-stream 3-way comparison: ONNX Runtime vs Tsunami WebGPU drafter vs Tsunami WebNN drafter" src="web/demo/assets/demo-lfm3-preview.gif" width="760">
  </a>
</p>
