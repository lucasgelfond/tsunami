<p align="center">
  <img alt="tsunami" src="web/demo/assets/hero-banner.svg" width="320">
</p>

Tsunami is an inference engine for the edge: WebGPU, WebNN, iOS/CoreML. It’s built as a set of alternative backends for [Magnitude](https://github.com/magnitudedev/magnitude), an existing local inference product that has excellent handling of MoE streaming, memory planning on light hardware, and existing/mature handling of GGUFs, tokenization, and a variety of model families. Tsunami also lets you run just drafters on other hardware (i.e. the Apple Neural Engine).

Tsunami builds on Magnitude’s `seismic` runtime, and our backends mirror the interfaces it defines upstream. We try not to vendor too much code and use as much upstream as we can, providing new backends and a few relevant speedups (which we plan to upstream!).

Examples of a WebGPU/WebNN implementations are in the `web` folder.

<p align="center">
  <a href="web/demo/lfm3-comparison.mp4">
    <img alt="LFM 3 1.7B 2-stream 3-way comparison: ONNX Runtime vs Tsunami WebGPU drafter vs Tsunami WebNN drafter" src="web/demo/assets/lfm3-comparison.webp" width="760">
  </a>
</p>

I’m also close to releasing an iOS app that will live in `iOS`.

<p align="center">
  <a href="web/demo/IMG_2603_square_hdr.mp4">
    <img alt="Tsunami on iPhone writing a playable ski game in airplane mode" src="web/demo/assets/IMG_2603_square.webp" width="480">
  </a>
</p>
