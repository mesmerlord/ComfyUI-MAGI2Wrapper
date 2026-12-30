# ComfyUI-MAGI2Wrapper

Run [Sand AI’s full 482B MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on one GPU with weights streamed from a local SSD. The nodes generate video and stereo audio together from a prompt or a first frame. The sampler reads packed experts directly, so you can keep the smaller checkpoint on disk.

**Experimental release.** All four checkpoints are complete. All 164 shard checksums have been checked against Hugging Face. Each format has passed a real mixture-of-experts layer test in this wrapper. All four formats have completed 16-step ComfyUI renders with sound.

[Installation](#get-started) · [Downloads and disk sizes](#model-files) · [Browse videos by quant and GPU](https://mesmer.tools/blog/magi-2)

## Choose a workflow

Pick your checkpoint and resolution in **Workflow → Browse Workflow Templates**, or save one of the JSON files below and drag it onto the canvas. Start with **480p** to use less memory. For a smaller test, try the 640 × 352 [text](examples/t2v.json) or [image](examples/i2v.json) starter.

| Checkpoint | 848 × 480 | 1280 × 720 |
| --- | --- | --- |
| INT4 ConvRot | [T2V](examples/MAGI-2_INT4-ConvRot_480p_T2V.json) · [I2V](examples/MAGI-2_INT4-ConvRot_480p_I2V.json) | [T2V](examples/MAGI-2_INT4-ConvRot_720p_T2V.json) · [I2V](examples/MAGI-2_INT4-ConvRot_720p_I2V.json) |
| NVFP4 | [T2V](examples/MAGI-2_NVFP4_480p_T2V.json) · [I2V](examples/MAGI-2_NVFP4_480p_I2V.json) | [T2V](examples/MAGI-2_NVFP4_720p_T2V.json) · [I2V](examples/MAGI-2_NVFP4_720p_I2V.json) |
| W4A8 ConvRot | [T2V](examples/MAGI-2_W4A8-ConvRot_480p_T2V.json) · [I2V](examples/MAGI-2_W4A8-ConvRot_480p_I2V.json) | [T2V](examples/MAGI-2_W4A8-ConvRot_720p_T2V.json) · [I2V](examples/MAGI-2_W4A8-ConvRot_720p_I2V.json) |
| INT8 ConvRot | [T2V](examples/MAGI-2_INT8-ConvRot_480p_T2V.json) · [I2V](examples/MAGI-2_INT8-ConvRot_480p_I2V.json) | [T2V](examples/MAGI-2_INT8-ConvRot_720p_T2V.json) · [I2V](examples/MAGI-2_INT8-ConvRot_720p_I2V.json) |

**T2V** starts from text. **I2V** also needs the Wan 2.2 VAE and a first frame. Copy [aviator.png](examples/media/aviator.png) into `ComfyUI/input/` or upload your own image in Load Image.

**Multi-GPU starters (2× / 4× / 8× GPUs):** [NVFP4 480p T2V Multi-GPU](examples/MAGI-2_NVFP4_480p_T2V_MultiGPU.json) · [INT8 ConvRot 720p T2V Multi-GPU](examples/MAGI-2_INT8-ConvRot_720p_T2V_MultiGPU.json) — see [Multi-GPU setup](#multi-gpu-2x-4x-8x) below.

All templates use automatic memory settings and 16 steps. A 5-second request at 12.5 fps produces 65 frames (5.2 seconds). For the HTTP API, use the matching `*_api.json` in [examples/api](examples/api/) as the `prompt` object.

[Writing an action prompt](examples/PROMPTS.md) · [Real desktop GPU timings](BENCHMARKS.md)

These are starter templates. For the exact settings behind a finished video, use its workflow in [Sample renders](#sample-renders). Each checkpoint has completed a 16-step ComfyUI render. The full set of template combinations was checked against the node definitions. Only selected combinations have been rendered on a GPU.

## Sample renders

[Filter all renders by quant, fps, GPU or resolution on Mesmer Tools](https://mesmer.tools/blog/magi-2). Each MP4 below includes stereo sound and its original ComfyUI workflow. Click a preview to open the full video with sound.

| [![Crossfire](examples/media/crossfire.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/crossfire.mp4)<br>**Crossfire** · Text to video · 10s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 51 min 35 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/crossfire.mp4) · [Workflow](examples/media/crossfire-workflow.json) · [API](examples/media/crossfire-api.json) | [![Vaultbreak](examples/media/vaultbreak.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/vaultbreak.mp4)<br>**Vaultbreak** · Text to video · 10s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 47 min 30 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/vaultbreak.mp4) · [Workflow](examples/media/vaultbreak-workflow.json) · [API](examples/media/vaultbreak-api.json) |
| :--- | :--- |
| [![Neon Rush](examples/media/neonrush.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/neonrush.mp4)<br>**Neon Rush** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 40 min 42 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/neonrush.mp4) · [Workflow](examples/media/neonrush-workflow.json) · [API](examples/media/neonrush-api.json) | [![Freight](examples/media/freight.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/freight.mp4)<br>**Freight** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 39 min 24 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/freight.mp4) · [Workflow](examples/media/freight-workflow.json) · [API](examples/media/freight-api.json) |
| [![Inferno](examples/media/inferno.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/inferno.mp4)<br>**Inferno** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 40 min 45 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/inferno.mp4) · [Workflow](examples/media/inferno-workflow.json) · [API](examples/media/inferno-api.json) | [![Express](examples/media/express25.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/express25.mp4)<br>**Express** · Text to video · 10s · 25 fps<br>INT8 ConvRot · 848 × 480 · 45 min 14 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/express25.mp4) · [Workflow](examples/media/express25-workflow.json) · [API](examples/media/express25-api.json) |

<details>
<summary>More examples of speech, movement, wildlife and sound</summary>

| [![Crashcut](examples/media/crashcut.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/crashcut.mp4)<br>**Crashcut** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 36 min 33 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/crashcut.mp4) · [Workflow](examples/media/crashcut-workflow.json) · [API](examples/media/crashcut-api.json) | [![Museum Escape HD](examples/media/escape720.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/escape720.mp4)<br>**Museum Escape HD** · Text to video · 10s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 58 min 51 sec †<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/escape720.mp4) · [Workflow](examples/media/escape720-workflow.json) · [API](examples/media/escape720-api.json) |
| :--- | :--- |
| [![Undertow](examples/media/undertow.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/undertow.mp4)<br>**Undertow** · Text to video · 10s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 47 min 52 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/undertow.mp4) · [Workflow](examples/media/undertow-workflow.json) · [API](examples/media/undertow-api.json) | [![Market pursuit](examples/media/intercept.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/intercept.mp4)<br>**Market pursuit** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 37 min 54 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/intercept.mp4) · [Workflow](examples/media/intercept-workflow.json) · [API](examples/media/intercept-api.json) |
| [![Golden Hour](examples/media/goldenhour.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/goldenhour.mp4)<br>**Golden Hour** · Text to video · 10s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 60 min 14 sec †<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/goldenhour.mp4) · [Workflow](examples/media/goldenhour-workflow.json) · [API](examples/media/goldenhour-api.json) | [![Switchyard](examples/media/switchyard.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/switchyard.mp4)<br>**Switchyard** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 40 min 40 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/switchyard.mp4) · [Workflow](examples/media/switchyard-workflow.json) · [API](examples/media/switchyard-api.json) |
| [![Museum escape](examples/media/escape.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/escape.mp4)<br>**Museum escape** · Text to video · 10s · 12.5 fps<br>NVFP4 · 848 × 480 · 13 min 29 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/escape.mp4) · [Workflow](examples/media/escape-workflow.json) · [API](examples/media/escape-api.json) | [![Leviathan](examples/media/leviathan.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/leviathan.mp4)<br>**Leviathan** · Text to video · 5.2s · 12.5 fps<br>INT4 ConvRot · 848 × 480 · 11 min 57 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/leviathan.mp4) · [Workflow](examples/media/leviathan-workflow.json) · [API](examples/media/leviathan-api.json) |
| [![Rain courtyard duel](examples/media/duel.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/duel.mp4)<br>**Rain courtyard duel** · Text to video · 5.2s · 12.5 fps<br>W4A8 ConvRot · 848 × 480 · 8 min 53 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/duel.mp4) · [Workflow](examples/media/duel-workflow.json) · [API](examples/media/duel-api.json) | [![Train-roof chase](examples/media/skybridge.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/skybridge.mp4)<br>**Train-roof chase** · Text to video · 5.2s · 12.5 fps<br>NVFP4 · 848 × 480 · 8 min 47 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/skybridge.mp4) · [Workflow](examples/media/skybridge-workflow.json) · [API](examples/media/skybridge-api.json) |
| [![Aviator](examples/media/aviator.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/aviator.mp4)<br>**Aviator** · Image to video · 5.2s · 12.5 fps<br>NVFP4 · 896 × 512 · 9 min 07 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/aviator.mp4) · [Workflow](examples/media/aviator-workflow.json) · [API](examples/media/aviator-api.json) | [![Fox in snow](examples/media/fox.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/fox.mp4)<br>**Fox in snow** · Text to video · 5.2s · 12.5 fps<br>W4A8 ConvRot · 896 × 512 · 10 min 08 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/fox.mp4) · [Workflow](examples/media/fox-workflow.json) · [API](examples/media/fox-api.json) |
| [![Forge](examples/media/forge.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/forge.mp4)<br>**Forge** · Text to video · 5.2s · 12.5 fps<br>NVFP4 · 896 × 512 · 9 min 37 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/forge.mp4) · [Workflow](examples/media/forge-workflow.json) · [API](examples/media/forge-api.json) | [![Harbor](examples/media/harbor.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/harbor.mp4)<br>**Harbor** · Text to video · 5.2s · 12.5 fps<br>W4A8 ConvRot · 896 × 512 · 9 min 45 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/harbor.mp4) · [Workflow](examples/media/harbor-workflow.json) · [API](examples/media/harbor-api.json) |
| [![Forest rally](examples/media/rally.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/rally.mp4)<br>**Forest rally** · Text to video · 5.2s · 12.5 fps<br>W4A8 ConvRot · 848 × 480 · 8 min 48 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/rally.mp4) · [Workflow](examples/media/rally-workflow.json) · [API](examples/media/rally-api.json) | [![Canyon jump](examples/media/downhill.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/downhill.mp4)<br>**Canyon jump** · Text to video · 5.2s · 12.5 fps<br>NVFP4 · 848 × 480 · 8 min 39 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/downhill.mp4) · [Workflow](examples/media/downhill-workflow.json) · [API](examples/media/downhill-api.json) |
| [![Inside the barrel](examples/media/barrel.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/barrel.mp4)<br>**Inside the barrel** · Text to video · 5.2s · 12.5 fps<br>INT4 ConvRot · 848 × 480 · 11 min 01 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/barrel.mp4) · [Workflow](examples/media/barrel-workflow.json) · [API](examples/media/barrel-api.json) | [![Tango](examples/media/tango.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/tango.mp4)<br>**Tango** · Text to video · 5.2s · 12.5 fps<br>W4A8 ConvRot · 848 × 480 · 10 min 17 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/tango.mp4) · [Workflow](examples/media/tango-workflow.json) · [API](examples/media/tango-api.json) |
| [![Redline](examples/media/redline.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/redline.mp4)<br>**Redline** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 44 min 16 sec †<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/redline.mp4) · [Workflow](examples/media/redline-workflow.json) · [API](examples/media/redline-api.json) | [![Sunset Ride](examples/media/sunsetride.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/sunsetride.mp4)<br>**Sunset Ride** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 43 min 06 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/sunsetride.mp4) · [Workflow](examples/media/sunsetride-workflow.json) · [API](examples/media/sunsetride-api.json) |
| [![Afterglow](examples/media/afterglow.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/afterglow.mp4)<br>**Afterglow** · Text to video · 10s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 50 min 36 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/afterglow.mp4) · [Workflow](examples/media/afterglow-workflow.json) · [API](examples/media/afterglow-api.json) | [![Catamaran](examples/media/catamaran.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/catamaran.mp4)<br>**Catamaran** · Text to video · 10s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 47 min 20 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/catamaran.mp4) · [Workflow](examples/media/catamaran-workflow.json) · [API](examples/media/catamaran-api.json) |
| [![Skyfall](examples/media/skyfall.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/skyfall.mp4)<br>**Skyfall** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 40 min 26 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/skyfall.mp4) · [Workflow](examples/media/skyfall-workflow.json) · [API](examples/media/skyfall-api.json) | [![Belltower](examples/media/belltower.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/belltower.mp4)<br>**Belltower** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 37 min 01 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/belltower.mp4) · [Workflow](examples/media/belltower-workflow.json) · [API](examples/media/belltower-api.json) |
| [![Lagoon](examples/media/lagoon.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/lagoon.mp4)<br>**Lagoon** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 39 min 08 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/lagoon.mp4) · [Workflow](examples/media/lagoon-workflow.json) · [API](examples/media/lagoon-api.json) | [![Jetstream](examples/media/jetstream.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/jetstream.mp4)<br>**Jetstream** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 38 min 18 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/jetstream.mp4) · [Workflow](examples/media/jetstream-workflow.json) · [API](examples/media/jetstream-api.json) |
| [![Boardwalk](examples/media/boardwalk.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/boardwalk.mp4)<br>**Boardwalk** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 42 min 21 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/boardwalk.mp4) · [Workflow](examples/media/boardwalk-workflow.json) · [API](examples/media/boardwalk-api.json) | [![Rift](examples/media/riftshort.webp)](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/riftshort.mp4)<br>**Rift** · Text to video · 5.2s · 12.5 fps<br>INT8 ConvRot · 1280 × 720 · 39 min 15 sec<br>[MP4 with sound](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/raw/refs/heads/main/examples/media/riftshort.mp4) · [Workflow](examples/media/riftshort-workflow.json) · [API](examples/media/riftshort-api.json) |

</details>

Each clip in this gallery ran on one **RTX PRO 6000 Blackwell 96 GB** with a large system RAM cache. Times include prompt encoding, sampling and MP4 export. They exclude downloads and queue time. All of these clips use 16 steps. At 12.5 fps, five-second requests yield 65 frames (5.2 seconds) and ten-second requests yield 125 frames. Express uses the native 25 fps schedule, which decodes 249 frames and holds the last for one extra frame to reach exactly 10 seconds.

| Clip | Transformer | Qwen3.5-27B | Pixels | Seed | ComfyUI total | Denoising |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Crossfire | INT8 ConvRot | BF16 | 1280 × 720 | 384170 | 51 min 35 sec | 50 min 46 sec |
| Vaultbreak | INT8 ConvRot | BF16 | 1280 × 720 | 331402 | 47 min 30 sec | 46 min 39 sec |
| Neon Rush | INT8 ConvRot | BF16 | 1280 × 720 | 12647 | 40 min 42 sec | 39 min 56 sec |
| Freight | INT8 ConvRot | BF16 | 1280 × 720 | 92135 | 39 min 24 sec | 38 min 37 sec |
| Inferno | INT8 ConvRot | BF16 | 1280 × 720 | 42196 | 40 min 45 sec | 39 min 59 sec |
| Express | INT8 ConvRot | BF16 | 848 × 480 | 68214 | 45 min 14 sec | 44 min 30 sec |
| Crashcut | INT8 ConvRot | BF16 | 1280 × 720 | 54039 | 36 min 33 sec | 35 min 51 sec |
| Museum Escape HD | INT8 ConvRot | BF16 | 1280 × 720 | 73145 | 58 min 51 sec † | 53 min 28 sec |
| Undertow | INT8 ConvRot | BF16 | 1280 × 720 | 81895 | 47 min 52 sec | 47 min 13 sec |
| Market pursuit | INT8 ConvRot | BF16 | 1280 × 720 | 4567 | 37 min 54 sec | 37 min 22 sec |
| Golden Hour | INT8 ConvRot | BF16 | 1280 × 720 | 57843 | 60 min 14 sec † | 47 min 17 sec |
| Switchyard | INT8 ConvRot | BF16 | 1280 × 720 | 8317 | 40 min 40 sec | 39 min 53 sec |
| Museum escape | NVFP4 | BF16 | 848 × 480 | 73145 | 13 min 29 sec | 12 min 49 sec |
| Leviathan | INT4 ConvRot | BF16 | 848 × 480 | 2310 | 11 min 57 sec | 10 min 12 sec |
| Rain courtyard duel | W4A8 ConvRot | Q4_K_M | 848 × 480 | 1823 | 8 min 53 sec | 8 min 24 sec |
| Train-roof chase | NVFP4 | BF16 | 848 × 480 | 3962 | 8 min 47 sec | 8 min 04 sec |
| Aviator | NVFP4 | BF16 | 896 × 512 | 2026 | 9 min 07 sec | 8 min 27 sec |
| Fox in snow | W4A8 ConvRot | BF16 | 896 × 512 | 42 | 10 min 08 sec | 9 min 23 sec |
| Forge | NVFP4 | BF16 | 896 × 512 | 7913 | 9 min 37 sec | 8 min 48 sec |
| Harbor | W4A8 ConvRot | BF16 | 896 × 512 | 571 | 9 min 45 sec | 9 min 07 sec |
| Forest rally | W4A8 ConvRot | BF16 | 848 × 480 | 42 | 8 min 48 sec | 8 min 12 sec |
| Canyon jump | NVFP4 | BF16 | 848 × 480 | 571 | 8 min 39 sec | 8 min 12 sec |
| Inside the barrel | INT4 ConvRot | BF16 | 848 × 480 | 992 | 11 min 01 sec | 10 min 06 sec |
| Tango | W4A8 ConvRot | Q4_K_M | 848 × 480 | 91472 | 10 min 17 sec | 9 min 53 sec |
| Redline | INT8 ConvRot | BF16 | 1280 × 720 | 56193 | 44 min 16 sec † | 38 min 34 sec |
| Sunset Ride | INT8 ConvRot | BF16 | 1280 × 720 | 31423 | 43 min 06 sec | 42 min 05 sec |
| Afterglow | INT8 ConvRot | BF16 | 1280 × 720 | 42861 | 50 min 36 sec | 49 min 37 sec |
| Catamaran | INT8 ConvRot | BF16 | 1280 × 720 | 10827 | 47 min 20 sec | 46 min 33 sec |
| Skyfall | INT8 ConvRot | BF16 | 1280 × 720 | 59320 | 40 min 26 sec | 39 min 46 sec |
| Belltower | INT8 ConvRot | BF16 | 1280 × 720 | 98516 | 37 min 01 sec | 36 min 19 sec |
| Lagoon | INT8 ConvRot | BF16 | 1280 × 720 | 4382 | 39 min 08 sec | 35 min 21 sec |
| Jetstream | INT8 ConvRot | BF16 | 1280 × 720 | 30984 | 38 min 18 sec | 37 min 32 sec |
| Boardwalk | INT8 ConvRot | BF16 | 1280 × 720 | 7926 | 42 min 21 sec | 41 min 31 sec |
| Rift | INT8 ConvRot | BF16 | 1280 × 720 | 89551 | 39 min 15 sec | 38 min 38 sec |

† Total elapsed time includes a spot instance interruption and recovery from a saved step. Denoising counts only the 16 completed steps.

The original [Aviator opening image](examples/media/aviator.png) was made with OpenAI image generation using [this prompt](examples/media/aviator-prompt.txt). MAGI-2 generated the motion, speech and ambient sound together.

**On a smaller GPU**, the wrapper can scale down server cache sizes when you open a render workflow. To let it choose all four limits, set experts and tokens to `0` and both cache sizes to `-1` in Block Swap. See [memory settings](#working-with-limited-vram) for troubleshooting.

## Get started

Use a recent ComfyUI with the built-in Create Video and Save Video nodes, CUDA PyTorch 2.8+ and a BF16-capable NVIDIA GPU. Use the Python environment that runs ComfyUI. The prompt encoder was tested with Transformers 5.17.0. Use a separate ComfyUI environment if other extensions require an older release.

From your ComfyUI directory, run

```bash
git clone https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper custom_nodes/ComfyUI-MAGI2Wrapper
python -m pip install -r custom_nodes/ComfyUI-MAGI2Wrapper/requirements.txt
python custom_nodes/ComfyUI-MAGI2Wrapper/download.py --format int4 --i2v --dry-run
```

The last command checks sizes using Hub metadata only. **Remove `--dry-run` to download** the files. The example setup takes **304.28 GB**. Add `--text-encoder q4_k_m` for a **265.45 GB** setup using the smaller Qwen3.5-27B GGUF. Omit `--i2v` if you only need text to video. Use `--components-only` if you already have the transformer. You can put the models on another SSD with `--models-dir` and register the same directory as `magi2` in ComfyUI's extra model paths.

Restart ComfyUI and open **Workflow → Browse Workflow Templates**. Find ComfyUI-MAGI2Wrapper under custom nodes, or drag [t2v.json](examples/t2v.json) or [i2v.json](examples/i2v.json) onto the canvas. For the included image-to-video example, save [aviator.png](examples/media/aviator.png) in `ComfyUI/input` or upload it in Load Image. If you choose a different photo, update the prompt. The encoder center-crops to the chosen aspect ratio. Match its dimensions to the sampler. Describe motion, camera movement and sound in the prompt. Save Video writes an MP4 under `output/video/MAGI-2`. For the HTTP API, use [t2v_api.json](examples/api/t2v_api.json) or [i2v_api.json](examples/api/i2v_api.json) as the `prompt` object.

To use an external SSD, set `--models-dir` to the parent folder containing your checkpoints and add that same folder to `extra_model_paths.yaml`. For example

```yaml
video_models:
    base_path: /mnt/ssd/
    magi2: models/magi2/
```

Local symlinks work too. The first-frame encoder uses the original `Wan2.2_VAE.pth`. A renamed safetensors file will not work.

## Model files

Pick **one** transformer, keep its original filenames and select its folder in MAGI-2 Load Model. Sizes cover all 41 transformer shards in decimal GB. The shared text encoder and decoders add 56.61 GB. The optional first-frame encoder adds 2.82 GB.

| Download | Disk | Download flag |
| --- | ---: | --- |
| [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) | 244.85 GB | `--format int4` |
| [NVFP4](https://huggingface.co/mesmertech/MAGI-2-NVFP4) | 272.25 GB | `--format nvfp4` |
| [W4A8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-W4A8-ConvRot) | 274.98 GB | `--format w4a8` |
| [SwiGLU-535](https://huggingface.co/mesmertech/MAGI-2-SwiGLU-535) | 275.73 GB | `--format swiglu535` |
| W4A8 ConvRot + INT8 Dense Hybrid | 293.10 GB | `--format w4a8-hybrid` |
| [INT8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT8-ConvRot) | 485.84 GB | `--format int8` |
| [Official BF16](https://huggingface.co/sand-ai/MAGI-2) | 965.09 GB | `--format bf16` |

**SwiGLU-535 (`--format swiglu535`, `275.73 GB` / `256.8 GiB`).** Asymmetric mixed-precision quantization designed for MAGI-2's SwiGLU7 layers: keeps boundary layers (`L00`/`L39`) in lossless BF16, all other 304 non-routed dense tensors in `INT8-ConvRot`, routed `W_gate_up` in co-packed 5-bit gate + 3-bit up (`swiglu_53_convrot`, 4.0 bpp), and routed `W_down` in 5-bit bitplane (`lm5_bp_convrot`, 5.0 bpp) with universal Gaussian Lloyd-Max codebooks. Runs with fused Triton `5+3` W8A8 Tensor Core + Radix-4 ConvRot-256 kernels in `fast` mode and automatically skips `protect_dense_int8` because its dense backbone is already protected in INT8/BF16.

**Zero-requantization INT8 dense protection (`protect_dense_int8`).** All pure 4-bit checkpoints (`W4A8-ConvRot`, `NVFP4`, `INT4-ConvRot`) quantize both the 72 routed MoE expert banks (96.24% of parameters) and the 304 non-routed attention/dense/modulation tensors (3.76% = 18.12B parameters). Quantizing those 304 backbone tensors to 4-bit can occasionally cause specular/eye-glow artifacts under bright lighting. You can eliminate this **without re-quantizing or touching your 4-bit shards** by overlaying just the 304 non-routed tensors (`18.12 GB`) from `mesmertech/MAGI-2-INT8-ConvRot` (automatically skipped on `SwiGLU-535`, `INT8-ConvRot`, and `BF16`):

- **In ComfyUI:** **`MAGI-2 Load Model`** exposes `protect_dense_int8` (`auto` / `download` / `off`, default `auto`). In `auto`, it automatically activates if `<model_dir>/non_routed_int8.safetensors` is present **or** zero-copy reuses a sibling local `MAGI-2-INT8-ConvRot` folder in `models/magi2/`. Set it to `download` once to stream only the `18.12 GB` sidecar via HTTP Range requests (96.3% less bandwidth than the full INT8 checkpoint) into `<model_dir>/non_routed_int8.safetensors`.
- **From CLI:** Use `python download.py --format w4a8-hybrid` for fresh installs, or upgrade any existing 4-bit folder (`W4A8`, `NVFP4`, `INT4`) in place with `python download.py --upgrade-dense-int8 /path/to/MAGI-2-W4A8-ConvRot`.

For manual installation, use this layout under `ComfyUI/models/magi2/`.

```text
MAGI-2-INT4-ConvRot/
    model.safetensors.index.json
    model-00001-of-00041.safetensors   (all 41 shards)
    audio_latent_stats.safetensors
text_encoder/                        (Qwen3.5-27B weights, index, configs and tokenizer)
turbo_vae/                           (model.safetensors and config.json)
ear_vae.pyt
Wan2.2_VAE.pth                       (first-frame input only)
```

The auxiliary models are [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), [Turbo-VAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED), [EAR VAE 44 kHz](https://huggingface.co/earlab/EAR_VAE/blob/main/pretrained_weight/ear_vae_44k.pyt) and [Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth).

## Smaller prompt encoders

**MAGI-2 Text Encode** accepts multiple formats of the same Qwen3.5-27B model. Its **auto** option looks in `models/magi2` and ComfyUI's `text_encoders` paths. It prefers a complete `text_encoder` directory, then the first complete checkpoint sorted by name. Select a filename or folder to override it. The node detects the format and unpacks a single decoder layer at a time. MAGI-2 needs the 5,120 channels from layer 61. Smaller Qwen models have incompatible features.

| Existing Qwen3.5-27B checkpoint | Size | Installer option | Cosine vs BF16 |
| --- | ---: | --- | ---: |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | 16.74 GB | `--text-encoder q4_k_m` | 0.99722 |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | 19.61 GB | `--text-encoder q5_k_m` | Untested |
| [QuantTrio AWQ](https://huggingface.co/QuantTrio/Qwen3.5-27B-AWQ) | 21.88 GB | `--text-encoder awq` | 0.98280 |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | 22.45 GB | `--text-encoder q6_k` | Untested |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | 28.60 GB | `--text-encoder q8_0` | 0.99984 |
| [Qwen GPTQ Int4](https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4) | 30.26 GB | `--text-encoder gptq` | 0.99308 |
| [Qwen FP8](https://huggingface.co/Qwen/Qwen3.5-27B-FP8) | 30.89 GB | `--text-encoder fp8` | 0.99922 |
| [Qwen BF16](https://huggingface.co/Qwen/Qwen3.5-27B) | 55.59 GB | `--text-encoder bf16` (default) | 1.00000 |

Add the installer option to the command above, or add `--text-only` to change the encoder without downloading the other components. Use `--text-encoder skip` if you already have one. For each safetensors version, keep the full Hub directory together. For GGUF, use the original `Qwen3.5-27B-*.gguf` filename. Split GGUF files and vision projector files are unsupported. For offline use, run `download.py --tokenizer-only` while connected. The node can also fetch just the official tokenizer, template and configuration on first use if missing. The wrapper never downloads model weights on prompt execution.

**Choose Q4_K_M for a compact setup** or **Q8_0 for the closest match** among the quantized encoders we tested. Q4_K_M also completed 16-step video generation in the duel and tango examples. For GPTQ, update the wrapper to pick up the fix for the official checkpoint’s symmetric zero points.

The [ComfyUI encoder test](tests/results/qwen-encoder-qa.json) compares layer 61 features on the [fox prompt](examples/media/fox-api.json) with BF16. Each tested model produced 101 × 5,120 finite values under a 6 GiB PyTorch cap. The table shows cosine similarity across all features. AWQ varied most, with one token at 0.436. The test covers one prompt and cannot establish video quality.

## Working with limited VRAM

The two smaller starter workflows use **640 × 352, 12.5 fps, 5 seconds and 16 steps**. This resolution is experimental. Sand AI’s 16:9 presets use 896 × 512 and 1280 × 720. Both dimensions must be multiples of 16. The VAE frame grid rounds this example up to 65 frames (5.2 seconds). A single step can test the pipeline but cannot establish visual quality.

**Automatic memory settings.** New Block Swap nodes choose limits per clip using free RAM, available VRAM, the PyTorch allocator limit and the number of video, audio and prompt tokens. You can also leave Block Swap disconnected for automatic settings. Search the console for `MAGI-2 planned` to see the selected values. Even when loading a workflow exported on a server, the wrapper can lower the requested sizes. It keeps the resolution, duration, frame rate and step count you selected. A long clip can still exceed the memory needed for the activations alone.

- **Experts per batch** and **token chunk** use `0` for automatic selection. Positive numbers set upper limits. For tight memory, try 8 experts and 256 tokens, then 4 experts and 128 tokens.
- **RAM cache** and **VRAM cache** use `-1` for automatic selection, `0` to disable each cache and positive numbers to cap it in GiB. Existing workflows with zeros still disable those caches. The planner rounds automatic cache limits down in 128 MiB increments. The OS may keep file pages in RAM independently. The sampler leaves the VRAM cache off below 13 GiB of available GPU memory and checks host memory before each insertion. The cache holds packed weights until sampling ends by default.
- **Keep cache** on Load Model is off by default. On a dedicated machine, set one or both cache sizes in Block Swap, enable `keep_cache` and queue another prompt using the same loader. A `MAGI-2 reusing` message shows how much survived. The planner leaves an extra 4 GiB of VRAM headroom when retaining weights. These allocations remain in use during decoding and between prompts, outside ComfyUI’s model offloading system. Leave room for both decoders and the next text encode. Clear ComfyUI's node output cache or restart ComfyUI to release them. Changing the batch size, token chunk, prefetch or grouped multiplication can reuse the same weights. The wrapper drops the cache on sampling errors, checkpoint changes, device changes, memory pressure or a change to the planned cache limits.
- **Prefetch** overlaps expert transfers with computation and, on Linux, reads ahead into the OS file cache when RAM permits. The Linux reader prioritizes matching gate and down weights so the first experts can run before the whole layer is in RAM. If the driver cannot allocate pinned host memory, the sampler falls back to ordinary transfers. Turn it off to reduce pinned RAM and background reads.
- **Fast grouped multiplication** uses Triton when available and falls back to PyTorch. The experimental INT8 path can apply row scales after accumulation. BF16 rounding may change the result for a given seed. Disable this option to use the PyTorch reference path. No separate FlashAttention build is required.
- **Decode** uses temporal windows and overlapping spatial tiles. Lower tile size to 256 if decoding runs out of memory. Setting it to 0 requests full-frame decoding. If the decoder runs out of GPU memory it automatically retries smaller tiles.
- If memory is still tight, reduce duration or resolution. Text encoding, sampling and decoding run separately. Only the small conditioning and latent tensors pass between stages.

See the [RTX 4070 Ti SUPER measurements](BENCHMARKS.md#consumer-gpu-tests) for the effect on attention memory and layer time with and without SSD reads. These optimizations apply automatically to existing workflows.

**Disk speed matters.** Different tokens use different experts. A full denoising step can read nearly all 245 GB of the INT4 checkpoint. Sixteen cold passes can transfer about 3.9 TB. An NVMe drive and spare system RAM for the filesystem cache help. The wrapper keeps weights packed during transfer and performs matrix multiplication in BF16. The format names describe checkpoint storage. In particular, W4A8 does not force 8-bit activations here. No native FP4 hardware is needed to read the NVFP4 files.

On Linux, look for `ComfyUI read` after each step in the console. The first number counts data read from storage by the whole ComfyUI process, excluding RAM cache hits. The GB/s figure averages those reads over the step including GPU compute. Compare later steps after the cache fills. Other work in the same process can affect the count.

## Multi-GPU (2× / 4× / 8×)

You can split MAGI-2 across **2, 4, or 8 NVIDIA GPUs** directly inside standard ComfyUI (`python main.py`) — **no `torchrun`, no shell scripts, and no manual `NCCL_*` environment variables required**.

### Quick start in ComfyUI

1. Open one of the Multi-GPU starter templates ([NVFP4 480p T2V Multi-GPU](examples/MAGI-2_NVFP4_480p_T2V_MultiGPU.json) or [INT8 ConvRot 720p T2V Multi-GPU](examples/MAGI-2_INT8-ConvRot_720p_T2V_MultiGPU.json)), **or** add a **`MAGI-2 Multi-GPU`** node (`MAGI-2/loading`) to any existing MAGI-2 workflow and connect its `parallel` output to the optional `parallel` input on **`MAGI-2 Load Model`**.
2. Leave **`gpus`** on **`auto`** (or pick `2`, `4`, `8`, or `1`) and **`speed_mode`** on **`fast`** (or switch to **`lossless`** for pure BF16 attention, GEMMs, and transfers).
3. Queue the workflow as normal. Before starting multi-GPU sampling, the wrapper unloads Qwen / other ComfyUI models from GPU 0, distributes each GPU's `1/W` share of the routed MoE experts, relays per-layer progress to ComfyUI's progress bar, and cleans up workers cleanly if you cancel.

Enable **`keep_cache`** on **`MAGI-2 Load Model`** on dedicated multi-GPU boxes if you want to keep the sharded VRAM + RAM weight caches warm across multiple clips (clear ComfyUI's node cache or restart ComfyUI to release them).

### Which checkpoint to choose (RTX 40-series vs RTX 50-series)

| GPU family | Recommended checkpoint | Why |
| --- | --- | --- |
| **RTX 50-series** (`sm_120`, e.g. RTX 5090 / 5080) | **`SwiGLU-535`** (`--format swiglu535`, `256.8 GiB`) or **`W4A8-ConvRot` + INT8 Dense Hybrid** (`--format w4a8-hybrid`, `~273 GiB`) | Best quality-to-speed at half the footprint of full INT8. `SwiGLU-535` includes lossless BF16 boundary layers (`L00`/`L39`), INT8 dense projections, fused `5+3` W8A8 MoE + Radix-4 ConvRot-256 kernels, and zero-sync FP32 `SageFP8` at 720p with no sidecar overlay needed. |
| **RTX 50-series / Workstation** with **≥ 480 GiB** combined VRAM + RAM (e.g. RTX PRO 6000) | **`INT8-ConvRot`** (`452.5 GiB`) or **`SwiGLU-535`** (`256.8 GiB`) | Full 8-bit reference quality with native INT8 W8A8 Tensor Core compute, or nearly half the memory footprint and faster Step-1 loading with `SwiGLU-535`. |
| **RTX 40-series** (`sm_89`, e.g. RTX 4090) with **≥ 480 GiB** combined VRAM + RAM | **`INT8-ConvRot`** (`452.5 GiB`) or **`SwiGLU-535`** (`256.8 GiB`) | Highest quality and zero-unpack native INT8 W8A8 Tensor Core compute + FP8 SageAttention (`SwiGLU-535` halves host RAM usage while keeping dense layers in INT8/BF16). |
| **RTX 40-series** (`sm_89`) with **275–420 GiB** combined VRAM + RAM | **`SwiGLU-535`** (`256.8 GiB`), **`W4A8-ConvRot` + INT8 Dense Hybrid**, or **`NVFP4`** (`253.6–273 GiB`) | Fits completely in memory with zero SSD reads after step 1 using fused `SwiGLU-535` / `W4A8` / `NVFP4 → INT8 W8A8`. `SwiGLU-535` protects dense weights natively; for W4A8/NVFP4 set `protect_dense_int8="download"` (or `auto` with sibling INT8). |
| **RTX 30-series / Ampere** (`sm_80` / `sm_86`, e.g. RTX 3090) | **`SwiGLU-535`**, **`W4A8-ConvRot` + INT8 Dense**, or **`NVFP4` / `INT4-ConvRot`** | Automatically avoids FP8 attention (`sm_89+` only) and uses FP16 SageAttention / FlashAttention-2 + INT8 W8A8. |

### Memory guidelines & automatic safety fallbacks

- **Zero SSD reads after step 1:** Aim for **≥ 280 GiB** combined `VRAM + system RAM` for **SwiGLU-535** / **NVFP4**, or **≥ 480 GiB** combined `VRAM + system RAM` for **INT8-ConvRot**.
- **Step-1 & multi-GPU engine optimizations:** Direct multi-threaded `pread` Step-1 caching streams rank slices straight into pinned/host RAM (`2.2–2.4×` faster cold Step-1 load); zero-sync FP32 `SageFP8` eliminates per-layer host sync stalls at 720p (`> 250k` tokens, opt-in check via `MAGI2_SAGE_CHECK_FP32=1`) alongside fused Triton LSE sink scaling; fused INT8 All-to-All communication (including `seq_to_head_async` for overlapped MoE transfers) halves PCIe traffic in `fast` mode while keeping `lossless` mode pure BF16.
- **Less RAM than the checkpoint? It still runs:** The planner automatically caches as many sharded experts as safely fit in VRAM + pinned RAM + pageable RAM, logs a clear warning with exact sizes, and falls back to **sharded SSD streaming** for the remainder (slower after step 1, still reading only `1/W` of experts per GPU).
- **Odd or mismatched GPUs:** MAGI-2 splits its 8 attention KV heads evenly, so valid GPU counts are `1`, `2`, `4`, or `8`. On 3 or 6 GPUs, `auto` steps down to `2` or `4` automatically with a warning. Mixed GPUs automatically cap VRAM caches to the smallest GPU and choose kernels for the lowest compute capability (skipping pre-Ampere GPUs).
- **Automatic NCCL & architecture guards:** Sets safe NCCL defaults automatically (including `NCCL_P2P_DISABLE=1` host-SHM protection on **8× GeForce** dual-socket systems while keeping native P2P on `2×`/`4×` and workstation/datacenter GPUs), avoids the `sm_103` (B300) INT8 slowdown automatically, and falls back cleanly to 1-GPU streaming on **Windows** or builds without NCCL.
- **Optional `sageattention` speedup:** Installing `sageattention>=2.1` in ComfyUI's Python environment unlocks FP8/FP16 CUDA SageAttention automatically; if it is not installed, the wrapper falls back seamlessly to Triton SageAttention → FlashAttention-2 → PyTorch SDPA.

## What has been tested

The following **single-step memory tests** ran all 40 transformer layers and exported video and stereo sound through ComfyUI on one RTX PRO 6000 Blackwell 96 GB. The PyTorch allocator had a software limit. Both tests used NVFP4 at 12.5 fps, 65 frames, 8 experts per batch, 256 tokens per chunk, a 256 px decode tile, prefetch on and both caches off.

| T2V test | Allocator limit | Allocated peak | Reserved peak | Sampled GPU process peak | Denoising | ComfyUI total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [848 × 480](tests/results/nvfp4-480p-memory.json) | 5 GiB | 2.65 GiB | 3.78 GiB | **4.51 GiB** | 145 s | 166 s |
| [1280 × 720](tests/results/nvfp4-720p-memory.json) | 8 GiB | 5.83 GiB | 6.92 GiB | **7.66 GiB** | 194 s | 224 s |

Process memory was sampled every 50 ms. At 720p the observed peak left only 350 MiB below 8 GiB. Actual desktop and driver overhead can consume that margin. Start with 480p on an 8 GB card. Full 16-step generation on physical 6 GB and 8 GB cards remains unverified.

A [40-layer image-to-video run](tests/results/int4-i2v-smoke.json) used ComfyUI 0.50.0, PyTorch 2.11.0+cu130 and the INT4 ConvRot checkpoint on one RTX PRO 6000 Blackwell Server Edition. The run limited the PyTorch CUDA allocator to 8 GiB. It completed the first-frame encoder, Qwen, all transformer layers, both decoders and MP4 export in 199 seconds. The MP4 contains 65 frames at 640 × 352, 12.5 fps and 44.1 kHz stereo audio.

This was a **one-step pipeline check**. It produced blurry frames, as expected at one step. The allocator reserved up to 6.62 GiB and sampled GPU process memory peaked at 7.36 GiB. A software cap on a 96 GB GPU does not establish performance or compatibility on a physical 8 GB card.

## Credits and terms

This independent wrapper adapts [Sand AI’s MAGI-2 inference code](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) for single-device inference with streamed weights, attention sinks, tiled codecs and ComfyUI nodes. The separate configuration, loader, sampler and decode nodes follow the approach of [Kijai’s WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper). The quantization layouts follow [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen).

MAGI-2 is for **non-commercial use** under the [MAGI Model Community License](LICENSE). Downloading or using the covered materials binds you to its restrictions, acceptable use policy, disclaimers and liability limits. Commercial use requires separate authorization from Sand AI. See [NOTICE](NOTICE) and [third-party licenses](THIRD_PARTY_LICENSES.md). Auxiliary models have separate terms.

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
