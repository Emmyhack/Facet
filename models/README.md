# Smart mask models

Facet's smart masks run these models on the device through ONNX Runtime.
The model files are not kept in the repository. `scripts/fetch_models.sh`
downloads them, checks each file's SHA-256, and installs them with these
manifests into `~/Library/Application Support/Facet/models`, or into a
folder you name. A release build bundles them into the app's
`Resources/models`. If a model is missing, its mask kind is not offered.

| Mask | Model | Licence | Source | SHA-256 |
| --- | --- | --- | --- | --- |
| Subject (and Background) | U2-Net small, `u2netp.onnx` (4.6 MB) | Apache-2.0 ([xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net)) | rembg release v0.0.0 | `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8` |
| Face | YuNet 2023mar (0.2 MB) | MIT ([opencv_zoo face_detection_yunet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)) | opencv_zoo | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| Sky | U2-Net sky segmentation, `skyseg.onnx` (176 MB) | MIT ([xiongzhu666/Sky-Segmentation-and-Post-processing](https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing)) | the author's model, re-hosted at huggingface.co/JianyuanWang/skyseg | `ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39` |

The face mask is a soft ellipse around each face that YuNet detects. It is
not a pixel-accurate segmentation: the open face parsing models are
trained on CelebAMask-HQ, which is for non-commercial use only.

Licences cover the code and the weights. The training sets have their own
terms (U2-Net: DUTS; YuNet: WIDER FACE). Check them before shipping
commercially.

## Manifest fields

- `model`: the model file, relative to the manifest.
- `type`: `segmentation` (the default) or `yunet`.
- `width`, `height`: the model's input size.
- `layout`: `nchw` (the default) or `nhwc`.
- `bgr`: feed the channels in B, G, R order.
- `scale`: multiplies the 0..1 input, for example 255. `mean` and `std`
  are in these scaled units.
- `mean`, `std`: per-channel normalisation.
- `output_channel`: which output channel holds the matte.
- `activation`: `none`, `sigmoid` or `softmax`.
- `normalize`: stretch the output to 0..1 by its own minimum and maximum.
- `set_input_size`: run the model at `width` x `height` although it was
  exported at another fixed size. Use it only for fully convolutional
  models. The file on disk is not changed; the size is set in memory at load.
- `score_threshold`: the minimum detector score.
- `coreml`: on macOS, `all`, `ane` or `gpu`. Leave it out to run on the CPU.
- `coreml_format`: `mlprogram` or `neuralnetwork`.

The acceleration settings in these manifests are the fastest measured on
an Apple M-series laptop. The sky model was exported at 320 x 320 and runs
at 256 x 256: about 67 ms per frame instead of about 100 ms. On a
landscape photo the 256 matte differs from the 320 one by 0.002 on
average, and only 0.01% of pixels differ by more than 0.5.
