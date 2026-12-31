# MTG Print Art for ComfyUI

Type the name of a Magic card, press **Run**, and get print-ready 3:4 artwork for custom borderless cards, for example for Card Conjurer.

The workflow

1. finds the largest picture of the card's art (MTGPics, otherwise Scryfall) or takes your own,
2. removes print dots, signatures and logos,
3. looks at the picture with a local language model to understand the motif,
4. extends the art on all four sides to 3:4 and checks the result for copies, frames and hard edges,
5. upscales it to print size (3333 x 4444 px at 1200 DPI by default) and saves it as `Card Name [SET] {number} (Artist).png`.

Everything except the picture search runs on your own computer.

## What you need

| | |
|---|---|
| Graphics card | NVIDIA with 16 GB VRAM. Tested only on an RTX 4080 with 64 GB RAM. Less may work slower or not at all. |
| Disk space | about 49 GB for the models plus 8 GB for the language model |
| ComfyUI | a current version. Tested with 0.47.0 (frontend 1.60.3) on Windows 11, Python 3.12 |
| [Ollama](https://ollama.com/download) | runs the language model that looks at the pictures |

A card takes about 1 to 5 minutes on the RTX 4080 with `quality` set to `fast`. `high` takes longer.

## Installation

**1. The nodes.** Open a terminal in `ComfyUI/custom_nodes/` and run:

```
git clone https://github.com/Unzumutbar/ComfyUI-MTG-PrintArt
cd ComfyUI-MTG-PrintArt
pip install -r requirements.txt
```

Without git: download `ComfyUI-MTG-PrintArt.zip` from the [releases](https://github.com/Unzumutbar/ComfyUI-MTG-PrintArt/releases), unpack it into `ComfyUI/custom_nodes/`, and run the last line inside the new folder.

With the portable version of ComfyUI for Windows, replace the `pip` line with this one, also run inside `ComfyUI-MTG-PrintArt`:

```
..\..\..\python_embeded\python.exe -m pip install -r requirements.txt
```

**2. The language model.** Install Ollama, then run:

```
ollama pull gemma4:12b
```

**3. Restart ComfyUI.** Open *Templates*, scroll the list on the left down to *Extensions*, choose *ComfyUI-MTG-PrintArt* and open **MTG Print Art**. You can also drop the file from `example_workflows` onto the canvas.

**4. The models.** ComfyUI reports the missing files when you open the workflow and offers **Download all**. To load them yourself, put each file into the named folder inside `ComfyUI/models/`:

| File | Folder | Size | License |
|---|---|---|---|
| [qwen_image_fp8_e4m3fn.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_fp8_e4m3fn.safetensors) | `diffusion_models` | 20.4 GB | Apache 2.0 |
| [qwen_2.5_vl_7b_fp8_scaled.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors) | `text_encoders` | 9.4 GB | Apache 2.0 |
| [qwen_image_vae.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors) | `vae` | 0.25 GB | Apache 2.0 |
| [Qwen-Image-InstantX-ControlNet-Inpainting.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-InstantX-ControlNets/resolve/main/split_files/controlnet/Qwen-Image-InstantX-ControlNet-Inpainting.safetensors) | `controlnet` | 4.2 GB | Apache 2.0 |
| [Qwen-Image-fp8-e4m3fn-Lightning-4steps-V1.0-fp32.safetensors](https://huggingface.co/lightx2v/Qwen-Image-Lightning/resolve/main/Qwen-Image-fp8-e4m3fn-Lightning-4steps-V1.0-fp32.safetensors) | `loras` | 1.7 GB | Apache 2.0 |
| [flux-2-klein-4b-fp8.safetensors](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/resolve/main/flux-2-klein-4b-fp8.safetensors) | `diffusion_models` | 4.1 GB | Apache 2.0 |
| [qwen_3_4b.safetensors](https://huggingface.co/Comfy-Org/flux2-klein-4B/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors) | `text_encoders` | 8 GB | Apache 2.0 |
| [flux2-vae.safetensors](https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors) | `vae` | 0.34 GB | see source |
| [RealESRGAN_x4plus.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) | `upscale_models` | 0.07 GB | BSD 3-Clause |
| [4x_IllustrationJaNai_V1_DAT2_190k.pth](https://github.com/the-database/MangaJaNai/releases/download/1.0.0/IllustrationJaNai_V1_ModelsOnly.zip) | `upscale_models` | 0.14 GB | CC BY-NC 4.0 |

The upscaler `4x_IllustrationJaNai_V1_DAT2_190k.pth` is in `IllustrationJaNai_V1_ModelsOnly.zip` of the official release. You can use any other upscaler: choose it in the node "Upscaler".

## First card

1. Start Ollama.
2. Type a name in the green node **CARD NAME HERE** and press **Run**.
3. The picture appears under **RESULT** and is saved in `output/MTG`.

Green nodes are for you, gray ones do the work. The options are in **SETTINGS**, and the note *Help: all options* next to it explains them.

## The workflows

| Workflow | What it does |
|---|---|
| MTG Print Art | the main workflow, for single cards and whole card lists |
| MTG Repair Spot | repaints a spot you mark |

## If something goes wrong

| Problem | What helps |
|---|---|
| Nodes are red or missing | Restart ComfyUI and look for "MTG-PrintArt" in the console. Most often a Python package is missing, see step 1. |
| "Ollama is not reachable" | Start the Ollama app. |
| "Ollama error 404" | The language model is missing: `ollama pull gemma4:12b`. The name in SETTINGS (`ollama_model`) must be the same. |
| A model is missing | Compare file name and folder with the table above. |
| Out of memory | Close other programs that use the graphics card. |
| Notice "Media input missing" | Can be ignored. It only means that you use no picture of your own. |
| The new areas look wrong | Press Run again, or set `choose` in SETTINGS to pick from several versions. |
| The new areas look too smooth or like a comic | Set `quality` in SETTINGS to `high`. |

## What goes over the internet

Card names go to [Scryfall](https://scryfall.com), and pictures are loaded from Scryfall and [MTGPics](https://www.mtgpics.com). Your pictures are not uploaded: Ollama and ComfyUI run locally. Downloaded originals are kept in `ComfyUI/input/mtg_downloads` and used again. Please be considerate with long lists, both sites are free services. To leave out MTGPics, turn off `use_mtgpics` in SETTINGS.

## Rights

The code is under the MIT license, see `LICENSE`. The models are not included and have their own licenses, see the table. The upscaler IllustrationJaNai is for **non-commercial** use only.

Magic: The Gathering, the card names and the card art belong to Wizards of the Coast LLC and the artists. This project is unofficial fan work, not affiliated with, endorsed or approved by Wizards of the Coast. It contains no card art. Use the results only privately, do not sell or publish them.
