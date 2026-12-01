# Watermark Restore for GIMP

A GIMP 3 plug-in for removing a repeating light watermark or repairing a local selection with OpenCV. Both commands show a preview beside the settings and place the restored image on a new layer.

## Install on Linux

The plug-in requires GIMP 3 with Python support, OpenCV, and NumPy. OpenCV and NumPy must be available to the Python interpreter that runs the plug-in. The plug-in was tested with GIMP 3.2.8.

Copy the entire `watermark_restore` directory into your GIMP plug-ins directory. For a standard Linux installation, run these commands from the repository root.

```sh
mkdir -p "${XDG_CONFIG_HOME:-$HOME/.config}/GIMP/3.0/plug-ins"
cp -a watermark_restore "${XDG_CONFIG_HOME:-$HOME/.config}/GIMP/3.0/plug-ins/"
```

Restart GIMP. On Linux, you can also run `./launch-gimp.sh` from this repository to start a separate GIMP profile.

## Use the plug-in

Open an RGB image and choose a command under **Filters → Enhance**.

- **Remove Repeating Watermark…** estimates a mask from repeated cells in the active layer. Set the horizontal and vertical spacing in pixels. The defaults are 150 × 150 px and Refined YCrCb. The detector needs at least 12 complete cells and a consistent light pattern.
- **Remove Watermark in Selection…** fills a selected area with surrounding pixels. Select the watermark, then choose Telea or Navier–Stokes and adjust the inpainting radius.

Use the preview to compare the original and the restoration. Select **Restore** to create the result layer.

## Command-line script

The script shares the OpenCV restoration engine with the plug-in. It can estimate masks directly from one or more images that have the same repeating 150 × 150 px pattern.

```sh
python3 restore_watermark.py --auto-mask /path/to/marked.jpg
```

The restored PNGs go to `output/restored/` by default and automatically estimated masks go to `output/masks/automatic/`. Use `--output` to choose another folder for the restored PNGs or `--help` to see the available options.

The optional `--compare` benchmark expects the original project photos (`photo2.jpg` through `photo13.jpg`) in the repository root and the corresponding `references/referenceNN.jpg` files listed in the script's `PAIRS` mapping.
