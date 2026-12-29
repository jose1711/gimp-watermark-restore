# Watermark Restore for GIMP

A GIMP 3 plug-in for removing a repeating light watermark or repairing a local selection with OpenCV. Both commands preview the result on GIMP's image canvas and place the accepted result on a new layer.

## Install on Linux

The plug-in requires GIMP 3 with Python support, OpenCV, and NumPy. OpenCV and NumPy must be available to the Python interpreter that runs the plug-in. The plug-in was tested with GIMP 3.2.8.

Copy the entire `watermark_restore` directory into your GIMP plug-ins directory. For a standard Linux installation, run these commands from the repository root.

```sh
mkdir -p "${XDG_CONFIG_HOME:-$HOME/.config}/GIMP/3.2/plug-ins"
cp -a watermark_restore "${XDG_CONFIG_HOME:-$HOME/.config}/GIMP/3.2/plug-ins/"
```

Restart GIMP. On Linux, you can also run `./launch-gimp.sh` from this repository to start a separate GIMP profile.

## Use the plug-in

Open an RGB image and choose a command under **Filters → Enhance**.

- **Remove Repeating Watermark…** detects the repeating grid and writes its measured horizontal and vertical spacing into the dialog. Turn off **Detect spacing automatically** to edit the spacing yourself. The default method first looks for a clean copy of the same photo named, for example, `01reference.jpg` next to `01.jpg`. If none is available, it estimates the overlay from other photos with the same visible watermark. **Blind statistical (no clean reference)** uses only photos with the watermark. In that mode, enable **Use nearby photos with the same watermark** to include matching photos from the current folder and its immediate subfolders. The detector needs a consistent repeating light pattern.
- **Remove Watermark in Selection…** fills a selected area with surrounding pixels. Select the watermark, then choose Telea or Navier–Stokes and adjust the inpainting radius.

**Photos with the watermark** are ordinary input photos where the logo is visible; you do not need to mark them manually. A **clean reference** is a copy of the same scene without the watermark.

Keep **Preview on canvas** enabled to see the current result at the canvas zoom level. **Split view (left restored)** shows the restored result on the left half and the original on the right half, with a fixed divider at the center. Turning off Preview or choosing Cancel removes the temporary preview layer without adding an undo step. Select **Restore** to create the result layer.

To reuse the estimated watermark on other photos, choose a local `.npz` file in **Save profile to** and click **Restore**. This saves the periodic opacity estimated from photos that contain the watermark. On another photo, select **Saved watermark profile** as the restoration method and choose that file in **Load profile**. Keep automatic spacing enabled if the new photo has a scaled version of the same watermark; the saved mask is resized to its detected grid. The watermark must start at the same grid origin in both photos. Use manual spacing if automatic detection fails. A saved profile does not include clean photograph pixels.

## Command-line script

The script shares the OpenCV restoration engine with the plug-in. It can estimate masks directly from one or more images that have the same repeating 150 × 150 px pattern.

```sh
python3 restore_watermark.py --auto-mask /path/to/photo-with-watermark.jpg
```

The restored PNGs go to `output/restored/` by default and automatically estimated masks go to `output/masks/automatic/`. Use `--output` to choose another folder for the restored PNGs or `--help` to see the available options.

The optional `--compare` benchmark expects the original project photos (`photo2.jpg` through `photo13.jpg`) in the repository root and the corresponding `references/referenceNN.jpg` files listed in the script's `PAIRS` mapping.
