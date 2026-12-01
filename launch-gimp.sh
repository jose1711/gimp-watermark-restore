#!/bin/sh
set -eu

project_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
export GIMP3_DIRECTORY="$project_dir/.gimp-watermark"
plug_ins="$GIMP3_DIRECTORY/plug-ins"
mkdir -p "$plug_ins"
if [ ! -e "$plug_ins/watermark_restore" ] && [ ! -L "$plug_ins/watermark_restore" ]; then
    ln -s ../../watermark_restore "$plug_ins/watermark_restore"
fi
exec gimp --new-instance "$@"
