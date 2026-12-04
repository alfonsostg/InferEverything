#!/bin/zsh -l
# Double-click this file in Finder to start InferEverything in Terminal with the webcam.
# Terminal can ask macOS for camera access. Arguments are passed on, e.g. ./run.command --source 1
cd "${0:A:h}" || exit 1
UV="$(command -v uv || echo /opt/homebrew/bin/uv)"
"$UV" run infer-everything "$@"
echo
read -k1 "?Press any key to close this window."
