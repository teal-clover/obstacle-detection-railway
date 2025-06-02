#!/bin/bash
export DEBIAN_FRONTEND=noninteractive # supress timezone query from shell

apt update
apt upgrade
apt install software-properties-common ffmpeg libsm6 libxext6 git texlive-base -y
add-apt-repository ppa:deadsnakes/ppa -y
apt update
apt install python3.10  python3.10-venv -y
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt