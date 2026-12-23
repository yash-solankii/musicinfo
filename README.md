# BPM

Live BPM, genre and similar songs from the microphone. It installs to the Home Screen and runs entirely on the device: no audio is recorded or uploaded.

On iPhone, open the page in Safari, then Share > Add to Home Screen.

It is plain HTML and JavaScript with no build step. After changing a file, raise `VERSION` in `sw.js` so installed copies update.

## Models

Weights are converted to 8 or 16 bits.

- Beat: [BeatNet](https://github.com/mjhydri/BeatNet), Heydari, Cwitkowitz and Duan, CC BY 4.0
- Genre: [Harmonic CNN](https://github.com/minzwon/sota-music-tagging-models) trained on MSD and MTG-Jamendo, Won et al., MIT
- Genre: [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet), Google, Apache 2.0
- Runtime: [TensorFlow.js](https://github.com/tensorflow/tfjs), Apache 2.0
