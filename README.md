# SentriQ

A smart camera that will recognise known and unknown visitors.

## What works now

- Finding faces in a webcam or network camera stream (`cv/detect_faces.py`)

Still to build: known/unknown recognition, visitor history, alerts, MQTT and a web dashboard.

## Run it

You need Python 3 and a webcam.

```
python -m pip install -r requirements.txt
python cv/detect_faces.py
```

A window opens with a green box around each face. Click the window and press `q` to stop.

To use a network stream instead of the webcam, put its address at the end:

```
python cv/detect_faces.py http://PI-ADDRESS:PORT/PATH
```

## Privacy

Never commit face photos, passwords or API keys to this repository.

## Credits

Face detection uses the YuNet model by Shiqi Yu (MIT licence, see `cv/models/YUNET_LICENSE.txt`).
