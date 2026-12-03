# Cameras and recorders

What has to be true of a building's cameras and recorder (NVR) before FloorSense can count on them, and how to check it.

## Checklist for a new site

```bash
turnstile discover --interface <box ip on the camera VLAN>      # ONVIF devices that answer
turnstile onvif --host <camera> --user viewer --password-env CAM_PASS   # profiles: codec, size, fps, bitrate, GOP, URI
turnstile probe-stream --url rtsp://viewer:...@<camera>/<sub> --seconds 30   # measured, not configured
turnstile grab --url ... --out camNN.jpg && turnstile calibrate --image camNN.jpg --cam camNN
```

`onvif` says what a camera is *configured* to send; `probe-stream` measures what it *does* send (GOP, bitrate, VBR or CBR) without decoding. When they disagree, trust the measurement.

## Analytics stream settings

| Setting | Use | Why |
|---|---|---|
| Stream | the substream | 1080p decode for detection costs ~10x a 360p substream for no counting gain; keep the main stream for recording |
| Resolution | 640x360 or 704x576 (D1) | people stay 40-200 px tall at typical mounting heights |
| Frame rate | 10-25 fps | analytics samples ~5 fps; a higher source rate gives the scheduler finer wake-up timing |
| Rate control | **VBR** with a cap | under CBR, quiet frames are padded up to the rate and frame size no longer says whether anything moved |
| GOP | fixed, 1-2 s | bounds wake-up backlog, reconnect wait, and how often an idle camera gets a keyframe look |
| "Smart" codecs (H.264+/H.265+, Smart Codec, Zipstream) | **off** on the analytics stream; fine on the recording stream | they stretch the GOP and drop frame rate in quiet scenes; good for storage, bad for a scheduler that relies on keyframes |
| Codec | H.264 or H.265 | NVDEC decodes both; H.265 halves the bitrate for the same quality |

## Camera or recorder?

Pulling from the NVR is simpler (one address, one credential) but NVRs cap remote streaming: concurrent sessions and outbound bandwidth per box. Thirty substreams through an NVR's remote-viewing path can hit that cap before the network does. Pulling directly from cameras avoids it and leaves recording untouched; it needs the cameras reachable from the GPU box (same VLAN or a route) and costs each camera one more RTSP session. Check the NVR's limit before choosing; `probe-stream` across all cameras at once shows whether it holds.

## Network

- RTSP over TCP (interleaved). UDP drops packets under load, and every lost packet is a corrupt frame until the next keyframe.
- Budget per camera: substream ~0.3-1 Mbit/s, main stream 2-4 Mbit/s. 30 substreams is ~15-30 Mbit/s into the box; the recorder keeps the main streams.
- Cameras usually sit on their own VLAN. ONVIF discovery is multicast and does not cross VLANs: run `discover` from an interface on that VLAN, or list cameras by address.
- The relay (`turnstile relay`) sits in this path in tests, to cut, freeze and throttle links on a schedule; the soak report then says how much each failure cost.

## Time

Cameras, recorder and GPU box on the same NTP server. Cross-camera matching compares positions at the same instant; a camera whose clock is 2 s off puts a walking person 3 m away from where another camera sees them.

## Night

IR illumination and sensor gain raise noise at night, and noise raises every VBR frame's size. The activity scheduler's empty-scene level should be calibrated for day and night separately (it is learned while the building is closed, which is night; confirm a daytime empty level on a holiday or early morning). A camera without calibration runs at full rate: it costs compute, never counts.

## Credentials

A dedicated read-only user per site for streaming and ONVIF. Passwords come from the environment, never the command line, and every URL Turnstile prints or logs is masked (`rtsp://viewer:***@...`).
