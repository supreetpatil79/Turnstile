"""IP cameras and recorders: find them, get their stream URLs, and check each stream is fit for purpose.

    python -m turnstile discover                       # ONVIF WS-Discovery on the local network
    python -m turnstile onvif --host 10.0.0.21 --user viewer --password-env CAM_PASS
                                                       # profiles: encoder settings + RTSP URI per profile
    python -m turnstile probe-stream --url rtsp://...  # codec, size, fps, GOP, bitrate, VBR or CBR, verdict

probe-stream reads packets only (no decoding), so it is cheap enough to run against every camera
of a site. Its verdict answers the question the activity scheduler depends on: does this stream's
compressed frame size move with what is in front of the camera?

Credentials are never printed: URLs are shown with the password masked.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import socket
import time
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import numpy as np

# Common RTSP paths. Main = recording stream, sub = analytics stream. Verify per model: firmware varies.
VENDOR_URLS = {
    "hikvision": ("/Streaming/Channels/{ch}01", "/Streaming/Channels/{ch}02"),
    "dahua": ("/cam/realmonitor?channel={ch}&subtype=0", "/cam/realmonitor?channel={ch}&subtype=1"),
    "uniview": ("/unicast/c{ch}/s0/live", "/unicast/c{ch}/s1/live"),
    "axis": ("/axis-media/media.amp?camera={ch}", "/axis-media/media.amp?camera={ch}&resolution=640x360"),
}


def vendor_url(
    vendor: str,
    host: str,
    channel: int = 1,
    stream: str = "sub",
    user: str | None = None,
    password: str | None = None,
    port: int = 554,
) -> str:
    main, sub = VENDOR_URLS[vendor]
    path = (sub if stream == "sub" else main).format(ch=channel)
    auth = f"{quote(user, safe='')}:{quote(password or '', safe='')}@" if user else ""
    return f"rtsp://{auth}{host}:{port}{path}"


def mask(url: str) -> str:
    """rtsp://user:secret@host/... -> rtsp://user:***@host/..."""
    parts = urlsplit(url)
    if parts.password is None:
        return url
    netloc = f"{parts.username}:***@{parts.hostname}" + (f":{parts.port}" if parts.port else "")
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


# --- ONVIF WS-Discovery -----------------------------------------------------------------

WSD_ADDR = ("239.255.255.250", 3702)
NS = {
    "s": "http://www.w3.org/2003/05/soap-envelope",
    "a": "http://schemas.xmlsoap.org/ws/2004/08/addressing",
    "d": "http://schemas.xmlsoap.org/ws/2005/04/discovery",
    "dn": "http://www.onvif.org/ver10/network/wsdl",
    "trt": "http://www.onvif.org/ver10/media/wsdl",
    "tt": "http://www.onvif.org/ver10/schema",
    "tds": "http://www.onvif.org/ver10/device/wsdl",
}


def probe_message(message_id: str | None = None) -> bytes:
    mid = message_id or f"uuid:{uuid.uuid4()}"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="{NS["s"]}" xmlns:a="{NS["a"]}" xmlns:d="{NS["d"]}" xmlns:dn="{NS["dn"]}">
 <s:Header>
  <a:Action s:mustUnderstand="1">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</a:Action>
  <a:MessageID>{mid}</a:MessageID>
  <a:To s:mustUnderstand="1">urn:schemas-xmlsoap-org:ws:2005:04:discovery</a:To>
 </s:Header>
 <s:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></s:Body>
</s:Envelope>""".encode()


@dataclass
class Device:
    address: str  # endpoint reference (stable device id)
    xaddrs: list[str]  # ONVIF device service URLs
    name: str = ""
    hardware: str = ""
    scopes: list[str] = field(default_factory=list)


def parse_probe_match(xml: bytes) -> list[Device]:
    root = ET.fromstring(xml)
    out = []
    for m in root.iter(f"{{{NS['d']}}}ProbeMatch"):
        addr = m.findtext("a:EndpointReference/a:Address", default="", namespaces=NS)
        xaddrs = (m.findtext("d:XAddrs", default="", namespaces=NS) or "").split()
        scopes = (m.findtext("d:Scopes", default="", namespaces=NS) or "").split()
        out.append(Device(addr, xaddrs, _scope(scopes, "name"), _scope(scopes, "hardware"), scopes))
    return out


def _scope(scopes: list[str], kind: str) -> str:
    """Value of an ONVIF scope like onvif://www.onvif.org/name/Lobby%20North."""
    for s in scopes:
        if f"/{kind}/" in s:
            return unquote(s.split(f"/{kind}/", 1)[1])
    return ""


def discover(timeout_s: float = 3.0, interface_ip: str | None = None) -> list[Device]:
    """Multicast a WS-Discovery probe and collect ONVIF video devices that answer."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
    if interface_ip:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(interface_ip))
    sock.settimeout(0.5)
    sock.sendto(probe_message(), WSD_ADDR)
    found: dict[str, Device] = {}
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        try:
            data, _ = sock.recvfrom(65535)
        except TimeoutError:
            continue
        try:
            for d in parse_probe_match(data):
                found[d.address] = d
        except ET.ParseError:
            continue
    sock.close()
    return list(found.values())


# --- ONVIF media: profiles and stream URIs -----------------------------------------------


def ws_security(user: str, password: str, nonce: bytes | None = None, created: str | None = None) -> str:
    """WS-Security UsernameToken with PasswordDigest = base64(sha1(nonce + created + password))."""
    nonce = nonce or os.urandom(16)
    created = created or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + password.encode()).digest()).decode()
    return f"""<Security s:mustUnderstand="1" xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd">
 <UsernameToken>
  <Username>{user}</Username>
  <Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">{digest}</Password>
  <Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">{base64.b64encode(nonce).decode()}</Nonce>
  <Created xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd">{created}</Created>
 </UsernameToken>
</Security>"""


def _soap(url: str, body: str, user: str | None, password: str | None, timeout: float = 5.0) -> ET.Element:
    header = f"<s:Header>{ws_security(user, password or '')}</s:Header>" if user else ""
    env = (
        f'<?xml version="1.0" encoding="UTF-8"?><s:Envelope xmlns:s="{NS["s"]}">'
        f"{header}<s:Body>{body}</s:Body></s:Envelope>"
    )
    req = urllib.request.Request(
        url, data=env.encode(), headers={"Content-Type": "application/soap+xml; charset=utf-8"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return ET.fromstring(r.read())


@dataclass
class Profile:
    token: str
    name: str
    encoding: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    bitrate_kbps: int = 0
    gov_length: int = 0  # GOP in frames
    uri: str = ""


def parse_profiles(root: ET.Element) -> list[Profile]:
    out = []
    for p in root.iter(f"{{{NS['trt']}}}Profiles"):
        prof = Profile(p.get("token", ""), p.findtext("tt:Name", default="", namespaces=NS))
        vec = p.find("tt:VideoEncoderConfiguration", NS)
        if vec is not None:
            prof.encoding = vec.findtext("tt:Encoding", default="", namespaces=NS)
            prof.width = int(vec.findtext("tt:Resolution/tt:Width", default="0", namespaces=NS))
            prof.height = int(vec.findtext("tt:Resolution/tt:Height", default="0", namespaces=NS))
            prof.fps = float(vec.findtext("tt:RateControl/tt:FrameRateLimit", default="0", namespaces=NS))
            prof.bitrate_kbps = int(vec.findtext("tt:RateControl/tt:BitrateLimit", default="0", namespaces=NS))
            gov = vec.findtext("tt:H264/tt:GovLength", default="", namespaces=NS) or vec.findtext(
                "tt:H265/tt:GovLength", default="0", namespaces=NS
            )
            prof.gov_length = int(gov or 0)
        out.append(prof)
    return out


def onvif_profiles(host: str, user: str | None, password: str | None, port: int = 80) -> list[Profile]:
    """Media profiles with encoder settings and RTSP URIs (ONVIF Profile S)."""
    device = f"http://{host}:{port}/onvif/device_service"
    caps = _soap(
        device,
        '<GetCapabilities xmlns="http://www.onvif.org/ver10/device/wsdl"><Category>Media</Category></GetCapabilities>',
        user,
        password,
    )
    media = caps.findtext(".//tt:Media/tt:XAddr", default=device, namespaces=NS)
    profiles = parse_profiles(
        _soap(media, '<GetProfiles xmlns="http://www.onvif.org/ver10/media/wsdl"/>', user, password)
    )
    for p in profiles:
        body = (
            f'<GetStreamUri xmlns="http://www.onvif.org/ver10/media/wsdl"><StreamSetup>'
            f'<Stream xmlns="http://www.onvif.org/ver10/schema">RTP-Unicast</Stream>'
            f'<Transport xmlns="http://www.onvif.org/ver10/schema"><Protocol>RTSP</Protocol></Transport>'
            f"</StreamSetup><ProfileToken>{p.token}</ProfileToken></GetStreamUri>"
        )
        p.uri = _soap(media, body, user, password).findtext(".//tt:Uri", default="", namespaces=NS)
    return profiles


# --- stream probe --------------------------------------------------------------------------


@dataclass
class StreamReport:
    url: str
    codec: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    seconds: float = 0.0
    bitrate_kbps: float = 0.0
    gop_frames: list[int] = field(default_factory=list)
    keyframe_kb: float = 0.0
    p_frame_kb_median: float = 0.0
    p_frame_cv: float = 0.0  # spread of P-frame sizes: near 0 = padded to a constant rate
    rate_control: str = ""
    verdict: list[str] = field(default_factory=list)


def assess(sizes: list[int], keys: list[bool], fps: float) -> dict:
    """Rate-control and GOP analysis from packet sizes alone."""
    sizes_a, keys_a = np.array(sizes, float), np.array(keys, bool)
    kidx = np.flatnonzero(keys_a)
    gops = np.diff(kidx).astype(int).tolist() if len(kidx) > 1 else []
    p = sizes_a[~keys_a]
    k = sizes_a[keys_a]
    p_med = float(np.median(p)) if len(p) else 0.0
    cv = float(np.std(p) / np.mean(p)) if len(p) and np.mean(p) > 0 else 0.0
    ratio = float(np.median(k) / p_med) if len(k) and p_med else 0.0
    # CBR pads quiet frames up to the rate, so P-frames are large and uniform next to the keyframe
    rate = "CBR-like" if (ratio < 6 and cv < 0.35) else "VBR-like"
    verdict = []
    if rate == "CBR-like":
        verdict.append(
            "frame size is padded to a constant rate: the activity signal is weak; "
            "set this stream to VBR on the camera or NVR"
        )
    else:
        verdict.append("VBR: compressed frame size follows scene change; usable for activity scheduling")
    if gops:
        worst = max(gops) / fps if fps else 0  # the longest gap bounds wake-up backlog and reconnect wait
        if len(set(gops)) > 2 and max(gops) > 2 * min(gops):
            verdict.append(
                "GOP varies (a vendor 'smart codec'?): keyframes are rare in quiet scenes, so idle cameras get "
                "few keyframe looks; consider a fixed GOP on the analytics stream"
            )
        if worst > 4:
            verdict.append(
                f"long GOP (up to {worst:.1f} s): wake-ups decode up to {worst:.1f} s of backlog and reconnects "
                "wait that long for a keyframe; 1-2 s is better for analytics"
            )
    return {
        "gop_frames": gops,
        "keyframe_kb": round(float(np.median(k)) / 1000, 1) if len(k) else 0.0,
        "p_frame_kb_median": round(p_med / 1000, 2),
        "p_frame_cv": round(cv, 2),
        "rate_control": rate,
        "verdict": verdict,
    }


def probe_stream(url: str, seconds: float = 20.0) -> StreamReport:
    import av

    opts = {"rtsp_transport": "tcp"} if url.startswith("rtsp") else {}
    rep = StreamReport(mask(url))
    sizes, keys = [], []
    t0 = time.monotonic()
    with av.open(url, options=opts, timeout=(10, 10)) as c:
        st = c.streams.video[0]
        cc = st.codec_context
        rep.codec, rep.width, rep.height = cc.name, cc.width, cc.height
        rep.fps = float(st.average_rate or st.guessed_rate or 0)
        first_pts = last_pts = None
        for pkt in c.demux(st):
            if not pkt.size:
                continue
            sizes.append(pkt.size)
            keys.append(bool(pkt.is_keyframe))
            if pkt.pts is not None:
                ts = float(pkt.pts * st.time_base)
                first_pts = ts if first_pts is None else first_pts
                last_pts = ts
            # live streams: stop on wall time; files: stop on media time
            if time.monotonic() - t0 > seconds or (
                last_pts is not None and first_pts is not None and last_pts - first_pts > seconds
            ):
                break
    span = (
        (last_pts - first_pts)
        if (first_pts is not None and last_pts is not None and last_pts > first_pts)
        else time.monotonic() - t0
    )
    rep.seconds = round(span, 1)
    rep.bitrate_kbps = round(sum(sizes) * 8 / max(span, 1e-3) / 1000, 1)
    for k, v in assess(sizes, keys, rep.fps).items():
        setattr(rep, k, v)
    if rep.width * rep.height > 1280 * 720:
        rep.verdict.append(f"{rep.width}x{rep.height}: use the substream for detection and keep this one for recording")
    return rep


def report_dict(rep: StreamReport) -> dict:
    d = asdict(rep)
    gops = d.pop("gop_frames")
    d["gop_frames"] = {"median": int(np.median(gops)), "min": min(gops), "max": max(gops)} if gops else None
    return d


_SECRET = re.compile(r"(rtsp://[^:/@\s]+:)[^@\s]+@")


def scrub(text: str) -> str:
    """Mask any credentials embedded in RTSP URLs inside free text (logs, errors)."""
    return _SECRET.sub(r"\1***@", text)
