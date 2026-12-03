import base64
import hashlib
import xml.etree.ElementTree as ET

import numpy as np

from turnstile.nvr import assess, mask, parse_probe_match, parse_profiles, probe_message, scrub, vendor_url, ws_security

PROBE_MATCH = b"""<?xml version="1.0" encoding="UTF-8"?>
<SOAP-ENV:Envelope xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope"
  xmlns:wsa="http://schemas.xmlsoap.org/ws/2004/08/addressing"
  xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
 <SOAP-ENV:Body><d:ProbeMatches><d:ProbeMatch>
  <wsa:EndpointReference><wsa:Address>urn:uuid:4419-cam-01</wsa:Address></wsa:EndpointReference>
  <d:Types>dn:NetworkVideoTransmitter</d:Types>
  <d:Scopes>onvif://www.onvif.org/type/video_encoder onvif://www.onvif.org/name/Lobby%20North onvif://www.onvif.org/hardware/DS-2CD2143</d:Scopes>
  <d:XAddrs>http://10.0.0.21/onvif/device_service http://[fe80::1]/onvif/device_service</d:XAddrs>
 </d:ProbeMatch></d:ProbeMatches></SOAP-ENV:Body>
</SOAP-ENV:Envelope>"""

PROFILES = b"""<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:trt="http://www.onvif.org/ver10/media/wsdl"
  xmlns:tt="http://www.onvif.org/ver10/schema"><s:Body><trt:GetProfilesResponse>
 <trt:Profiles token="Profile_1"><tt:Name>mainStream</tt:Name>
  <tt:VideoEncoderConfiguration><tt:Encoding>H264</tt:Encoding>
   <tt:Resolution><tt:Width>1920</tt:Width><tt:Height>1080</tt:Height></tt:Resolution>
   <tt:RateControl><tt:FrameRateLimit>25</tt:FrameRateLimit><tt:BitrateLimit>4096</tt:BitrateLimit></tt:RateControl>
   <tt:H264><tt:GovLength>50</tt:GovLength></tt:H264></tt:VideoEncoderConfiguration></trt:Profiles>
 <trt:Profiles token="Profile_2"><tt:Name>subStream</tt:Name>
  <tt:VideoEncoderConfiguration><tt:Encoding>H264</tt:Encoding>
   <tt:Resolution><tt:Width>640</tt:Width><tt:Height>360</tt:Height></tt:Resolution>
   <tt:RateControl><tt:FrameRateLimit>15</tt:FrameRateLimit><tt:BitrateLimit>512</tt:BitrateLimit></tt:RateControl>
   <tt:H264><tt:GovLength>30</tt:GovLength></tt:H264></tt:VideoEncoderConfiguration></trt:Profiles>
</trt:GetProfilesResponse></s:Body></s:Envelope>"""


def test_parse_probe_match():
    (d,) = parse_probe_match(PROBE_MATCH)
    assert d.address == "urn:uuid:4419-cam-01"
    assert d.xaddrs[0] == "http://10.0.0.21/onvif/device_service"
    assert d.name == "Lobby North"
    assert d.hardware == "DS-2CD2143"


def test_probe_message_is_valid_soap():
    root = ET.fromstring(probe_message("uuid:test"))
    assert root.tag.endswith("Envelope")
    assert b"NetworkVideoTransmitter" in probe_message()


def test_parse_profiles():
    main, sub = parse_profiles(ET.fromstring(PROFILES))
    assert (main.width, main.height, main.fps, main.bitrate_kbps, main.gov_length) == (1920, 1080, 25.0, 4096, 50)
    assert sub.name == "subStream"
    assert sub.width == 640
    assert sub.gov_length == 30


def test_ws_security_digest_follows_the_spec():
    nonce, created = b"0123456789abcdef", "2026-12-03T10:00:00Z"
    xml = ws_security("viewer", "secret", nonce, created)
    expected = base64.b64encode(hashlib.sha1(nonce + created.encode() + b"secret").digest()).decode()
    assert expected in xml
    assert "secret<" not in xml


def test_vendor_urls_and_masking():
    u = vendor_url("hikvision", "10.0.0.5", channel=3, stream="sub", user="viewer", password="p@ss:word")
    assert u.endswith("/Streaming/Channels/302")
    assert "p%40ss%3Aword" in u
    assert vendor_url("dahua", "nvr", 2, "main").endswith("channel=2&subtype=0")
    assert mask(u) == "rtsp://viewer:***@10.0.0.5:554/Streaming/Channels/302"
    assert (
        scrub(f"failed to open {u}: timeout")
        == "failed to open rtsp://viewer:***@10.0.0.5:554/Streaming/Channels/302: timeout"
    )


def _stream(p_sizes, gop=50, key=7000):
    sizes, keys = [], []
    i = 0
    while i < len(p_sizes):
        sizes.append(key)
        keys.append(True)
        chunk = p_sizes[i : i + gop - 1]
        sizes += list(chunk)
        keys += [False] * len(chunk)
        i += gop - 1
    return sizes, keys


def test_assess_tells_cbr_from_vbr():
    rng = np.random.default_rng(0)
    cbr = assess(*_stream(list(rng.normal(14000, 1500, 500).astype(int)), key=40000), fps=25)
    vbr = assess(*_stream(list(rng.choice([60, 70, 300, 900], 500))), fps=25)
    assert cbr["rate_control"] == "CBR-like"
    assert "VBR" in cbr["verdict"][0]
    assert vbr["rate_control"] == "VBR-like"
    assert vbr["gop_frames"][0] == 50


def test_assess_flags_smart_codec_and_long_gop():
    sizes, keys = [], []
    for g in (25, 250, 25, 300, 25):  # dynamic GOP, as "smart" codecs do in quiet scenes
        sizes += [7000] + [60] * (g - 1)
        keys += [True] + [False] * (g - 1)
    sizes.append(7000)
    keys.append(True)
    v = " ".join(assess(sizes, keys, fps=25)["verdict"])
    assert "smart codec" in v
    assert "long GOP" in v
