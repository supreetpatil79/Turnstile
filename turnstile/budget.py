"""Network and storage budget: what stays in the building, what goes up, what it costs.

Every price is an input with a placeholder default, labelled as an assumption in the
output; replace them with real quotes before using the numbers for a decision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

GB = 1e9


@dataclass
class Site:
    cams: int = 30
    main_mbps: float = 3.0  # per camera, recording stream (posting: 60-120 Mbit/s for 30 cameras)
    sub_mbps: float = 0.5  # per camera, analytics substream
    uplink_mbps: float = 100.0
    uplink_headroom: float = 0.5  # never plan to use more than this share of the uplink
    retention_days: int = 30
    report_every_min: float = 15.0
    report_bytes: int = 700  # measured: one 15-min report from `turnstile analytics` (uplink.jsonl)
    alerts_per_day: float = 20.0
    alert_clip_s: float = 10.0  # evidence clip per alert, cut from the substream
    # --- assumptions: replace with quotes ---
    drive_tb: float = 8.0
    drive_cost: float = 180.0  # per surveillance drive, USD
    cloud_storage_per_gb_month: float = 0.023  # USD, object storage
    cloud_gpu_per_hour: float = 0.80  # USD, one inference GPU instance
    cloud_gpus_for_site: float = 1.0
    onsite_box_cost: float = 2500.0  # USD, one GPU box (e.g. RTX 4070 class), one-off
    onsite_box_watts: float = 350.0
    power_per_kwh: float = 0.10  # USD


def _gb_per_day(mbps: float) -> float:
    return mbps * 1e6 * 86400 / 8 / GB


def budget(s: Site) -> dict:
    main_total = s.cams * s.main_mbps
    sub_total = s.cams * s.sub_mbps
    usable = s.uplink_mbps * s.uplink_headroom
    reports_per_day = 24 * 60 / s.report_every_min
    alert_bytes = s.alerts_per_day * s.alert_clip_s * s.sub_mbps * 1e6 / 8
    report_day_bytes = reports_per_day * s.report_bytes

    onsite_gb_day = _gb_per_day(main_total)
    onsite_tb = onsite_gb_day * s.retention_days / 1000
    drives = max(1, int(-(-onsite_tb * 1.2 // s.drive_tb)))  # 20% spare, round up

    options = {
        "A_all_on_site": {
            "what_goes_up": "15-min reports + alert clips",
            "uplink_mbps_avg": round((report_day_bytes + alert_bytes) * 8 / 86400 / 1e6, 4),
            "uplink_gb_per_day": round((report_day_bytes + alert_bytes) / GB, 3),
            "uplink_share": round((report_day_bytes + alert_bytes) * 8 / 86400 / 1e6 / s.uplink_mbps, 6),
            "feasible": True,
            "monthly_usd": round(s.onsite_box_watts / 1000 * 24 * 30 * s.power_per_kwh, 1),
            "one_off_usd": round(s.onsite_box_cost + drives * s.drive_cost, 0),
        },
        "B_substreams_to_cloud": {
            "what_goes_up": "every camera's substream, analysed in the cloud",
            "uplink_mbps_avg": round(sub_total, 2),
            "uplink_gb_per_day": round(_gb_per_day(sub_total), 1),
            "uplink_share": round(sub_total / s.uplink_mbps, 3),
            "feasible": sub_total <= usable,
            "monthly_usd": round(s.cloud_gpu_per_hour * s.cloud_gpus_for_site * 24 * 30, 0),
            "one_off_usd": round(drives * s.drive_cost, 0),
            "fails_when": (
                "the uplink drops: analytics stop, and the backlog competes with live traffic when it returns"
            ),
        },
        "C_main_streams_to_cloud": {
            "what_goes_up": "full recording streams",
            "uplink_mbps_avg": round(main_total, 1),
            "uplink_gb_per_day": round(_gb_per_day(main_total), 0),
            "uplink_share": round(main_total / s.uplink_mbps, 2),
            "feasible": main_total <= usable,
            "monthly_usd": round(
                s.cloud_gpu_per_hour * s.cloud_gpus_for_site * 24 * 30
                + _gb_per_day(main_total) * s.retention_days * s.cloud_storage_per_gb_month,
                0,
            ),
            "one_off_usd": 0,
        },
    }
    return {
        "site": asdict(s),
        "video": {
            "main_mbps_total": round(main_total, 1),
            "sub_mbps_total": round(sub_total, 1),
            "recording_gb_per_day": round(onsite_gb_day, 0),
            "retention_tb": round(onsite_tb, 1),
            "drives": drives,
        },
        "options": options,
    }


def to_markdown(b: dict) -> str:
    s, v, o = b["site"], b["video"], b["options"]
    lines = [
        f"# Budget: {s['cams']} cameras, {s['uplink_mbps']:.0f} Mbit/s uplink",
        "",
        f"- Recording: {v['main_mbps_total']} Mbit/s, **{v['recording_gb_per_day']:.0f} GB/day**, "
        f"{v['retention_tb']} TB for {s['retention_days']} days "
        f"({v['drives']} x {s['drive_tb']:.0f} TB drives incl. 20% spare)",
        f"- Analytics substreams: {v['sub_mbps_total']} Mbit/s",
        "",
        "| option | goes up | uplink avg | share of uplink | feasible | one-off (USD) | monthly (USD) |",
        "|---|---|---:|---:|:---:|---:|---:|",
    ]
    for name, x in o.items():
        lines.append(
            f"| {name} | {x['what_goes_up']} | {x['uplink_mbps_avg']} Mbit/s | {100 * x['uplink_share']:.2f}% | "
            f"{'yes' if x['feasible'] else 'no'} | {x['one_off_usd']:,.0f} | {x['monthly_usd']:,.0f} |"
        )
    lines += [
        "",
        "Prices are placeholder assumptions (see `--help`), not quotes. "
        f"Uplink headroom rule: plan for at most {100 * s['uplink_headroom']:.0f}% of the link.",
        "",
        "**Runs live:** decode substreams, detect, track, place on the floor plan, merge across cameras, alerts.  ",
        "**Waits:** ReID re-linking across blind spots, nightly recount of recorded footage to audit the live "
        "numbers, model-improvement sampling.  ",
        "**Never leaves the building:** video, frames, appearance embeddings. Only counts, queues, heatmaps and "
        f"alert metadata go up (~{o['A_all_on_site']['uplink_gb_per_day'] * 1000:.0f} MB/day).",
    ]
    return "\n".join(lines) + "\n"
