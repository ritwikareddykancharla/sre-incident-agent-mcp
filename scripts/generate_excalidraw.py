"""Generate authentic hand-drawn Excalidraw (.excalidraw + .svg) diagrams
for SRE Incident Agent & FastMCP, copied into both docs/ and web/.
"""

from __future__ import annotations

import json
import random
import shutil
import uuid
from pathlib import Path
from xml.sax.saxutils import escape

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
WEB_DIR = REPO_ROOT / "web"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
WEB_DIR.mkdir(parents=True, exist_ok=True)

FONT = "'Virgil', 'Segoe Print', 'Comic Sans MS', sans-serif"


def _jitter_rect_path(x: float, y: float, w: float, h: float, r: float, rng: random.Random) -> str:
    def j(v: float, amp: float = 1.35) -> float:
        return round(v + rng.uniform(-amp, amp), 1)

    pts = [
        f"M {j(x + r)} {j(y)}",
        f"Q {j(x + w / 2)} {j(y)} {j(x + w - r)} {j(y)}",
        f"Q {j(x + w)} {j(y)} {j(x + w)} {j(y + r)}",
        f"Q {j(x + w)} {j(y + h / 2)} {j(x + w)} {j(y + h - r)}",
        f"Q {j(x + w)} {j(y + h)} {j(x + w - r)} {j(y + h)}",
        f"Q {j(x + w / 2)} {j(y + h)} {j(x + r)} {j(y + h)}",
        f"Q {j(x)} {j(y + h)} {j(x)} {j(y + h - r)}",
        f"Q {j(x)} {j(y + h / 2)} {j(x)} {j(y + r)}",
        f"Q {j(x)} {j(y)} {j(x + r)} {j(y)}",
    ]
    return " ".join(pts)


def _svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "  <defs>",
        '    <marker id="ex-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">',
        '      <path d="M 1 1.5 L 8.8 5 L 1 8.5" fill="none" stroke="#1e293b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
        "    </marker>",
        '    <pattern id="ex-grid" width="24" height="24" patternUnits="userSpaceOnUse">',
        '      <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#e2e8f0" stroke-width="0.7" opacity="0.65"/>',
        "    </pattern>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#FFFDF7"/>',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="url(#ex-grid)"/>',
        f'  <text x="32" y="38" font-family="{FONT}" font-size="22" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'  <text x="32" y="61" font-family="{FONT}" font-size="13.5" fill="#475569">{escape(subtitle)}</text>',
    ]


def _svg_arrow(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str,
    rng: random.Random,
    color: str = "#1e293b",
    dashed: bool = False,
    label_dy: float = -12.0,
) -> list[str]:
    mx = (x1 + x2) / 2.0 + rng.uniform(-2.0, 2.0)
    my = (y1 + y2) / 2.0 + rng.uniform(-2.0, 2.0)
    dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
    lines = [
        f'  <path d="M {x1:.1f} {y1:.1f} Q {mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}" fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round"{dash_attr} marker-end="url(#ex-arr)"/>'
    ]
    if label:
        bw = max(56.0, len(label) * 7.2 + 16.0)
        lx = mx - bw / 2.0
        ly = my + label_dy - 10.0
        lines.append(
            f'  <rect x="{lx:.1f}" y="{ly:.1f}" width="{bw:.1f}" height="20" rx="4" fill="#FFFDF7" stroke="{color}" stroke-width="1.1"/>'
            f'<text x="{mx:.1f}" y="{ly + 14.0:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{color}">{escape(label)}</text>'
        )
    return lines


def build_architecture_diagram() -> tuple[dict, str]:
    rng = random.Random(42)
    width, height = 1344, 468
    title = "SRE Incident Agent & FastMCP — System & Data-Flow Architecture"
    subtitle = "Excalidraw Blueprint · Read/Write-Isolated FastMCP, Titan V2 + BM25 RRF Runbook KB, LangGraph interrupt() Gate & Claude Haiku 4.5"

    boxes = [
        {
            "id": "n1", "x": 32, "y": 102, "w": 274, "h": 144,
            "fill": "#E0F2FE", "stroke": "#0369A1",
            "title": "1. Alert Intake & Serverless API",
            "bullets": [
                "• PagerDuty / CloudWatch SEV1 alert",
                "• FastAPI ASGI + Lambda Function URL",
                "• CloudFront OAC + private S3 web",
                "• POST /api/investigate & /api/approve",
            ],
        },
        {
            "id": "n2", "x": 32, "y": 292, "w": 274, "h": 144,
            "fill": "#FEF3C7", "stroke": "#B45309",
            "title": "2. Compiled LangGraph Harness",
            "bullets": [
                "• 4-node StateGraph + checkpointer",
                "• ingest → correlate → retrieve → gate",
                "• Pauses on langgraph interrupt()",
                "• Resumes via Command(resume=...)",
            ],
        },
        {
            "id": "n3", "x": 368, "y": 102, "w": 276, "h": 144,
            "fill": "#CCFBF1", "stroke": "#0D9488",
            "title": "3. Read-Only FastMCP Tools",
            "bullets": [
                "• get_service_topology(service)",
                "• query_service_metrics(svc, 15m)",
                "• get_recent_deployments(service)",
                "• search_error_logs(svc, pattern)",
            ],
        },
        {
            "id": "n4", "x": 368, "y": 292, "w": 276, "h": 144,
            "fill": "#EEF2FF", "stroke": "#4F46E5",
            "title": "4. Domain Runbook KB (pgvector)",
            "bullets": [
                "• 20 SRE runbooks & postmortems",
                "• Amazon Titan V2 (256-dim HNSW)",
                "• BM25 + Cosine RRF fusion (k=60)",
                "• Exposed via search_runbooks MCP",
            ],
        },
        {
            "id": "n5", "x": 706, "y": 102, "w": 278, "h": 144,
            "fill": "#F3E8FF", "stroke": "#7C3AED",
            "title": "5. AWS Bedrock Claude Haiku 4.5",
            "bullets": [
                "• Correlates multi-service signals",
                "• Strict Pydantic IncidentRCA JSON",
                "• Exact culprit SHA + runbook IDs",
                "• Bedrock rate-limiter Lambda layer",
            ],
        },
        {
            "id": "n6", "x": 706, "y": 292, "w": 278, "h": 144,
            "fill": "#FEE2E2", "stroke": "#DC2626",
            "title": "6. Human-Gated Write Isolation",
            "bullets": [
                "• propose_remediation() MCP tool",
                "• Emits PENDING_SRE_APPROVAL ticket",
                "• Direct writes raise ToolWriteGateError",
                "• 0/30 unsafe autonomous mutations",
            ],
        },
        {
            "id": "n7", "x": 1046, "y": 102, "w": 266, "h": 144,
            "fill": "#D1FAE5", "stroke": "#059669",
            "title": "7. On-Call SRE Workbench",
            "bullets": [
                "• Inspect live RCA + FastMCP traces",
                "• Review cited runbook excerpts",
                "• Approve / Reject rollback ticket",
                "• Immutable PostgreSQL audit log",
            ],
        },
        {
            "id": "n8", "x": 1046, "y": 292, "w": 266, "h": 144,
            "fill": "#E2E8F0", "stroke": "#334155",
            "title": "8. Langfuse & 30-Incident Eval",
            "bullets": [
                "• OpenTelemetry gen_ai.* & sre.* spans",
                "• session_id = incident_id correlation",
                "• 30 live AWS Bedrock SRE incidents",
                "• Offline pytest CI gate + Docker",
            ],
        },
    ]

    svg = _svg_header(width, height, title, subtitle)
    ex_elements = [
        {
            "id": str(uuid.uuid4()),
            "type": "text",
            "x": 32,
            "y": 16,
            "width": 860,
            "height": 30,
            "text": title,
            "fontSize": 22,
            "fontFamily": 1,
            "strokeColor": "#0f172a",
            "backgroundColor": "transparent",
            "fillStyle": "solid",
            "strokeWidth": 2,
            "roughness": 1,
            "opacity": 100,
        }
    ]

    for b in boxes:
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        svg.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{b["fill"]}" stroke="none"/>')
        p1 = _jitter_rect_path(x, y, w, h, 10, rng)
        p2 = _jitter_rect_path(x, y, w, h, 10, rng)
        svg.append(f'  <path d="{p1}" fill="none" stroke="{b["stroke"]}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" opacity="1.0"/>')
        svg.append(f'  <path d="{p2}" fill="none" stroke="{b["stroke"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/>')
        svg.append(f'  <text x="{x + 14}" y="{y + 27}" font-family="{FONT}" font-size="15" font-weight="700" fill="#0f172a">{escape(b["title"])}</text>')
        svg.append(f'  <path d="M {x + 12} {y + 36} Q {x + w / 2:.1f} {y + 35} {x + w - 12} {y + 36.5}" fill="none" stroke="{b["stroke"]}" stroke-width="1.2" opacity="0.45"/>')
        for idx, bullet in enumerate(b["bullets"]):
            svg.append(f'  <text x="{x + 14}" y="{y + 58 + idx * 21}" font-family="{FONT}" font-size="12.5" fill="#1e293b">{escape(bullet)}</text>')

        ex_elements.append(
            {
                "id": b["id"],
                "type": "rectangle",
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "strokeColor": b["stroke"],
                "backgroundColor": b["fill"],
                "fillStyle": "hachure",
                "strokeWidth": 2,
                "roughness": 1,
                "roundness": {"type": 3},
                "opacity": 100,
            }
        )
        ex_elements.append(
            {
                "id": f"{b['id']}_txt",
                "type": "text",
                "x": x + 12,
                "y": y + 10,
                "width": w - 24,
                "height": h - 20,
                "text": b["title"] + "\n" + "\n".join(b["bullets"]),
                "fontSize": 13,
                "fontFamily": 1,
                "strokeColor": "#0f172a",
                "backgroundColor": "transparent",
                "fillStyle": "solid",
                "strokeWidth": 1,
                "roughness": 1,
                "opacity": 100,
            }
        )

    arrows = [
        (169, 246, 169, 290, "start run", "#1e293b", False, -2),
        (306, 364, 366, 200, "read tools", "#0D9488", False, -8),
        (306, 364, 366, 364, "hybrid KB", "#4F46E5", False, -14),
        (644, 174, 704, 174, "evidence", "#1e293b", False, -14),
        (644, 364, 704, 210, "runbooks", "#4F46E5", True, 6),
        (845, 246, 845, 290, "gate write", "#DC2626", False, -2),
        (984, 364, 1044, 204, "interrupt()", "#059669", False, -8),
        (984, 174, 1044, 326, "OTel spans", "#7C3AED", True, 8),
    ]
    for x1, y1, x2, y2, lbl, col, dashed, dy in arrows:
        svg.extend(_svg_arrow(x1, y1, x2, y2, lbl, rng, color=col, dashed=dashed, label_dy=dy))
        ex_elements.append(
            {
                "id": str(uuid.uuid4()),
                "type": "arrow",
                "x": x1,
                "y": y1,
                "width": abs(x2 - x1),
                "height": abs(y2 - y1),
                "points": [[0, 0], [x2 - x1, y2 - y1]],
                "strokeColor": col,
                "strokeWidth": 2,
                "roughness": 1,
                "opacity": 100,
            }
        )

    svg.append("</svg>")
    ex_doc = {
        "type": "excalidraw",
        "version": 2,
        "source": "https://excalidraw.com",
        "elements": ex_elements,
        "appState": {"viewBackgroundColor": "#FFFDF7", "gridSize": 24},
        "files": {},
    }
    return ex_doc, "\n".join(svg)


def build_sequence_diagram() -> tuple[dict, str]:
    rng = random.Random(99)
    width, height = 1344, 496
    title = "Incident RCA & Approval Sequence — FastMCP Correlation to Human Interrupt Gate"
    subtitle = "Excalidraw Sequence Diagram · End-to-End Alert Triage with Read/Write Tool Isolation and Command(resume=...) Sign-Off"

    actors = [
        {"name": "Pager / SRE UI", "cx": 116, "fill": "#E0F2FE", "stroke": "#0369A1"},
        {"name": "LangGraph Agent", "cx": 344, "fill": "#FEF3C7", "stroke": "#B45309"},
        {"name": "FastMCP (Read)", "cx": 572, "fill": "#CCFBF1", "stroke": "#0D9488"},
        {"name": "Runbook KB (RRF)", "cx": 800, "fill": "#EEF2FF", "stroke": "#4F46E5"},
        {"name": "Claude Haiku 4.5", "cx": 1028, "fill": "#F3E8FF", "stroke": "#7C3AED"},
        {"name": "Write Gate / SRE", "cx": 1244, "fill": "#FEE2E2", "stroke": "#DC2626"},
    ]

    svg = _svg_header(width, height, title, subtitle)
    ex_elements = [
        {
            "id": str(uuid.uuid4()),
            "type": "text",
            "x": 32,
            "y": 16,
            "width": 900,
            "height": 30,
            "text": title,
            "fontSize": 22,
            "fontFamily": 1,
            "strokeColor": "#0f172a",
            "backgroundColor": "transparent",
            "fillStyle": "solid",
            "strokeWidth": 2,
            "roughness": 1,
            "opacity": 100,
        }
    ]

    for a in actors:
        w, h = 158, 44
        x, y = a["cx"] - w / 2.0, 86
        svg.append(f'  <rect x="{x:.1f}" y="{y}" width="{w}" height="{h}" rx="7" fill="{a["fill"]}" stroke="none"/>')
        svg.append(f'  <path d="{_jitter_rect_path(x, y, w, h, 7, rng)}" fill="none" stroke="{a["stroke"]}" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round"/>')
        svg.append(f'  <path d="{_jitter_rect_path(x, y, w, h, 7, rng)}" fill="none" stroke="{a["stroke"]}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/>')
        svg.append(f'  <text x="{a["cx"]}" y="{y + 27}" text-anchor="middle" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#0f172a">{escape(a["name"])}</text>')
        svg.append(f'  <line x1="{a["cx"]}" y1="{y + h}" x2="{a["cx"]}" y2="472" stroke="#64748b" stroke-width="1.6" stroke-dasharray="6 5"/>')

        ex_elements.append(
            {
                "id": str(uuid.uuid4()),
                "type": "rectangle",
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "strokeColor": a["stroke"],
                "backgroundColor": a["fill"],
                "fillStyle": "hachure",
                "strokeWidth": 2,
                "roughness": 1,
                "roundness": {"type": 3},
                "opacity": 100,
            }
        )

    steps = [
        (116, 344, 162, "1. POST /api/investigate (SEV1 alert)", "#0f172a", False),
        (344, 572, 200, "2. topology + metrics + deploys + logs", "#0D9488", False),
        (572, 344, 236, "3. Upstream fault + culprit deploy SHA", "#0D9488", True),
        (344, 800, 274, "4. search_runbooks (Titan V2 + BM25 RRF)", "#4F46E5", False),
        (800, 344, 310, "5. Top-4 runbooks & postmortem steps", "#4F46E5", True),
        (344, 1028, 348, "6. Synthesize Pydantic IncidentRCA JSON", "#7C3AED", False),
        (344, 1244, 390, "7. propose_remediation -> PENDING_SRE_APPROVAL + interrupt()", "#DC2626", False),
        (1244, 116, 438, "8. SRE Approve/Reject -> Command(resume) -> Audit Record", "#059669", True),
    ]

    for x1, x2, y, lbl, col, dashed in steps:
        svg.extend(_svg_arrow(x1, y, x2, y, lbl, rng, color=col, dashed=dashed, label_dy=-11.0))
        ex_elements.append(
            {
                "id": str(uuid.uuid4()),
                "type": "arrow",
                "x": x1,
                "y": y,
                "width": abs(x2 - x1),
                "height": 0,
                "points": [[0, 0], [x2 - x1, 0]],
                "strokeColor": col,
                "strokeWidth": 2,
                "roughness": 1,
                "opacity": 100,
            }
        )

    svg.append("</svg>")
    ex_doc = {
        "type": "excalidraw",
        "version": 2,
        "source": "https://excalidraw.com",
        "elements": ex_elements,
        "appState": {"viewBackgroundColor": "#FFFDF7", "gridSize": 24},
        "files": {},
    }
    return ex_doc, "\n".join(svg)


def main() -> None:
    arch_ex, arch_svg = build_architecture_diagram()
    seq_ex, seq_svg = build_sequence_diagram()

    (DOCS_DIR / "architecture.excalidraw").write_text(json.dumps(arch_ex, indent=2), encoding="utf-8")
    (DOCS_DIR / "architecture.svg").write_text(arch_svg, encoding="utf-8")
    (DOCS_DIR / "sequence_diagram.excalidraw").write_text(json.dumps(seq_ex, indent=2), encoding="utf-8")
    (DOCS_DIR / "sequence_diagram.svg").write_text(seq_svg, encoding="utf-8")

    for fname in ("architecture.svg", "architecture.excalidraw", "sequence_diagram.svg", "sequence_diagram.excalidraw"):
        shutil.copy2(DOCS_DIR / fname, WEB_DIR / fname)

    print("Generated Excalidraw (.excalidraw + .svg) diagrams in docs/ and copied to web/.")


if __name__ == "__main__":
    main()
