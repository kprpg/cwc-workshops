"""Render postmortems from workshop metrics without running model-written code."""
import json
from datetime import datetime
from io import BytesIO
from typing import Annotated
from xml.sax.saxutils import escape

from pydantic import BaseModel, Field, StringConstraints
from reportlab.graphics.shapes import Drawing, Line, PolyLine, String
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table

from provided import deploys, incidents, metrics

IncidentId = Annotated[str, StringConstraints(pattern=r"^INC-\d{4}$")]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Details = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1600)]
PAGES = {incident["id"]: incident for incident in incidents}


class Finding(BaseModel):
    incident_id: IncidentId
    root_cause: ShortText
    timeline_utc: Details
    evidence: Details
    ruled_out: ShortText
    fix: ShortText


class ActionItem(BaseModel):
    owner_team: ShortText
    priority: ShortText
    action: ShortText


class Postmortem(BaseModel):
    headline: ShortText
    summary: Details
    findings: list[Finding] = Field(min_length=1, max_length=len(PAGES))
    actions: list[ActionItem] = Field(min_length=1, max_length=8)


def _metric_chart(page: dict[str, str]) -> Drawing:
    service, metric = page["signal"].split()[0].split(".")
    series = metrics[service][metric]
    timestamp = datetime.fromisoformat
    # Z is supported by fromisoformat in the Copilot path's Python 3.11+.
    start, end = timestamp(series[0]["ts"]), timestamp(series[-1]["ts"])
    duration = (end - start).total_seconds()
    scale, unit = (100, "%") if metric == "error_rate" else (1, "ms")
    peak = max(row["value"] for row in series) * scale

    chart = Drawing(430, 145)
    left, bottom, width, height = 50, 20, 365, 85

    def x(ts: str) -> float:
        return left + width * (timestamp(ts) - start).total_seconds() / duration

    chart.add(String(left, 130, f"{service} {metric} ({unit}) and deploys"))
    chart.add(Line(left, bottom, left + width, bottom, strokeColor=colors.grey))
    chart.add(Line(left, bottom, left, bottom + height, strokeColor=colors.grey))
    chart.add(String(4, bottom + height - 3, f"{peak:.1f} {unit}", fontSize=8))
    chart.add(String(left, 5, f"{start:%H:%M} UTC", fontSize=8))
    chart.add(String(left + width, 5, f"{end:%H:%M}", fontSize=8, textAnchor="end"))
    for deploy in json.loads(deploys):
        if start <= timestamp(deploy["ts"]) <= end:
            at = x(deploy["ts"])
            chart.add(Line(at, bottom, at, bottom + height, strokeColor=colors.grey, strokeDashArray=[2, 2]))
            chart.add(String(at, 110, deploy["commit"], fontSize=8, textAnchor="middle"))
    positions = [position for row in series
                 for position in (x(row["ts"]), bottom + height * row["value"] * scale / (peak or 1))]
    chart.add(PolyLine(positions, strokeColor=colors.HexColor("#0969da"), strokeWidth=1.5))
    return chart


def render_postmortem(report: Postmortem) -> bytes:
    ids = {finding.incident_id for finding in report.findings}
    if not ids <= PAGES.keys() or len(ids) != len(report.findings):
        raise ValueError("Provide one finding per distinct workshop incident.")

    styles = getSampleStyleSheet()

    def paragraph(text: str, style: str = "BodyText") -> Paragraph:
        return Paragraph(escape(text).replace("\n", "<br/>"), styles[style])

    rows = [[paragraph(label) for label in ("Page", "Service", "Root cause")]]
    for finding in report.findings:
        page = PAGES[finding.incident_id]
        rows.append([paragraph(finding.incident_id), paragraph(page["service"]), paragraph(finding.root_cause)])
    story = [
        paragraph(report.headline, "Title"),
        paragraph(report.summary),
        paragraph("Pages", "Heading2"),
        Table(rows, colWidths=[75, 75, 275], repeatRows=1, style=[
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
        ]),
        _metric_chart(PAGES[report.findings[0].incident_id]),
    ]
    for finding in report.findings:
        story.extend([
            paragraph(finding.incident_id, "Heading2"),
            paragraph(f"Timeline (UTC): {finding.timeline_utc}"),
            paragraph(f"Evidence: {finding.evidence}"),
            paragraph(f"Ruled out: {finding.ruled_out}"),
            paragraph(f"Fix: {finding.fix}"),
        ])
    story.append(paragraph("Action items", "Heading2"))
    for item in report.actions:
        story.append(paragraph(f"{item.priority} | {item.owner_team}: {item.action}"))
    stream = BytesIO()
    SimpleDocTemplate(stream, title=report.headline).build(story)
    return stream.getvalue()
