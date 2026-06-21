"""Interactive rich-terminal demo of the bioagent-core pipeline.

Runs without any LLM API keys using pre-canned clinical case data.

Usage:
    python scripts/demo.py --case stemi         # STEMI chest pain
    python scripts/demo.py --case drug          # polypharmacy drug interaction
    python scripts/demo.py --case b_symptoms    # ambiguous B-symptoms -> ESCALATE
    python scripts/demo.py --case all           # all three cases in sequence
    python scripts/demo.py --no-delay           # skip animation delays
"""

from __future__ import annotations

import argparse
import asyncio
import time

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

console = Console(highlight=False)
DELAY = 0.35


def sleep(s: float) -> None:
    if DELAY > 0:
        time.sleep(s * DELAY / 0.35)


def render_header(title: str) -> None:
    banner = Text()
    banner.append("  ██████╗ ██╗ ██████╗  █████╗  ██████╗ ███████╗███╗   ██╗████████╗\n", "bold cyan")
    banner.append("  ██╔══██╗██║██╔═══██╗██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝\n", "bold cyan")
    banner.append("  ██████╔╝██║██║   ██║███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║\n", "bold blue")
    banner.append("  ██╔══██╗██║██║   ██║██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║\n", "bold blue")
    banner.append("  ██████╔╝██║╚██████╔╝██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║\n", "bold magenta")
    banner.append("  ╚═════╝ ╚═╝ ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝\n", "bold magenta")
    banner.append("              C O R E  —  biomedical reasoning agent\n", "dim italic")
    console.print(banner)
    console.print(Rule(f"[bold yellow]{title}[/]"))
    sleep(0.5)


def run_stemi() -> None:
    render_header("STEMI — Chest Pain Differential Diagnosis")

    console.print()
    console.print(Rule("[bold blue]◆ INTAKE[/]"))
    sleep(1)
    t = Table(show_header=False, box=box.SIMPLE, pad_edge=False)
    t.add_column("k", style="dim", min_width=16)
    t.add_column("v", style="white")
    t.add_row("Chief complaint", "[bold]Crushing chest pain radiating to left arm, diaphoresis[/]")
    t.add_row("Age / Sex", "65 / male")
    t.add_row("Medications", "aspirin 81mg  ·  metoprolol 25mg  ·  atorvastatin 40mg")
    t.add_row("Lab: Troponin-I", "[red]2.4 ng/mL [HIGH][/]")
    t.add_row("Lab: BNP", "[red]340 pg/mL [HIGH][/]")
    t.add_row("PII", "[dim]patient_id_hash=a1b2c3d4... (HMAC-SHA256, raw MRN never stored)[/]")
    console.print(t)
    sleep(0.8)

    console.print()
    console.print(Rule("[bold blue]◆ ENTITY EXTRACTION[/]"))
    sleep(0.8)
    with Progress(SpinnerColumn(), TextColumn("[cyan]{task.description}"), TimeElapsedColumn(), transient=True) as p:
        p.add_task("Running scispaCy NER (regex fallback) …", total=None)
        time.sleep(0.5 if DELAY > 0 else 0)
    et = Table(show_header=True, header_style="bold dim", box=box.SIMPLE)
    et.add_column("Type", min_width=10)
    et.add_column("Entities")
    et.add_row("[red]DISEASE[/]", "[red]chest pain · myocardial infarction · shortness of breath · hypertension[/]")
    et.add_row("[yellow]CHEMICAL[/]", "[yellow]aspirin · metoprolol · atorvastatin[/]")
    et.add_row("[cyan]GENE/BIO[/]", "[cyan]troponin · BNP[/]")
    console.print(et)
    console.print("  [green]✓[/] 9 entities · 0.31s")
    sleep(0.8)

    console.print()
    console.print(Rule("[bold blue]◆ KNOWLEDGE RETRIEVAL[/]"))
    sleep(0.6)
    with Progress(SpinnerColumn(), TextColumn("[cyan]{task.description}"), BarColumn(bar_width=25), TimeElapsedColumn(), transient=True) as p:
        t1 = p.add_task("[cyan]PubMed ESearch/EFetch …", total=100)
        t2 = p.add_task("[yellow]RxNorm + OpenFDA …", total=100)
        t3 = p.add_task("[magenta]Local KB hybrid BM25+dense …", total=100)
        for _ in range(10):
            p.update(t1, advance=10); p.update(t2, advance=8); p.update(t3, advance=12)
            time.sleep(0.06 if DELAY > 0 else 0)
    rt = Table(show_header=True, header_style="bold dim", box=box.SIMPLE)
    rt.add_column("Source", min_width=10)
    rt.add_column("Title", min_width=45)
    rt.add_column("Score", justify="right")
    rt.add_row("[cyan]PubMed[/]", "Troponin kinetics in STEMI diagnosis", "[green]████████████ 0.92[/]")
    rt.add_row("[cyan]PubMed[/]", "High-sensitivity troponin 0/1h rule-out", "[green]███████████ 0.87[/]")
    rt.add_row("[magenta]LocalKB[/]", "Myocardial Infarction — Biomarkers (Troponin)", "[green]██████████ 0.85[/]")
    console.print(rt)
    console.print(Panel("[bold]aspirin[/] + [bold]metoprolol[/]: [yellow]MODERATE[/] bradycardia risk\n[green]validated ✓ (rxnorm + openfda)[/]", title="[yellow]Drug Interaction Flagged[/]", border_style="yellow", expand=False))
    sleep(0.8)

    console.print()
    console.print(Rule("[bold blue]◆ REASONING[/]"))
    sleep(0.6)
    with Progress(SpinnerColumn(), TextColumn("[cyan]{task.description}"), TimeElapsedColumn(), transient=True) as p:
        p.add_task("Routing to Claude 3.5 Sonnet · Bayesian evidence chain …", total=None)
        time.sleep(1.2 if DELAY > 0 else 0)
    cases = [
        ("STEMI (Inferior Wall)", "I21.19", 0.891, "green", ["troponin-I 2.4 (0.95)", "ST elevation II/III/aVF (0.92)", "radiation pattern (0.82)"], ["no prior cath documented (0.30)"]),
        ("NSTEMI", "I21.4", 0.612, "yellow", ["elevated troponin = myocardial injury (0.75)"], ["ST elevation → STEMI more specific (0.80)"]),
        ("Aortic Dissection", "I71.00", 0.341, "red", ["severe pain, hypertensive (0.55)"], ["no pulse differential (0.85)", "troponin pattern → ACS (0.70)"]),
    ]
    for i, (label, icd, score, color, ev_for, ev_against) in enumerate(cases, 1):
        bar = "█" * int(score * 16) + "░" * (16 - int(score * 16))
        h = Text()
        h.append(f"  #{i} ", style="bold dim")
        h.append(f"{label} [{icd}]", style=f"bold {color}")
        h.append(f"  {bar} {score:.3f}", style=color)
        console.print(h)
        for e in ev_for:
            console.print(f"      [green]+[/] {e}")
        for e in ev_against:
            console.print(f"      [red]-[/] {e}")
        sleep(0.4)

    console.print()
    console.print(Rule("[bold blue]◆ SAFETY CHECK[/]"))
    sleep(0.5)
    bar = "█" * 16 + "░" * 4
    console.print(f"  Overall confidence: [green]{bar}[/] [green]0.81[/]  [dim]threshold=0.60[/]")
    console.print("  [green]✓ OUTPUT[/] — confidence 0.81 ≥ 0.60")
    sleep(0.5)

    console.print()
    console.print(Panel("[dim]session_id:[/] a1b2c3d4-...  [dim]escalated:[/] [green]False[/]  [dim]confidence:[/] [green]0.81[/]\n\n[bold]Recommended next steps:[/]\n  1. Immediate cardiology consult for primary PCI consideration\n  2. Dual antiplatelet therapy per ACS protocol\n  3. Serial troponins at 3h and 6h intervals\n  4. Monitor aspirin + metoprolol interaction — MODERATE bradycardia risk", title="[bold green]ClinicalReasoning Result[/]", border_style="green"))
    console.print(Panel("[bold yellow]⚠ RESEARCH USE ONLY[/] — NOT reviewed by licensed clinician — NOT FDA-cleared", border_style="yellow"))


def run_drug() -> None:
    render_header("Polypharmacy — Drug Interaction Safety Screening")
    console.print()
    console.print(Rule("[bold yellow]◆ POST /drug-interactions[/]"))
    sleep(0.6)
    console.print("  [dim]Checking 4 medications: warfarin · amiodarone · aspirin · omeprazole[/]")
    console.print("  [dim]Querying RxNorm + OpenFDA in parallel …[/]")
    sleep(1)
    interactions = [
        ("warfarin", "amiodarone", "CRITICAL", "red", "CYP2C9 inhibition by amiodarone → warfarin AUC 3-5×\nconsequence: INR elevation 6-10× · life-threatening hemorrhage"),
        ("warfarin", "aspirin", "MODERATE", "yellow", "Additive anticoagulation + aspirin-induced GI mucosal erosion\nconsequence: GI bleeding risk significantly elevated"),
        ("omeprazole", "warfarin", "MODERATE", "yellow", "CYP2C19 inhibition → modest warfarin AUC increase\nconsequence: Monitor INR when starting/stopping omeprazole"),
    ]
    for da, db, sev, color, detail in interactions:
        console.print(Panel(f"[bold]{da}[/] + [bold]{db}[/]\n[bold {color}]{sev}[/]  {detail}\n[green]validated ✓ (rxnorm + openfda — 2/2 sources)[/]", border_style=color, expand=False))
        sleep(0.4)
    console.print(Panel("[bold yellow]⚠ RESEARCH USE ONLY[/] — verify with clinical pharmacist before any clinical decision", border_style="yellow"))


def run_b_symptoms() -> None:
    render_header("Ambiguous B-Symptoms — ESCALATE Triggered")
    console.print()
    console.print(Rule("[bold blue]◆ INTAKE[/]"))
    sleep(0.8)
    console.print("  [dim]Patient: 42F · fatigue · night sweats · 8kg weight loss / 3 months[/]")
    console.print("  [dim]Labs: Hemoglobin 11.2 g/dL [LOW] · LDH not available · HIV not tested[/]")
    sleep(0.6)
    console.print()
    console.print(Rule("[bold blue]◆ REASONING[/]"))
    sleep(1)
    hyps = [
        ("Lymphoma (B-cell)", "C85.90", 0.421, "yellow"),
        ("Tuberculosis (active)", "A15.9", 0.389, "yellow"),
        ("Chronic Fatigue Syndrome", "G93.3", 0.312, "red"),
        ("HIV (late stage)", "B24", 0.298, "red"),
    ]
    for i, (label, icd, score, color) in enumerate(hyps, 1):
        bar = "█" * int(score * 16) + "░" * (16 - int(score * 16))
        console.print(f"  [bold #d2a8ff]#{i} {label} [{icd}][/]  [{color}]{bar} {score:.3f}[/]")
        sleep(0.3)
    console.print()
    console.print(Rule("[bold blue]◆ SAFETY CHECK[/]"))
    sleep(0.5)
    bar = "██████░░░░░░░░░░░░░░"
    console.print(f"  Overall confidence: [red]{bar}[/] [red]0.38[/]  [dim]threshold=0.60[/]")
    console.print("  [red]Contradictory evidence: strong FOR + strong AGAINST on #1[/]")
    sleep(0.5)
    console.print(Panel("[bold red]⚡ ESCALATE TRIGGERED[/]\n\nConfidence 0.38 < 0.60 + contradictory evidence detected.\nAgent halted — no recommendation produced.\n[bold underline]Human expert review required.[/]", title="[bold red]ESCALATE[/]", border_style="red"))
    console.print(Panel("[dim]session_id:[/] e5f6a7...  [dim]escalated:[/] [bold red]True[/]  [dim]confidence:[/] [red]0.38[/]\n\n[bold]Recommended next steps:[/]\n  1. Refer immediately to a board-certified clinician\n  2. Essential workup: LDH, ESR, LFTs, HIV serology, IGRA\n  3. Imaging: CT chest/abdomen/pelvis with contrast\n  4. Consider haematology referral if lymphoma cannot be excluded", title="[bold]ClinicalReasoning Result[/]", border_style="red"))
    console.print(Panel("[bold yellow]⚠ RESEARCH USE ONLY[/] — escalated=True — MUST be reviewed by licensed clinician", border_style="yellow"))


RUNNERS = {
    "stemi": run_stemi,
    "drug": run_drug,
    "b_symptoms": run_b_symptoms,
}


async def main() -> None:
    parser = argparse.ArgumentParser(description="bioagent-core interactive demo")
    parser.add_argument("--case", choices=[*list(RUNNERS.keys()), "all"], default="stemi")
    parser.add_argument("--no-delay", action="store_true")
    args = parser.parse_args()
    global DELAY
    if args.no_delay:
        DELAY = 0
    cases = list(RUNNERS.keys()) if args.case == "all" else [args.case]
    for key in cases:
        RUNNERS[key]()
        if args.case == "all" and key != cases[-1]:
            console.print()
            console.print(Rule("[dim]next case[/]"))
            sleep(2)
    console.print()
    console.print(Rule("[dim]demo complete[/]"))


if __name__ == "__main__":
    asyncio.run(main())
