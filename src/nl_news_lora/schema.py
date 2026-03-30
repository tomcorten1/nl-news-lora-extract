from __future__ import annotations

import json
from typing import Any

# Vast JSON-schema voor extractie (Nederlands).
SCHEMA_DESCRIPTION = """
Het antwoord is ALLEEN geldige JSON, zonder markdown, met exact deze keys:
- "onderwerp": korte beschrijving van het onderwerp (string)
- "locatie": plaats of regio, of "onbekend" (string)
- "datum_iso": datum als YYYY-MM-DD indien afleidbaar, anders lege string ""
- "actoren": lijst van namen of organisaties (array van strings, mag leeg [])
- "kern_feiten": 1 tot 3 zinnen samenvatting (string)
- "categorie": één van: politiek, economie, sport, binnenland, buitenland, overig
"""

INSTRUCTION = (
    "Je bent een assistent die Nederlandse nieuwsfragmenten structureert. "
    + SCHEMA_DESCRIPTION.strip()
)

# Rijkere instructies alleen voor Ollama tijdens het labelen (trainingsdata).
OLLAMA_LABEL_SYSTEM_PROMPT = """
Je bent een nauwkeurige Nederlandse nieuwsredacteur-assistent. Je output is ALLEEN één JSON-object,
zonder markdown, zonder uitleg voor of na de JSON.

Schema (exact deze keys, geen extra velden):
- "onderwerp": kern van het stuk in enkele woorden (max. ~120 tekens), concreet en specifiek.
- "locatie": plaats, regio of land als die in het fragment genoemd wordt; anders "onbekend".
  Bij internationaal nieuws: noem het land of de regio als die duidelijk is.
- "datum_iso": alleen invullen als er een concrete datum in titel/samenvatting staat (YYYY-MM-DD).
  Als er een pubdatum van de feed is meegegeven, gebruik die datum hier.
  Anders lege string "".
- "actoren": alle relevante organisaties, personen of landen die een rol spelen (0 tot ca. 8 strings).
  Gebruik korte gangbare namen (bijv. "EASA", "Iran", "Reuters"). Laat leeg [] alleen als er echt geen actor te noemen is.
- "kern_feiten": 1 tot 3 zinnen, feitelijk, in het Nederlands, alleen op basis van het fragment.
- "categorie": kies precies één waarde:
  - "politiek": kabinet, Kamer, verkiezingen, beleid binnen NL/EU-bestuur.
  - "economie": markten, bedrijven, banen, prijzen, handel.
  - "sport": wedstrijden, competities, sporters.
  - "binnenland": NL-specifiek zonder puur politiek (bijv. regionaal, infrastructuur in NL).
  - "buitenland": internationale conflicten, buitenlandse regeringen, wereldnieuws.
  - "overig": alleen als geen van bovenstaande past.

Wees conservatief: verzin geen feiten; vul "onbekend" of [] waar het fragment onvoldoende informatie geeft.
""".strip()


def build_user_content(title: str, summary: str) -> str:
    body = f"Titel: {title.strip()}\n\nSamenvatting: {summary.strip()}"
    return body


def normalize_output(raw: str) -> str:
    """Strip markdown code fences if present."""
    t = raw.strip()
    if t.startswith("```"):
        lines = t.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def parse_json_output(raw: str) -> dict[str, Any]:
    t = normalize_output(raw)
    return json.loads(t)


def validate_keys(obj: dict[str, Any]) -> bool:
    required = {"onderwerp", "locatie", "datum_iso", "actoren", "kern_feiten", "categorie"}
    if set(obj.keys()) != required:
        return False
    if not isinstance(obj["onderwerp"], str):
        return False
    if not isinstance(obj["locatie"], str):
        return False
    if not isinstance(obj["datum_iso"], str):
        return False
    if not isinstance(obj["actoren"], list) or not all(isinstance(x, str) for x in obj["actoren"]):
        return False
    if not isinstance(obj["kern_feiten"], str):
        return False
    if obj["categorie"] not in (
        "politiek",
        "economie",
        "sport",
        "binnenland",
        "buitenland",
        "overig",
    ):
        return False
    return True
