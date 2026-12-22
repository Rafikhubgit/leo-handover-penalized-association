# Input data

| File | Content | Elements |
|---|---|---|
| `oneweb_full.tle` | OneWeb TLE set | 651 |
| `iridium.tle` | Iridium NEXT TLE set | 80 |

Source: CelesTrak (T. S. Kelso, https://celestrak.org), current GP element sets,
downloaded on 15 October 2026 (element epochs 14-15 October 2026). The scripts
keep the satellites on the nominal orbit (mean motion within a tolerance of the
constellation median): 648 of 651 OneWeb objects and 68 of 80 Iridium NEXT
objects.

Provenance note: if the files were rebuilt from a "print to PDF" of the
CelesTrak page, `code/tools/pdf_to_tle.py` re-assembles the fixed-width lines
and validates each one with the TLE checksum (invalid lines are dropped and
reported). State here how your files were obtained and edit this note if needed.

The TLE snapshot cannot be re-downloaded identically: keep these files.
