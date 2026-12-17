"""Build the project-local TC4 evaporation diagnostic extension card."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SPECIES = ("Ti", "Al", "V")

def build(source: Path, destination: Path) -> None:
    source_bytes = source.read_bytes()
    source_card = json.loads(source_bytes.decode("utf-8-sig"))
    if source_card.get("status") != "numerical_diagnostic_only_not_calibrated":
        raise ValueError("unexpected source-card status")
    branches = source_card.get("branches", {})
    if "janaf" not in branches or "janaf_nasa" not in branches:
        raise ValueError("source card must contain janaf and janaf_nasa branches")

    def normalize_species(branch_name: str) -> dict:
        branch = branches[branch_name]
        normalized = {}
        for name in SPECIES:
            entry = branch["species"][name]
            normalized[name] = {
                "molar_mass_kg_mol": float(entry["molar_mass_kg_mol"]),
                "Cp_integrated_nodes": entry["nodes"],
            }
        return normalized

    high = branches["janaf_nasa"]
    nominal = {
        name: float(high["species"][name]["nominal_mole_fraction"])
        for name in SPECIES
    }
    card = {
        "schema_version": 2,
        "status": "diagnostic_extrapolation_not_validated",
        "model": "Ti_Al_V_surface_evaporation",
        "provenance": {
            "source_card_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "source_card_status": source_card.get("status"),
            "source_basis": "NIST JANAF Ti/Al/V plus NASA CEA AL(L) high-temperature continuation",
            "conversion": "schema normalization only; source thermodynamic nodes were not refit",
            "temperature_limit_K": float(high["range_K"][1]),
            "experimental_validation_above_4500K": False,
        },
        "thermodynamics": {
            "R_J_mol_K": float(source_card["R_J_mol_K"]),
            "diagnostic_liquid_common_range_K": [float(v) for v in branches["janaf"]["range_K"]],
            "nominal_mole_fractions": nominal,
            "actual_feedstock_composition": None,
            "tables": normalize_species("janaf"),
            "high_temperature_extension": {
                "candidate_check_range_K": [float(v) for v in high["range_K"]],
                "high_T_experimental_validation_established": False,
                "extension_method": "NIST JANAF plus NASA CEA AL(L) continuation, normalized without refitting",
                "extended_diagnostic_tables": normalize_species("janaf_nasa"),
            },
        },
        "diagnostic_override_only": {
            "gamma": 1.0,
            "alpha_e": 1.0,
            "alpha_c": 1.0,
            "metal_vapor_partial_pressure_Pa": 0.0,
            "gas_transport": "omitted",
            "interpretation": "diagnostic extrapolation, not calibrated TC4 truth",
        },
        "physical_parameters_unresolved": {
            "activity_coefficients_gamma": {name: None for name in SPECIES},
            "evaporation_accommodation_alpha_e": None,
            "condensation_accommodation_alpha_c": None,
            "metal_vapor_partial_pressure_Pa": None,
            "gas_mass_transfer_velocity_m_s": None,
            "gas_boundary_layer_temperature_K": None,
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.source, args.destination)

if __name__ == "__main__":
    main()
