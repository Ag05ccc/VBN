"""Predefined benchmark regions used by simulation and download scripts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    key: str
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    zoom: int

    def as_aoi(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "lat_min": self.lat_min,
            "lat_max": self.lat_max,
            "lon_min": self.lon_min,
            "lon_max": self.lon_max,
        }


REGIONS: dict[str, Region] = {
    "cappadocia": Region("cappadocia", "Cappadocia (original small area)", 38.62, 38.70, 34.80, 34.92, 15),
    "turkey": Region("turkey", "Turkey corridor: Cappadocia -> Euphrates", 38.57, 38.73, 34.00, 39.80, 14),
    "alps": Region("alps", "Alps: Geneva -> Innsbruck", 46.62, 46.78, 6.10, 12.50, 14),
    "italy": Region("italy", "Italy: Florence -> Adriatic", 43.32, 43.48, 11.00, 16.50, 14),
    "morocco": Region("morocco", "Morocco: Coast -> Sahara", 31.43, 31.57, -8.00, -2.50, 15),
    "morocco_atlas": Region("morocco_atlas", "Morocco Atlas Mountains (50km)", 31.43, 31.57, -6.00, -5.50, 14),
    "morocco_z15": Region("morocco_z15", "Morocco 10km segment (zoom 15)", 31.45, 31.55, -5.30, -5.20, 15),
    "namibia": Region("namibia", "Namibia: Coast -> Kalahari", -23.57, -23.43, 14.50, 20.00, 14),
    "usa_sw": Region("usa_sw", "USA SW: Grand Canyon -> Monument Valley", 36.12, 36.28, -112.50, -106.50, 14),
    "peru": Region("peru", "Peru: Coast -> Andes -> Amazon", -13.57, -13.43, -76.50, -70.50, 14),
    "japan": Region("japan", "Japan: Sea of Japan -> Pacific", 35.92, 36.08, 136.50, 142.00, 14),
}


def get_region(key: str) -> Region:
    try:
        return REGIONS[key]
    except KeyError as exc:
        available = ", ".join(sorted(REGIONS))
        raise KeyError(f"Unknown region '{key}'. Available: {available}") from exc
