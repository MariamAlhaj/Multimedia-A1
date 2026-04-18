import os
import requests
from pathlib import Path
from tqdm import tqdm
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# Curated NASA NTRS public-domain PDFs
# Format: (filename, direct_url, description)
NASA_REPORTS = [
    (
        "apollo_guidance_computer.pdf",
        "https://ntrs.nasa.gov/api/citations/19730064804/downloads/19730064804.pdf",
        "Apollo Guidance Computer — avionics, tables, circuit diagrams",
    ),
    (
        "space_shuttle_main_engine.pdf",
        "https://ntrs.nasa.gov/api/citations/19890068992/downloads/19890068992.pdf",
        "Space Shuttle Main Engine — propulsion charts, performance graphs",
    ),
    (
        "solar_wind_analysis.pdf",
        "https://ntrs.nasa.gov/api/citations/20140012882/downloads/20140012882.pdf",
        "Solar Wind Analysis — scientific plots, time-series data",
    ),
    (
        "mars_exploration_rover.pdf",
        "https://ntrs.nasa.gov/api/citations/20040086281/downloads/20040086281.pdf",
        "Mars Exploration Rover — mission design, engineering figures",
    ),
    (
        "hubble_space_telescope_optics.pdf",
        "https://ntrs.nasa.gov/api/citations/19920015600/downloads/19920015600.pdf",
        "Hubble Telescope Optics — optical schematics, mirror diagrams",
    ),
    (
        "aircraft_noise_reduction.pdf",
        "https://ntrs.nasa.gov/api/citations/20070010579/downloads/20070010579.pdf",
        "Aircraft Noise Reduction — acoustic data, frequency plots",
    ),
    (
        "climate_remote_sensing.pdf",
        "https://ntrs.nasa.gov/api/citations/20130013452/downloads/20130013452.pdf",
        "Climate Remote Sensing — satellite imagery, land cover maps",
    ),
    (
        "computational_fluid_dynamics.pdf",
        "https://ntrs.nasa.gov/api/citations/19950021311/downloads/19950021311.pdf",
        "Computational Fluid Dynamics — flow visualizations, mesh diagrams",
    ),
    (
        "ion_propulsion_deep_space.pdf",
        "https://ntrs.nasa.gov/api/citations/20050215029/downloads/20050215029.pdf",
        "Ion Propulsion for Deep Space — thruster schematics, efficiency curves",
    ),
    (
        "astronaut_biomedical_data.pdf",
        "https://ntrs.nasa.gov/api/citations/20060047023/downloads/20060047023.pdf",
        "Astronaut Biomedical Monitoring — physiological charts, health data",
    ),
]

# Fallback: use ArXiv papers in aerospace if NTRS links fail
ARXIV_FALLBACKS = [
    (
        "multimodal_satellite_analysis.pdf",
        "https://arxiv.org/pdf/2304.02210",
        "Remote sensing with vision transformers",
    ),
    (
        "aerospace_materials_review.pdf",
        "https://arxiv.org/pdf/2310.04799",
        "Advanced aerospace materials survey",
    ),
]


def download_pdf(url: str, dest_path: Path, timeout: int = 60) -> bool:
    """Download a single PDF with progress bar."""
    try:
        response = requests.get(url, stream=True, timeout=timeout, 
                                headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()

        total = int(response.headers.get("content-length", 0))
        with open(dest_path, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=dest_path.name,
            leave=False,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))

        # Validate it's actually a PDF
        with open(dest_path, "rb") as f:
            header = f.read(4)
        if header != b"%PDF":
            logger.warning(f"   {dest_path.name} doesn't look like a valid PDF, removing.")
            dest_path.unlink()
            return False

        logger.info(f"  Downloaded: {dest_path.name} ({dest_path.stat().st_size / 1024:.0f} KB)")
        return True

    except Exception as e:
        logger.warning(f"  Failed to download {url}: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def download_dataset(output_dir: str = None) -> list[Path]:
    """
    Download all NASA NTRS PDFs into the data directory.
    Falls back to ArXiv aerospace papers if NTRS links fail.
    
    Returns list of successfully downloaded PDF paths.
    """
    pdf_dir = Path(output_dir or os.getenv("PDF_DIR", "./data/pdfs"))
    pdf_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving PDFs to: {pdf_dir.resolve()}")
    logger.info(f"Downloading {len(NASA_REPORTS)} NASA Technical Reports...\n")

    downloaded = []

    for filename, url, description in NASA_REPORTS:
        dest = pdf_dir / filename
        if dest.exists():
            logger.info(f"  Already exists: {filename}")
            downloaded.append(dest)
            continue

        logger.info(f"   {filename}")
        logger.info(f"     {description}")
        if download_pdf(url, dest):
            downloaded.append(dest)

    # Try fallbacks if we got fewer than 5 PDFs
    if len(downloaded) < 5:
        logger.warning("\n Fewer than 5 NASA PDFs downloaded. Trying ArXiv fallbacks...")
        for filename, url, description in ARXIV_FALLBACKS:
            dest = pdf_dir / filename
            if not dest.exists():
                logger.info(f"  {filename} ({description})")
                if download_pdf(url, dest):
                    downloaded.append(dest)

    logger.info(f"\n Dataset ready: {len(downloaded)} PDFs in {pdf_dir}")
    return downloaded


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download NASA NTRS dataset")
    parser.add_argument("--output_dir", default="./data/pdfs", help="Output directory")
    args = parser.parse_args()

    paths = download_dataset(args.output_dir)
    print(f"\n Downloaded {len(paths)} PDFs:")
    for p in paths:
        print(f"   {p.name}")