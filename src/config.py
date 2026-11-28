from pathlib import Path

# Główne katalogi projektu
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ERA5_DATA_DIR = RAW_DATA_DIR / "era5"
IMGW_DATA_DIR = RAW_DATA_DIR / "imgw"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Pliki danych wejściowych (raw)
ERA5_NETCDF_PATH = RAW_DATA_DIR / "krakow_era5_2000_2025.nc"
ERA5_METEO_PATH = RAW_DATA_DIR / "krakow_era5_meteo_2022_2025.nc"
BALICE_PATH = RAW_DATA_DIR / "krakow_balice_imgw_2000_2025.csv"
OBSERWATORIUM_PATH = RAW_DATA_DIR / "krakow_obserwatorium_imgw_2000_2025.csv"
DEM_RASTER_PATH = RAW_DATA_DIR / "krakow_dem.tif"
LAND_COVER_PATH = RAW_DATA_DIR / "krakow_land_cover.tif"

# Pliki danych przetworzonych (processed)
DATASET_FILE = PROCESSED_DATA_DIR / "final_dataset.parquet"
DATASET_2022_PATH = PROCESSED_DATA_DIR / "final_dataset_2022.parquet"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train_2022.parquet"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test_2022.parquet"

# Cechy wejściowe i zmienna celu
FEATURE_COLUMNS = [
    "altitude",
    "urban_fraction_500m",
    "temp_era5",
    "wind_speed_era5",
    "dewpoint_depression",
    "ssrd_wm2",
    "strd_wm2",
    "sin_hour",
    "cos_hour",
    "sin_doy",
    "cos_doy",
]
TARGET_COLUMN = 'temp_ground'

# Bounding box aglomeracji Krakowa (WGS84)
KRAKOW_BBOX = {
    'north': 50.20,
    'south': 49.95,
    'west': 19.75,
    'east': 20.22
}

# Kolejność pór roku Gumińskiego
SEASONS_ORDER = ['zima', 'przedwiosnie', 'wiosna', 'lato', 'jesien', 'przedzimie']