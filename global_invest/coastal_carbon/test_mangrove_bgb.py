"""Run with python -m unittest discover -s global_invest/coastal_carbon."""
import unittest

import numpy as np
import rasterio
from rasterio.io import MemoryFile

from global_invest.coastal_carbon import coastal_carbon_functions as carbon


class MangroveBGBTest(unittest.TestCase):
    def test_ratios_and_unchanged_pools(self):
        lat = np.array([30, 10, 10, 10, 10, 10, 25, 10], dtype=float)
        codes = np.array([1, 4, 8, 9, 14, 26, 0, 30])
        expected = np.array([.49, .29, .96, .29, .96, .96, .96, .49])
        baseline = carbon.calculate_mangrove_density_array(lat)
        actual = carbon.calculate_mangrove_density_array(lat, koppen_arr=codes)
        for pool in ('agb_c_mg_per_ha', 'soil_c_mg_per_ha'):
            np.testing.assert_array_equal(actual[pool], baseline[pool])
        np.testing.assert_allclose(
            actual['bgb_c_mg_per_ha'], actual['agb_c_mg_per_ha'] / .48 * expected * .39)

    def test_coastal_search_and_antimeridian(self):
        transform = rasterio.transform.from_origin(-180, 90, 1 / 120, 1 / 120)
        with MemoryFile() as memory, memory.open(
                driver='GTiff', width=43200, height=21600, count=1, dtype='uint8',
                crs='EPSG:4326', nodata=0, transform=transform, tiled=True,
                sparse_ok=True) as grid:
            grid.write(np.array([[4, 1]], dtype='uint8'), 1,
                       window=rasterio.windows.Window(0, 10800, 2, 1))
            lon, lat = transform * (np.array([.5, 1.5, 2.5, 7.5, 43199.5]),
                                    np.full(5, 10800.5))
            codes, filled = carbon.sample_beck_classes(grid, lon, lat)
            np.testing.assert_array_equal(codes, [4, 1, 1, 0, 4])
            np.testing.assert_array_equal(filled, [False, False, True, False, True])
