"""C-factor input for the SedInConnect workflow."""
import os
import subprocess
import shutil

import numpy as np
from osgeo import gdal, osr


def read_band(dataset, missing=np.nan):
    band = dataset.GetRasterBand(1)
    data = band.ReadAsArray().astype(np.float64)
    valid = (band.GetMaskBand().ReadAsArray() != 0) & np.isfinite(data)
    data[~valid] = missing
    return data


def write_grid(path, template, data, nodata):
    raster = gdal.GetDriverByName('GTiff').Create(
        path, template.RasterXSize, template.RasterYSize, 1, gdal.GDT_Float32)
    raster.SetGeoTransform(template.GetGeoTransform())
    raster.SetProjection(template.GetProjection())
    band = raster.GetRasterBand(1)
    band.SetNoDataValue(nodata)
    band.WriteArray(data)
    band.FlushCache()
    raster.FlushCache()


def prepare_inputs(dem_path, c_path, directory):
    dem = gdal.Open(dem_path)
    cover = gdal.Open(c_path)
    if dem is None or cover is None:
        raise ValueError('Select readable filled DEM and C-factor GeoTIFFs.')
    if dem.RasterCount != 1 or cover.RasterCount != 1:
        raise ValueError('The DEM and C-factor raster must each contain one band.')
    gt = dem.GetGeoTransform()
    if (gt[1] <= 0 or gt[5] >= 0 or gt[2] != 0 or gt[4] != 0
            or not np.isclose(gt[1], -gt[5], rtol=1e-7, atol=0)):
        raise ValueError('Use a north-up DEM with square cells.')
    if not dem.GetProjection() or not cover.GetProjection():
        raise ValueError('Both rasters need a coordinate reference system.')
    dem_srs = osr.SpatialReference(wkt=dem.GetProjection())
    cover_srs = osr.SpatialReference(wkt=cover.GetProjection())
    if (not dem_srs.IsSame(cover_srs) or dem.RasterXSize != cover.RasterXSize
            or dem.RasterYSize != cover.RasterYSize
            or not np.allclose(gt, cover.GetGeoTransform(), rtol=0, atol=gt[1]*1e-7)):
        raise ValueError('Align the C-factor raster to the DEM grid before running.')
    if not dem_srs.IsProjected() or not np.isclose(dem_srs.GetLinearUnits(), 1):
        raise ValueError('Use a projected grid with horizontal units of metres.')

    elevation = read_band(dem)
    domain = np.isfinite(elevation)
    values = read_band(cover)
    known = domain & np.isfinite(values)
    if not known.any():
        raise ValueError('The C-factor raster has no valid values in the DEM.')
    if np.any(known & ((values < 0) | (values > 1))):
        raise ValueError('C must be dimensionless and between 0 and 1. Check scaling and NoData.')

    missing = domain & ~known
    # Mark missing cells separately so a valid C of exactly zero is preserved.
    # A zero placeholder supplies no weight to the TauDEM sum.
    values[missing] = 0
    dem_path = os.path.join(directory, 'dem.tif')
    weight_path = os.path.join(directory, 'c_weight.tif')
    write_grid(dem_path, dem, np.where(domain, elevation, -9999), -9999)
    write_grid(weight_path, dem, np.where(domain, values, -9999), -9999)
    if np.any(missing):
        write_grid(os.path.join(directory, 'c_missing.tif'), dem,
                   np.where(domain, missing.astype(float), -9999), -9999)
    return dem_path, weight_path, gt[1]


def read_cover(path):
    values = read_band(gdal.Open(path))
    missing = os.path.join(os.path.dirname(path), 'c_missing.tif')
    if os.path.isfile(missing):
        values[read_band(gdal.Open(missing)) == 1] = np.nan
    return values


def taudem(tool, *arguments):
    for executable in ('mpiexec', tool):
        if shutil.which(executable) is None:
            raise RuntimeError(f'{executable} is missing from PATH. Install TauDEM and its MPI runtime.')
    processes = int(os.environ.get('SEDINCONNECT_NPROC', '8'))
    if processes < 1:
        raise ValueError('SEDINCONNECT_NPROC must be a positive integer.')
    subprocess.run(['mpiexec', '-n', str(processes), tool, *arguments], check=True)


def accumulate_c(angles, weight_path, output):
    taudem('areadinf', '-ang', angles, '-sca', output, '-wg', weight_path, '-nc')
    sums = read_band(gdal.Open(output))
    folder = os.path.dirname(weight_path)
    missing = os.path.join(folder, 'c_missing.tif')
    if os.path.exists(missing):
        affected = os.path.join(folder, 'c_missing_acc.tif')
        taudem('areadinf', '-ang', angles, '-sca', affected, '-wg', missing, '-nc')
        influence = read_band(gdal.Open(affected))
        sums[(influence > 0) | ~np.isfinite(influence)] = np.nan
    return sums
