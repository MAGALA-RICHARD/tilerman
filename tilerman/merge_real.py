from pathlib import Path
base =  Path(r'D:\PrairiePro\.PrairiePro\odm_projects\DJI_202608201400_002_Create-Area-Route1_MS_a835e7ec\submodels')
out_tif = base.parent/'orthophoto/global_orthophoto.tif'
out_tif.mkdir(parents=True, exist_ok=True)

from merge_rasters import merge_raster_tiles
if __name__ == '__main__':
    sub_model = base.glob("*000*")
    sub_models = [sb/'odm_orthophoto/odm_orthophoto.tif' for sb in sub_model]
    for fp in sub_models:
        print(fp.exists())
    merge_raster_tiles(sub_models, output=out_tif)


