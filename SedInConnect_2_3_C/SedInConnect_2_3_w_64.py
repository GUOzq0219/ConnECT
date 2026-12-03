#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SedInConnect 2.3

This tool computes the Connectivity index as expressed in Cavalli et al. (2013)
For the Guidelines on the application usage please visit the groupware session of www.sedalp.eu

authors: Stefano Crema, Marco Cavalli
last edited: March 2016

Copyright (C) 2014-2016  Stefano Crema & Marco Cavalli, @ CNR-IRPI, corso stati uniti, 4, 35127, Padova (Italy)
mail: stefano.crema@irpi.cnr.it; marco.cavalli@irpi.cnr.it
This program is been developped in the framework of the Alpine Space SedAlp project (www.sedalp.eu)


###############################################################################
This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

For a copy of the GNU-GPL v2 license please visit: http://www.gnu.org/licenses/gpl-2.0.txt


"""

import math
import os
from pathlib import Path
import sys
import tempfile
import time
from time import perf_counter as clock

import numpy
from osgeo import gdal
from osgeo.gdal import GDT_Float32

from c_factor import accumulate_c, prepare_inputs, read_band, read_cover, taudem, write_grid


class Connectivity:
    def __init__(self, components=False):
        self.components = components

    def CavalliConnectivityout(self, dtm_f, c_s, w_f, out_ic):

        filename=dtm_f.replace('\\','/')
        filename=str(filename)
        tif=gdal.Open(filename)
        #folder path
        dir_path=os.path.dirname(os.path.realpath(filename))#path of the selected input file
        dir_path=dir_path.replace('\\','/')
        # Opening Messages
        if tif is None:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "), "couldn't open input dataset (connectivity main DTM)")
          raise RuntimeError('Cannot read routing dataset. See the preceding message.')
        else:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "), "opening DTM for Connectivity was successful!")
        #Colonne, righe, bande
        cols = tif.RasterXSize
        rows = tif.RasterYSize
        bands =  tif.RasterCount
        #dtm as an array                #################################       ATTENZIONE     ##########################
        tif_ar=tif.ReadAsArray() #con GDAL 1.6 e 1.7 non funzia 90%, con gdal bindings per windows 1.9.2 sembra funzionare provare anche a metter su ultime versioni di numpy
        tif_ar = tif_ar.astype(float)
        band=tif.GetRasterBand(1)#bands retrieving
        geoinf = tif.GetGeoTransform()#upper left coordinates, cellsize
        proj=tif.GetProjection()
        tipo=tif_ar.dtype
        del(tif)
        tif_ar[tif_ar == -9999] = numpy.nan
        #cell_size
        cell_s=numpy.float32(str(c_s))#importante che resti float32, per omogeneita'
        #create constant array to trasform into raster
        const_ar=tif_ar*0+cell_s#array cellsize
        #D8 flow directions & outputs
        taudem('d8flowdir', '-p', filename[:-4]+'p.tif', '-sd8', filename[:-4]+'sd8.tif', '-fel', filename)
        """
        ---------------------------------------------
        WORKING ON D_DOWN COMPONENT
        ---------------------------------------------
        """
        tif_fdir8=gdal.Open(filename[0:-4]+"p.tif")#opening the file (1 band, bit not specified, but usually 32)
        if tif_fdir8 is None:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "), "couldn't open input fd8 dataset")
          raise RuntimeError('Cannot read routing dataset. See the preceding message.')
        else:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "), "opening fd8 was successful!")
        #Array
        tif_fdir8_ar = read_band(tif_fdir8)
        del(tif_fdir8)
        #Dinf flow directions & outputs
        taudem('dinfflowdir', '-ang', filename[:-4]+'ang.tif', '-slp', filename[:-4]+'slp.tif', '-fel', filename)
        #removing unecessary Dinf slope tif file
        os.remove(filename[0:-4]+"slp.tif")
        #Slope D8 file modifications
        tif_sd8=gdal.Open(filename[0:-4]+"sd8.tif")#opening the file (1 band, bit not specified, but usually 32)
        if tif_sd8 is None:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "), "couldn't open input sd8 dataset")
          raise RuntimeError('Cannot read routing dataset. See the preceding message.')
        else:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "),"opening sd8 was successful!")
        #Array
        tif_sd8_ar = read_band(tif_sd8)
        del(tif_sd8)

        #imposing upper and lower limits to slope, no data here are -1
        tif_sd8_ar[(tif_sd8_ar>=0) & (tif_sd8_ar<0.005)]=0.005
        tif_sd8_ar[(tif_sd8_ar>1)]=1
        tif_sd8_ar[tif_sd8_ar < 0] = numpy.nan
        #Create a reclassified slope D8 tiff array from numpy using gdal(better after removing it if it exists)
        dst_d8sl_ds = gdal.GetDriverByName('GTiff').Create((filename[0:-4]+'s.tif'), const_ar.shape[1], const_ar.shape[0], 1, GDT_Float32)#shape sono righe e colonne, 1 è il numero di bande
        dst_d8sl_ds.SetGeoTransform(geoinf)#conferisco coordinate e proiezione del raster in input
        dst_d8sl_ds.SetProjection(proj)
        dst_d8sl_ds.GetRasterBand(1).SetNoDataValue(-9999)
        dst_d8sl_ds.GetRasterBand(1).WriteArray(numpy.where(numpy.isfinite(tif_sd8_ar), tif_sd8_ar, -9999))#scrivo effettivamente il raster, prima avevo solo allocato la memoria
        dst_d8sl_ds=None#Sometimes I add this to ensure the file is fully deallocated, and to prevent running into some gotchas:
        del dst_d8sl_ds
        #Selecting weighting factor
        # The same supplied C grid is used in D_up and in D_down.
        filewgt = w_f
        tif_wgt_ar = read_cover(filewgt)
        with numpy.errstate(divide='ignore', invalid='ignore'):
            Ws_1 = 1.0 / (tif_wgt_ar * tif_sd8_ar)
        #Calculating flow acumulation in order to retrieve after the coordinates of the outlet
        taudem('aread8', '-p', filename[:-4]+'p.tif', '-ad8', filename[:-4]+'ad8.tif', '-nc')
        #Trying to do a weighted flow length, USING FLOW DIR MATRIX, that removes the border cells
        #addind top row and left column with zeros
        #zero matrix bigger than F_dir8, to avoid border indexing problems
        Fd8 = numpy.zeros(shape=((tif_fdir8_ar.shape[0])+1,(tif_fdir8_ar.shape[1])+1),dtype=numpy.float32)
        Fd8[1:Fd8.shape[0],1:Fd8.shape[1]] = Fd8[1:Fd8.shape[0],1:Fd8.shape[1]]+tif_fdir8_ar
        #adding bottom row and right y axis with zeros
        Fdir8=numpy.zeros(shape=((Fd8.shape[0])+1,(Fd8.shape[1])+1),dtype=numpy.float32)
        Fdir8[:Fdir8.shape[0]-1,:Fdir8.shape[1]-1] = Fd8
        #zero matrix bigger than weight, to avoid border indexing problems, and have same indexing as Fdir8
        Wg = numpy.zeros(shape=((tif_wgt_ar.shape[0])+1,(tif_wgt_ar.shape[1])+1),dtype=numpy.float32)
        Wg[1:Wg.shape[0],1:Wg.shape[1]] = Wg[1:Fd8.shape[0],1:Wg.shape[1]]+Ws_1#the weigth to weigth tha flow length
        #adding bottom row and right y axis with zeros
        Wgt=numpy.zeros(shape=((Wg.shape[0])+1,(Wg.shape[1])+1),dtype=numpy.float32)
        Wgt[:Wgt.shape[0]-1,:Wgt.shape[1]-1] = Wg
        start =clock()#for computational time
        #Creating a bigger matrix as large as weight(and all the matrices) to store the weighted flow length values
        W_Fl=numpy.zeros(shape=((Wgt.shape[0]),(Wgt.shape[1])),dtype=numpy.float32)
        W_Fl=W_Fl-1#to give -1 to NoData after the while loop calculation
        #Let's go for the search and algo-rhytm for the weighted-Flow-Length
        ND=numpy.where(numpy.isnan(Fdir8)==True)#fast coordinates all the NoData values, starting from them to go forward and compute flow length
        Y=ND[0]#rows, NoData indexes
        X=ND[1]#columns, NoData indexes pay attention not to invert values !!!!!!!!!!!!!!
        #initializing lists for outlet and moving cell coordinates, in function of their position
        YC1=[];YC2=[];YC3=[];YC4=[];YC5=[];YC6=[];YC7=[];YC8=[]
        XC1=[];XC2=[];XC3=[];XC4=[];XC5=[];XC6=[];XC7=[];XC8=[]
        #   Flow Directions Taudem
        #   4   3   2
        #   5   -   1
        #   6   7   8
        #   Draining in Direction Matrix
        #   8   7   6
        #   1   -   5
        #   2   3   4
        i1=Fdir8[Y,X-1]#Searching for NoData with cells draining into them, 8 directions
        D1=numpy.where(i1==1)#l
        YC1.extend(Y[D1])#coordinates satisfacting the conditions
        XC1.extend(X[D1])
        W_Fl[YC1,XC1]=0#initialize flow length at cells draining to NoData
        i2=Fdir8[Y+1,X-1]#Searching for NoData with cells draining into them, 8 directions
        D2=numpy.where(i2==2)#lrad2
        YC2.extend(Y[D2])#coordinates satisfacting the conditions
        XC2.extend(X[D2])
        W_Fl[YC2,XC2]=0#initialize flow length at cells draining to NoData
        i3=Fdir8[Y+1,X]#Searching for NoData with cells draining into them, 8 directions
        D3=numpy.where(i3==3)#l
        YC3.extend(Y[D3])#coordinates satisfacting the conditions
        XC3.extend(X[D3])
        W_Fl[YC3,XC3]=0#initialize flow length at cells draining to NoData
        i4=Fdir8[Y+1,X+1]#Searching for NoData with cells draining into them, 8 directions
        D4=numpy.where(i4==4)#lrad2
        YC4.extend(Y[D4])#coordinates satisfacting the conditions
        XC4.extend(X[D4])
        W_Fl[YC4,XC4]=0#initialize flow length at cells draining to NoData
        i5=Fdir8[Y,X+1]#Searching for NoData with cells draining into them, 8 directions
        D5=numpy.where(i5==5)#l
        YC5.extend(Y[D5])#coordinates satisfacting the conditions
        XC5.extend(X[D5])
        W_Fl[YC5,XC5]=0#initialize flow length at cells draining to NoData
        i6=Fdir8[Y-1,X+1]#Searching for NoData with cells draining into them, 8 directions
        D6=numpy.where(i6==6)#lrad2
        YC6.extend(Y[D6])#coordinates satisfacting the conditions
        XC6.extend(X[D6])
        W_Fl[YC6,XC6]=0#initialize flow length at cells draining to NoData
        i7=Fdir8[Y-1,X]#Searching for NoData with cells draining into them, 8 directions
        D7=numpy.where(i7==7)#l
        YC7.extend(Y[D7])#coordinates satisfacting the conditions
        XC7.extend(X[D7])
        W_Fl[YC7,XC7]=0#initialize flow length at cells draining to NoData
        i8=Fdir8[Y-1,X-1]#Searching for NoData with cells draining into them, 8 directions
        D8=numpy.where(i8==8)#lrad2
        YC8.extend(Y[D8])#coordinates satisfacting the conditions
        XC8.extend(X[D8])
        W_Fl[YC8,XC8]=0#initialize flow length at cells draining to NoData
        #start =clock()#da cancellare poi.....!!!!!! Solo per check
        count=1# "0" passage already done during the previous step
        while len (YC1) or len(YC2) or len(YC3) or len(YC4) or len(YC5) or len(YC6) or len(YC7) or len(YC8) >0:
            #Converting into array to be able to do operations
            YYC1=numpy.asarray(YC1, dtype=numpy.intp);XXC1=numpy.asarray(XC1, dtype=numpy.intp)
            YYC2=numpy.asarray(YC2, dtype=numpy.intp);XXC2=numpy.asarray(XC2, dtype=numpy.intp)
            YYC3=numpy.asarray(YC3, dtype=numpy.intp);XXC3=numpy.asarray(XC3, dtype=numpy.intp)
            YYC4=numpy.asarray(YC4, dtype=numpy.intp);XXC4=numpy.asarray(XC4, dtype=numpy.intp)
            YYC5=numpy.asarray(YC5, dtype=numpy.intp);XXC5=numpy.asarray(XC5, dtype=numpy.intp)
            YYC6=numpy.asarray(YC6, dtype=numpy.intp);XXC6=numpy.asarray(XC6, dtype=numpy.intp)
            YYC7=numpy.asarray(YC7, dtype=numpy.intp);XXC7=numpy.asarray(XC7, dtype=numpy.intp)
            YYC8=numpy.asarray(YC8, dtype=numpy.intp);XXC8=numpy.asarray(XC8, dtype=numpy.intp)
            #Now I can do operations and moving towards the right cell!!!!!!!! Weigthing flow length, weights are half sum of pixels weight * travelled length
            #I'm chosing the directions accordingly to Flow_dir step by step going from outlet-nodata to the ridges,
            #each time account for distance (l or l*rad2) multiplied by the half of the weigths of the 2 travelled cells.
            #Then, with variables substitution I'm moving a step further, and adding the prevous pixel value to the new calculated.
            YYC1=(YYC1);XXC1=(XXC1-1)#l
            YYC2=(YYC2+1);XXC2=(XXC2-1)#lrad2
            YYC3=(YYC3+1);XXC3=(XXC3)#l
            YYC4=(YYC4+1);XXC4=(XXC4+1)#lrad2
            YYC5=(YYC5);XXC5=(XXC5+1)#l
            YYC6=(YYC6-1);XXC6=(XXC6+1)#lrad2
            YYC7=(YYC7-1);XXC7=(XXC7)#l
            YYC8=(YYC8-1);XXC8=(XXC8-1)#lrad2
            if count==1:#first run zero, like TauDEM, need to check if there is a Nodata pixel receiving flow for all the 8 directions
                if len(YYC1)>0:
                    W_Fl[YYC1,XXC1]=0
                else:
                    pass
                if len(YYC2)>0:
                    W_Fl[YYC2,XXC2]=0
                else:
                    pass
                if len(YYC3)>0:
                    W_Fl[YYC3,XXC3]=0
                else:
                    pass
                if len(YYC4)>0:
                    W_Fl[YYC4,XXC4]=0
                else:
                    pass
                if len(YYC5)>0:
                    W_Fl[YYC5,XXC5]=0
                else:
                    pass
                if len(YYC6)>0:
                    W_Fl[YYC6,XXC6]=0
                else:
                    pass
                if len(YYC7)>0:
                    W_Fl[YYC7,XXC7]=0
                else:
                    pass
                if len(YYC8)>0:
                    W_Fl[YYC8,XXC8]=0
                else:
                    pass
            else:
                W_Fl[YYC1,XXC1]=W_Fl[YC1,XC1]+(cell_s * ((Wgt[YC1,XC1] + Wgt[YYC1,XXC1])/2))
                W_Fl[YYC2,XXC2]=W_Fl[YC2,XC2]+(cell_s * math.sqrt(2) * ((Wgt[YC2,XC2] + Wgt[YYC2,XXC2])/2))
                W_Fl[YYC3,XXC3]=W_Fl[YC3,XC3]+(cell_s * ((Wgt[YC3,XC3] + Wgt[YYC3,XXC3])/2))
                W_Fl[YYC4,XXC4]=W_Fl[YC4,XC4]+(cell_s * math.sqrt(2) * ((Wgt[YC4,XC4] + Wgt[YYC4,XXC4])/2))
                W_Fl[YYC5,XXC5]=W_Fl[YC5,XC5]+(cell_s * ((Wgt[YC5,XC5] + Wgt[YYC5,XXC5])/2))
                W_Fl[YYC6,XXC6]=W_Fl[YC6,XC6]+(cell_s * math.sqrt(2) * ((Wgt[YC6,XC6] + Wgt[YYC6,XXC6])/2))
                W_Fl[YYC7,XXC7]=W_Fl[YC7,XC7]+(cell_s * ((Wgt[YC7,XC7] + Wgt[YYC7,XXC7])/2))
                W_Fl[YYC8,XXC8]=W_Fl[YC8,XC8]+(cell_s * math.sqrt(2) * ((Wgt[YC8,XC8] + Wgt[YYC8,XXC8])/2))
            #Reconstructing all X and Y of this step and moving on upwards (Downstream if you think in GIS, right?)
            YY=[];XX=[]
            YY.extend(YYC1);XX.extend(XXC1)
            YY.extend(YYC2);XX.extend(XXC2)
            YY.extend(YYC3);XX.extend(XXC3)
            YY.extend(YYC4);XX.extend(XXC4)
            YY.extend(YYC5);XX.extend(XXC5)
            YY.extend(YYC6);XX.extend(XXC6)
            YY.extend(YYC7);XX.extend(XXC7)
            YY.extend(YYC8);XX.extend(XXC8)
            YY=numpy.asarray(YY, dtype=numpy.intp)
            XX=numpy.asarray(XX, dtype=numpy.intp)
            i1=Fdir8[YY,XX-1]#Searching for cells draining into them, 8 directions
            D1=numpy.where(i1==1)#l
            YC1=YY[D1]#coordinates satisfacting the conditions, HERE i NEED TO ADD ACTUAL LENGTH VALUE + PREVIOUS ONE
            XC1=XX[D1]
            i2=Fdir8[YY+1,XX-1]#Searching for cells draining into them, 8 directions
            D2=numpy.where(i2==2)#lrad2
            YC2=YY[D2]#coordinates satisfacting the conditions
            XC2=XX[D2]
            i3=Fdir8[YY+1,XX]#Searching for cells draining into them, 8 directions
            D3=numpy.where(i3==3)#l
            YC3=YY[D3]#coordinates satisfacting the conditions
            XC3=XX[D3]
            i4=Fdir8[YY+1,XX+1]#Searching for cells draining into them, 8 directions
            D4=numpy.where(i4==4)#lrad2
            YC4=YY[D4]#coordinates satisfacting the conditions
            XC4=XX[D4]
            i5=Fdir8[YY,XX+1]#Searching for cells draining into them, 8 directions
            D5=numpy.where(i5==5)#l
            YC5=YY[D5]#coordinates satisfacting the conditions
            XC5=XX[D5]
            i6=Fdir8[YY-1,XX+1]#Searching for cells draining into them, 8 directions
            D6=numpy.where(i6==6)#lrad2
            YC6=YY[D6]#coordinates satisfacting the conditions
            XC6=XX[D6]
            i7=Fdir8[YY-1,XX]#Searching for cells draining into them, 8 directions
            D7=numpy.where(i7==7)#l
            YC7=YY[D7]#coordinates satisfacting the conditions
            XC7=XX[D7]
            i8=Fdir8[YY-1,XX-1]#Searching for cells draining into them, 8 directions
            D8=numpy.where(i8==8)#lrad2
            YC8=YY[D8]#coordinates satisfacting the conditions
            XC8=XX[D8]
            count=count+1
        elapsed=(clock()-start)#computational time
        print(time.strftime("%d/%m/%Y %H:%M:%S    "), "Process concluded succesfully \n","%.2f" % elapsed,'seconds for Weighted-Flow Length calculation with ',int(count),' iterations') #truncating the precision
        W_fl= W_Fl[1:W_Fl.shape[0]-1,1:W_Fl.shape[1]-1] #reshaping weigthed flow length, we need this step to homogenize matrices dimensions!!!!!!!!!!
        del W_Fl
        del Fdir8
        #Downslope component, imposing 1 values where weigthed flow length==0, thus avoiding division by 0
        D_down_ar=W_fl
        del W_fl
        D_down_ar[D_down_ar==0]=1
        """
        --------------------------------------
        WORKING ON D_UP COMPONENT
        --------------------------------------
        """
        #Calculating D_inf flow acumulation to obtain dtmfilloksca
        taudem('areadinf', '-ang', filename[:-4]+'ang.tif', '-sca', filename[:-4]+'sca.tif', '-nc')
        #dtmfilloksca file modifications--> conversion to array for manipulations
        tif_dtmsca=gdal.Open(filename[0:-4]+"sca.tif")#opening the file (1 band, bit not specified, but usually 32)
        if tif_dtmsca is None:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "), "couldn't open input dtmsca dataset")
          raise RuntimeError('Cannot read routing dataset. See the preceding message.')
        else:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "), "opening dtmsca was successful!")
        #Array
        tif_sca_ar = read_band(tif_dtmsca)
        del tif_dtmsca
        acc_final_ar=tif_sca_ar/const_ar
        #Calculating accW-->Dinf contributing area wrigthed with weigth raster
        acc_W_ar = accumulate_c(filename[:-4]+'ang.tif', filewgt, os.path.join(dir_path, 'accW.tif'))
        #Calculating accS-->Dinf contributing area wrigthed with D8 slope value
        taudem('areadinf', '-ang', filename[:-4]+'ang.tif', '-sca', os.path.join(dir_path,'accS.tif'), '-wg', filename[:-4]+'s.tif', '-nc')
        acc_S=gdal.Open(dir_path+"/accS.tif")#opening the file (1 band, bit not specified, but usually 32)
        if acc_S is None:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "), "couldn't open input acc_S dataset")
          raise RuntimeError('Cannot read routing dataset. See the preceding message.')
        else:
          print(time.strftime("%d/%m/%Y %H:%M:%S    "), "opening acc_S was successful!")
        #Array
        acc_S_ar = read_band(acc_S)
        del(acc_S)
        #Computing C_mean as (accW+weigth)/acc_final
        C_mean_ar=(acc_W_ar+tif_wgt_ar)/acc_final_ar
        del(acc_W_ar)#free memory
        #Computing S mean (accS+s)/acc_final
        S_mean_ar=(acc_S_ar+tif_sd8_ar)/acc_final_ar
        del(acc_S_ar,tif_sd8_ar)#free memory
        #Computing D_up as "%cmean.tif%" * "%smean.tif%" * SquareRoot("%ACCfinal.tif%" * "%resolution.tif%" * "%resolution.tif%")
        cell_area=(const_ar)**2#change of variables, to be sure
        D_up_ar=C_mean_ar*S_mean_ar*numpy.sqrt(acc_final_ar*cell_area)#to transform from unit values to square units
        #Computing Connectivity index
        self.save_result(dtm_f, out_ic, D_up_ar, D_down_ar)

    def save_result(self, dem_path, output, up, down):
        template = gdal.Open(dem_path)
        # The upstream path tracer uses -1 for cells without a traced path.
        down[down <= 0] = numpy.nan
        with numpy.errstate(divide='ignore', invalid='ignore'):
            ic = numpy.log10(up / down)
        write_grid(output, template, numpy.where(numpy.isfinite(ic), ic, -9999), -9999)
        if self.components:
            for name, component in (('D_up', up), ('D_down', down)):
                path = os.path.join(os.path.dirname(output), name + '.tif')
                write_grid(path, template, numpy.where(numpy.isfinite(component), component, -9999), -9999)


def run_analysis(dem, cover, output, *, components=False):
    """Compute outlet connectivity from a filled DEM and an aligned C grid."""
    inputs = [Path(p).resolve() for p in (dem, cover)]
    output = Path(output).resolve()
    if output.suffix.lower() not in ('.tif', '.tiff'):
        raise ValueError('Select a GeoTIFF (.tif or .tiff) as output.')
    files = {'ic.tif': output}
    if components:
        for name in ('D_up', 'D_down'):
            files[name + '.tif'] = output.with_name(output.stem + '_' + name + '.tif')
    if any(path.resolve() in inputs for path in files.values()):
        raise ValueError('Choose output names distinct from all inputs.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='sedinconnect-', dir=str(output.parent)) as work:
        dem_path, c_path, cell_size = prepare_inputs(str(dem), str(cover), work)
        model = Connectivity(components)
        staged = os.path.join(work, 'ic.tif')
        model.CavalliConnectivityout(dem_path, cell_size, c_path, staged)
        for source, destination in files.items():
            os.replace(os.path.join(work, source), destination)
    return output


def show_gui():
    from PyQt5 import QtWidgets

    app = QtWidgets.QApplication(sys.argv)
    window = QtWidgets.QWidget()
    window.setWindowTitle('SedInConnect 2.3 | C-factor outlet connectivity')
    form = QtWidgets.QFormLayout(window)
    fields = {}

    def browse(field, label, pattern, save):
        dialog = (QtWidgets.QFileDialog.getSaveFileName if save else
                  QtWidgets.QFileDialog.getOpenFileName)
        path, _ = dialog(window, label, field.text(), pattern)
        if path:
            field.setText(path)

    for key, label, pattern in (
            ('dem', 'Filled DEM', 'GeoTIFF (*.tif *.tiff)'),
            ('cover', 'USLE C factor (0–1)', 'GeoTIFF (*.tif *.tiff)'),
            ('output', 'Output IC', 'GeoTIFF (*.tif *.tiff)')):
        row = QtWidgets.QHBoxLayout()
        field = fields[key] = QtWidgets.QLineEdit()
        button = QtWidgets.QPushButton('Browse…')
        button.clicked.connect(lambda checked, f=field, l=label, p=pattern, s=(key == 'output'):
                               browse(f, l, p, s))
        row.addWidget(field)
        row.addWidget(button)
        form.addRow(label, row)
    components = QtWidgets.QCheckBox('Save D_up and D_down')
    form.addRow(components)
    run = QtWidgets.QPushButton('Calculate IC')
    form.addRow(run)

    def calculate():
        paths = {key: field.text().strip() for key, field in fields.items()}
        if not all(paths[key] for key in ('dem', 'cover', 'output')):
            QtWidgets.QMessageBox.warning(window, 'Missing input', 'Select a DEM, C raster and output.')
            return
        run.setEnabled(False)
        try:
            result = run_analysis(**paths, components=components.isChecked())
        except Exception as error:
            QtWidgets.QMessageBox.critical(window, 'Calculation failed', str(error))
        else:
            QtWidgets.QMessageBox.information(window, 'IC saved', str(result))
        finally:
            run.setEnabled(True)

    def preview():
        try:
            from matplotlib import pyplot
            dataset = gdal.Open(fields['output'].text().strip())
            values = read_band(dataset)
            if not numpy.isfinite(values).any():
                raise ValueError('The selected IC raster contains no finite cells.')
            figure, axis = pyplot.subplots()
            plot = axis.imshow(values)
            figure.colorbar(plot, ax=axis, label='IC')
            axis.set_title('Outlet connectivity index')
            pyplot.show()
        except Exception as error:
            QtWidgets.QMessageBox.warning(window, 'Cannot preview IC', str(error))

    preview_button = QtWidgets.QPushButton('Preview saved IC')
    form.addRow(preview_button)
    preview_button.clicked.connect(preview)
    run.clicked.connect(calculate)
    window.resize(620, 200)
    window.show()
    return app.exec_()


def main():
    if len(sys.argv) == 1:
        return show_gui()
    import argparse
    parser = argparse.ArgumentParser(description='Compute outlet connectivity with USLE C as the weight.')
    parser.add_argument('--dem', required=True, help='Filled DEM GeoTIFF in metres.')
    parser.add_argument('--c-factor', dest='cover', required=True, help='Aligned, dimensionless C-factor GeoTIFF.')
    parser.add_argument('--output', required=True, help='Output IC GeoTIFF.')
    parser.add_argument('--components', action='store_true', help='Save D_up and D_down GeoTIFFs.')
    result = run_analysis(**vars(parser.parse_args()))
    print('IC saved to', result)
    return 0


if __name__ == '__main__':
    sys.exit(main())
