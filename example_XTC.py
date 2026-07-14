from psana import *
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import disk
from skimage.filters import median

def GetImage_old(det='MecTargetChamber.0:Fli.0', exp='meci0113', run=527, event=0):


   """
    Gets an image from detector and returns it in a numpy array

       usage : GetImage(det='MecTargetChamber.0:Fli.0',exp='meci0113',run=527,event=0)
       returns : numpy array of image

       has some checks to see if detectorname or event exist

       For Epix camera's, there needs to be a pedestal and geometry file, since .image needs it.
       Otherwise, it will return None
   """
   data_source_string="exp={}:run={}:smd".format(exp, run)
   ds=DataSource(data_source_string)

   if not any(det in d for d in DetNames()):
       print("Detector not in run. Choose from :\n{}".format(DetNames()))
       return 'No such detector'
   else:
       det=Detector(det)
       ### create the events
       events=list(ds.events())
       nevents=len(events)
       print("number of events in run {}: {}".format(run, nevents))
       if event >= nevents:
           print("Not enough events in run")
       else:
           ev=events[event]
           return det.image(ev)

det = "MecTargetChamber.0:Zyla.0"
event = 0
exp = 'mecl1011021'
run = '590'
image = GetImage_old(exp=exp, det=det, run=run, event=event)

# data_source_string="exp={}:run={}".format('mecl1011021', '588')
# ds = DataSource('mecl1011021-r0588-s00-c00.xtc')
ds = DataSource('mecl1011021-r0655-s00-c00.xtc')
det=Detector('Zyla')
events=list(ds.events())
nevents=len(events)
print(nevents)