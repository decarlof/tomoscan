"""Software for tomography scanning with EPICS at APS beamline 32-ID

   Classes
   -------
   TomoScanCODED32ID
     Derived class for tomography scanning with EPICS at APS beamline 32-ID
"""
import time
import os
import h5py
import sys
import traceback
import asyncio
import numpy as np
from epics import PV
import pvaccess as pva
import threading
from pathlib import Path

from nv200.nv200_device import NV200Device
from nv200.waveform_generator import WaveformGenerator, WaveformUnit
from nv200.shared_types import PidLoopMode, TriggerInFunction
from nv200.telnet_protocol import TelnetProtocol

from tomoscan import data_management as dm
from tomoscan.tomoscan_pso import TomoScanPSO
from tomoscan import log

EPSILON = .001

# --- CODED aperture piezo constants ---
# Two Piezosystem Jena NV200/D controllers, one per aperture axis.
# Reference (the procedure used in production):
# 32id-procedures/procedures/nv200_trigger_step_tomoscan.py
IP_X = '10.54.102.8'   # piexo3.xray.aps.anl.gov
IP_Y = '10.54.102.46'  # piexo4.xray.aps.anl.gov
N_POSITIONS = 1024
# softGlue delay lines, appended to FPGAPVPrefix: the X piezo TRG IN is on
# FPGA out2 (GateDly-2 -> JenaX), the Y piezo on out3 (GateDly-3 -> JenaY).
# Delay units are 10 MHz clock cycles = 100 ns, i.e. 10_000_000 per second.
GATE_DELAY_X = 'GateDly-2_DLY'
GATE_DELAY_Y = 'GateDly-3_DLY'
DELAY_UNITS_PER_SECOND = 10_000_000
# softGlue up-counters on the delayed trigger lines (JenaX, JenaY): every
# pulse the piezo receives. Used to check the frame -> buffer-slot mapping.
COUNTER_X = 'UpCntr-3_COUNTS'
COUNTER_Y = 'UpCntr-4_COUNTS'
# Closed-loop position read-back agrees with the commanded slot to ~0.005 um;
# random slots are ~0.1 um apart on average, so the check compares the
# read-back with the PREDICTED slot rather than searching for the nearest.
END_CHECK_TOLERANCE_UM = 0.05
# Waveform playback, measured on hardware 2026-12-17: in WAVEFORM_STEP mode
# the armed piezo settles at the LOOP START slot, whatever start_index is
# (loop start 1 -> slot 1 in test_coded_095, loop start 2 -> slot 2 in
# test_coded_096), then steps one slot per trigger. Loop start is therefore
# 0, as in the production procedure, and slot 0 holds the centre of the
# stroke. Projection k is exposed before its own trigger's delayed step, so
# it sits at slot k mod N. The centre is reused once every N projections.
LOOP_START = 0


def slot_after_steps(steps):
    """Buffer slot the piezo sits at after `steps` triggers since arming."""
    steps = np.asarray(steps)
    return LOOP_START + steps % (N_POSITIONS - LOOP_START)

class SampleXError(Exception):
    '''Exception raised when SampleX is not equal to SampleInX
    '''
    
class TomoScanCODED32ID(TomoScanPSO):
    """Derived class used for tomography scanning with EPICS at APS beamline 32-ID

    Parameters
    ----------
    pv_files : list of str
        List of files containing EPICS pvNames to be used.
    macros : dict
        Dictionary of macro definitions to be substituted when
        reading the pv_files
    """

    def __init__(self, pv_files, macros):
        super().__init__(pv_files, macros)
        # Set the detector running in FreeRun mode
        # self.set_trigger_mode('FreeRun', 1)
        # self.epics_pvs['CamAcquire'].put('Acquire') ###
        # self.wait_pv(self.epics_pvs['CamAcquire'], 1) ###
        
        # set TomoScan xml files
        self.epics_pvs['CamNDAttributesFile'].put('TomoScanDetectorAttributes.xml')
        self.epics_pvs['FPXMLFileName'].put('TomoScanLayout.xml')
        macro = 'DET=' + self.pv_prefixes['Camera'] + ',' + 'TS=' + self.epics_pvs['Testing'].__dict__['pvname'].replace('Testing', '', 1)
        self.control_pvs['CamNDAttributesMacros'].put(macro)

        # Enable auto-increment on file writer
        self.epics_pvs['FPAutoIncrement'].put('Yes')

        # Set standard file template on file writer
        self.epics_pvs['FPFileTemplate'].put("%s%s_%3.3d.h5", wait=True)
        # Disable over writing warning
        self.epics_pvs['OverwriteWarning'].put('Yes')

        # TXMOptics
        prefix = self.pv_prefixes['TxmOptics']
        self.epics_pvs['TXMEnergySet'] = PV(prefix+'EnergySet')
        self.epics_pvs['TXMEnergy'] = PV(prefix+'Energy')
        self.epics_pvs['TXMMoveAllOut'] = PV(prefix+'MoveAllOut')
        self.epics_pvs['TXMMoveAllIn'] = PV(prefix+'MoveAllIn')        
        # pva type channel that contains projection and metadata
        prefix = self.pv_prefixes['Image']
        self.epics_pvs['PvaPImage']          = pva.Channel(prefix + 'Image')
        self.epics_pvs['PvaPDataType_RBV']   = pva.Channel(prefix + 'DataType_RBV')
        
        # energy scan
        self.epics_pvs['EnergySet'].put(0)
        self.epics_pvs['EnergySet'].add_callback(self.pv_callback_32id)

        self.epics_pvs['SampleXSet'] = PV(self.control_pvs['SampleX'].pvname + '.SET')
        self.epics_pvs['SampleYSet'] = PV(self.control_pvs['SampleY'].pvname + '.SET')

        log.setup_custom_logger("./tomoscan.log")

        # CODED aperture piezo state. A persistent asyncio loop is required so
        # device handles created in begin_scan() remain valid in end_scan().
        self._async_loop = asyncio.new_event_loop()
        self._dev_x = None
        self._dev_y = None
        self._wg_x = None
        self._wg_y = None
        self.coded_positions_x = None
        self.coded_positions_y = None

    def pv_callback_32id(self, pvname=None, value=None, char_value=None, **kw):
        """Callback function that is called by pyEpics when certain EPICS PVs are changed
        
        """
        log.debug('pv_callback_32id pvName=%s, value=%s, char_value=%s', pvname, value, char_value)       
        if (pvname.find('EnergySet') != -1) and value==1:
            thread = threading.Thread(target=self.energy_change, args=())
            thread.start()
            
    def open_frontend_shutter(self):
        """Opens the shutters to collect flat fields or projections.

        This does the following:

        - Checks if we are in testing mode. If we are, do nothing else opens the 2-BM-A front-end shutter.

        """
        if self.epics_pvs['Testing'].get():
            log.warning('In testing mode, so not opening shutters.')
        else:
            # Open front-end shutter
            if not self.epics_pvs['OpenShutter'] is None:
                pv = self.epics_pvs['OpenShutter']
                value = self.epics_pvs['OpenShutterValue'].get(as_string=True)
                status = self.epics_pvs['ShutterStatus'].get(as_string=True)
                log.info('shutter status: %s', status)
                log.info('open shutter: %s, value: %s', pv, value)
                self.epics_pvs['OpenShutter'].put(value, wait=True)
                self.wait_frontend_shutter_open()
                # self.wait_pv(self.epics_pvs['ShutterStatus'], 1)
                status = self.epics_pvs['ShutterStatus'].get(as_string=True)
                log.info('shutter status: %s', status)

    def open_shutter(self):
        """Opens the shutters to collect flat fields or projections.

        This does the following:

        - Opens the 32-ID-C fast shutter.
        """
        # Open 32-ID-C fast shutter
        if not self.epics_pvs['OpenFastShutter'] is None:
           pv = self.epics_pvs['OpenFastShutter']
           value = self.epics_pvs['OpenFastShutterValue'].get(as_string=True)
           log.info('open fast shutter: %s, value: %s', pv, value)
           self.epics_pvs['OpenFastShutter'].put(value, wait=True)

    def close_frontend_shutter(self):
        """Closes the shutters to collect dark fields.
        This does the following:

        - Closes the 32-ID-C front-end shutter.

        """
        if self.epics_pvs['Testing'].get():
            log.warning('In testing mode, so not opening shutters.')
        else:
            # Close  front-end shutter
            if not self.epics_pvs['CloseShutter'] is None:
                pv = self.epics_pvs['CloseShutter']
                value = self.epics_pvs['CloseShutterValue'].get(as_string=True)
                status = self.epics_pvs['ShutterStatus'].get(as_string=True)
                log.info('shutter status: %s', status)
                log.info('close shutter: %s, value: %s', pv, value)
                self.epics_pvs['CloseShutter'].put(value, wait=True)
                self.wait_pv(self.epics_pvs['ShutterStatus'], 0)
                status = self.epics_pvs['ShutterStatus'].get(as_string=True)
                log.info('shutter status: %s', status)

    def close_shutter(self):
        """Closes the shutters to collect dark fields.
        This does the following:

        - Closes the 32-ID-C fast shutter.
        """

        
	    # Close 32-ID-C fast shutter
        if not self.epics_pvs['CloseFastShutter'] is None:
           pv = self.epics_pvs['CloseFastShutter']
           value = self.epics_pvs['CloseFastShutterValue'].get(as_string=True)
           log.info('close fast shutter: %s, value: %s', pv, value)
           self.epics_pvs['CloseFastShutter'].put(value, wait=True)
        
    def fly_scan(self):
        """Control of Sample X position
        """
        
         
        super().fly_scan()
    
    def set_trigger_mode(self, trigger_mode, num_images):
        """Sets the trigger mode SIS3820 and the camera.

        Parameters
        ----------
        trigger_mode : str
            Choices are: "FreeRun", "Internal", or "PSOExternal"

        num_images : int
            Number of images to collect.  Ignored if trigger_mode="FreeRun".
            This is used to set the ``NumImages`` PV of the camera.
        """
        camera_model = self.epics_pvs['CamModel'].get(as_string=True)
        if(camera_model=='Oryx ORX-10G-51S5M' or camera_model=='Oryx ORX-10G-310S9M'):            
            self.set_trigger_mode_oryx(trigger_mode, num_images)
        elif(camera_model=='Grasshopper3 GS3-U3-51S5M'):        
            self.set_trigger_mode_grasshopper(trigger_mode, num_images)
        elif(camera_model=='Blackfly S BFS-PGE-161S7M'):        
            self.set_trigger_mode_grasshopper(trigger_mode, num_images)
        elif(camera_model=='C16240-20UP' or camera_model=='ORCA Fire'):
            self.set_trigger_mode_orca_fire(trigger_mode, num_images)    
        else:
            log.error('Camera is not supported')
            exit(1)
    
    def set_trigger_mode_oryx(self, trigger_mode, num_images):
        self.epics_pvs['CamAcquire'].put('Done') ###
        self.wait_pv(self.epics_pvs['CamAcquire'], 0) ###
        log.info('set trigger mode: %s', trigger_mode)
        if trigger_mode == 'FreeRun':
            self.epics_pvs['CamImageMode'].put('Continuous', wait=True)
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 0)
            # self.epics_pvs['CamAcquire'].put('Acquire')
        elif trigger_mode == 'Internal':
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 0)
            self.epics_pvs['CamImageMode'].put('Multiple')            
            self.epics_pvs['CamNumImages'].put(num_images, wait=True)
        else: # set camera to external triggering
            # These are just in case the scan aborted with the camera in another state 
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)   # VN: For FLIR we first switch to Off and then change overlap. any reason of that?                                                 
            self.epics_pvs['CamTriggerSource'].put('Line2', wait=True)
            self.epics_pvs['CamTriggerOverlap'].put('ReadOut', wait=True)
            self.epics_pvs['CamExposureMode'].put('Timed', wait=True)
            self.epics_pvs['CamImageMode'].put('Multiple')            
            self.epics_pvs['CamArrayCallbacks'].put('Enable')
            self.epics_pvs['CamFrameRateEnable'].put(0)

            self.epics_pvs['CamNumImages'].put(self.num_angles, wait=True)
            self.epics_pvs['CamTriggerMode'].put('On', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 1)

    def set_trigger_mode_orca_fire(self, trigger_mode, num_images):
        self.epics_pvs['CamAcquire'].put('Done') ###
        self.wait_pv(self.epics_pvs['CamAcquire'], 0) ###
        
        log.info('set trigger mode: %s', trigger_mode)
        if trigger_mode == 'FreeRun':
            self.epics_pvs['CamImageMode'].put('Continuous', wait=True)
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 0)
            # self.epics_pvs['CamAcquire'].put('Acquire')
        elif trigger_mode == 'Internal':
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 0)
            self.epics_pvs['CamImageMode'].put('Multiple')            
            self.epics_pvs['CamNumImages'].put(num_images, wait=True)
        else: # set camera to external triggering
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            if 'CamTriggerSource' in self.epics_pvs:
                self.epics_pvs['CamTriggerSource'].put('External', wait=True)
            self.epics_pvs['CamImageMode'].put('Multiple')            

            self.epics_pvs['CamNumImages'].put(self.num_angles, wait=True)
            self.epics_pvs['CamTriggerMode'].put('On', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 1)
	    
    def set_trigger_mode_grasshopper(self, trigger_mode, num_images):
        self.epics_pvs['CamAcquire'].put('Done') ###
        self.wait_pv(self.epics_pvs['CamAcquire'], 0) ###
        
        log.info('set trigger mode: %s', trigger_mode)
        if trigger_mode == 'FreeRun':
            self.epics_pvs['CamImageMode'].put('Continuous', wait=True)
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 0)
            # self.epics_pvs['CamAcquire'].put('Acquire')
        elif trigger_mode == 'Internal':
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 0)
            self.epics_pvs['CamImageMode'].put('Multiple')            
            self.epics_pvs['CamNumImages'].put(num_images, wait=True)
        else: # set camera to external triggering
            # These are just in case the scan aborted with the camera in another state 
            self.epics_pvs['CamTriggerMode'].put('On', wait=True)     # VN: For PG we need to switch to On to be able to switch to readout overlap mode                                                               
            if 'CamTriggerSource' in self.epics_pvs:
                self.epics_pvs['CamTriggerSource'].put('Line2', wait=True)
            if 'CamTriggerOverlap' in self.epics_pvs:
                self.epics_pvs['CamTriggerOverlap'].put('ReadOut', wait=True)
            if 'CamExposureMode' in self.epics_pvs:
                self.epics_pvs['CamExposureMode'].put('Timed', wait=True)
            self.epics_pvs['CamImageMode'].put('Multiple')            
            if 'CamArrayCallbacks' in self.epics_pvs:
                self.epics_pvs['CamArrayCallbacks'].put('Enable')
            if 'CamFrameRateEnable' in self.epics_pvs:
                self.epics_pvs['CamFrameRateEnable'].put(0)

            self.epics_pvs['CamNumImages'].put(self.num_angles, wait=True)
            self.epics_pvs['CamTriggerMode'].put('On', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 1)

    def begin_scan(self):
        """Performs the operations needed at the very start of a scan.

        This does the following:

        - Set data directory.

        - Set the TomoScan xml files

        - Calls the base class method.
        
        - Opens the front-end shutter.

        - Sets the PSO controller.

        - Creates theta array using list from PSO. 

        - Turns on data capture.
        """
        # ************

        pause = self.epics_pvs['Pause'].get(as_string=True)
        if pause == 'PAUSE':
            log.warning('scan is paused')
            self.epics_pvs['CamImageMode'].put('Continuous', wait=True)
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            self.epics_pvs['CamAcquire'].put('Acquire')
            self.epics_pvs['HDF5Location'].put('/exchange/Pause')
            self.epics_pvs['ScanStatus'].put('Pause')
            log.warning('open fast shutter')
            self.open_shutter()
            # Wait until Pause PV changes to "GO"
            while True:
                pause = self.epics_pvs['Pause'].get(as_string=True)
                if pause == 'GO':
                    break
                    log.warning('close fast shutter')
                    self.close_shutter()
                time.sleep(0.2)  

        log.info('begin scan')
        self.epics_pvs['SampleXSet'].put(1, wait=True)
        self.epics_pvs['SampleYSet'].put(1, wait=True)
        self.epics_pvs['SampleX'].put(0, wait=True)
        self.epics_pvs['SampleY'].put(0, wait=True)
        self.epics_pvs['SampleXSet'].put(0, wait=True)
        self.epics_pvs['SampleYSet'].put(0, wait=True)
        
        # if(abs(self.epics_pvs['SampleInX'].value-self.epics_pvs['SampleX'].value)>1e-4) or abs(self.epics_pvs['SampleInY'].value-self.epics_pvs['SampleY'].value)>1e-4:
        #     log.error('SampleInX/SampleInZ is not the same as current SampleTopX/SampleTopZ')            
        #     self.epics_pvs['ScanStatus'].put('Sample position error')
        #     self.epics_pvs['StartScan'].put(0)        
        #     return
        # Set data directory
        file_path = Path(self.epics_pvs['DetectorTopDir'].get(as_string=True))
        file_path = file_path.joinpath(self.epics_pvs['ExperimentYearMonth'].get(as_string=True) + '-'
                                       + self.epics_pvs['UserLastName'].get(as_string=True) + '-'
                                       + self.epics_pvs['ProposalNumber'].get(as_string=True))
        self.epics_pvs['FilePath'].put(str(file_path), wait=True)

        # Call the base class method
        super().begin_scan()

        # Opens the front-end shutter
        self.open_frontend_shutter()

        # Set the FPGA gate-delay lines to the exposure time. The delayed copy
        # of the PSO pulse reaches the NV200D TRG IN as the exposure ends, so
        # the piezo steps to the next position during detector readout.
        delay_units = int(round(self.exposure_time * DELAY_UNITS_PER_SECOND))
        fpga_prefix = self.epics_pvs['FPGAPVPrefix'].get(as_string=True)
        PV(fpga_prefix + GATE_DELAY_X).put(delay_units, wait=True)
        PV(fpga_prefix + GATE_DELAY_Y).put(delay_units, wait=True)
        log.info('FPGA gate delays %s%s / %s set to %d x 100 ns (exposure %.6f s)',
                 fpga_prefix, GATE_DELAY_X, GATE_DELAY_Y, delay_units, self.exposure_time)

        frame_time = self.compute_frame_time()
        log.info('CODED aperture: frame time %.4f s, exposure %.4f s; piezo step window %.1f ms '
                 '(CodedSettleTime %.1f ms)', frame_time, self.exposure_time,
                 (frame_time - self.exposure_time) * 1000.0, self._settle_time() * 1000.0)

        # Fresh random positions each scan, loaded and armed on both piezos.
        self._piezo_arm()

    def _settle_time(self):
        """CodedSettleTime PV in seconds (0 if unavailable or negative)."""
        pv = self.epics_pvs.get('CodedSettleTime')
        value = pv.get(timeout=2) if pv is not None else None
        if value is None or not np.isfinite(value):
            return 0.0
        return max(float(value), 0.0) / 1000.0

    def compute_frame_time(self):
        """Camera frame time, lengthened so the piezo has CodedSettleTime to move.

        The softGlue delay starts each piezo step when the exposure ends, so the
        step has (frame_time - exposure) before the next exposure starts. The base
        class gives exposure x readout_margin (1.2 for the Oryx 310S9M), i.e. only
        20 ms at 0.1 s exposure. Here the frame time is at least exposure +
        CodedSettleTime; the base value is kept when it is longer.
        """
        frame_time = super().compute_frame_time()
        exposure = self.epics_pvs['CamAcquireTimeRBV'].value
        if not frame_time or not exposure:
            return frame_time
        min_frame_time = exposure + self._settle_time()
        if min_frame_time > frame_time:
            frame_time = min_frame_time
            # Keep the base class's effective margin consistent (used for the
            # PSO start offset when the overall sense is negative).
            self.readout_margin = frame_time / exposure
        return frame_time

    def energy_change(self):
        """Change energy trhough TXMOptics"""
        energy = self.epics_pvs['Energy'].get() 
        self.epics_pvs['TXMEnergy'].put(energy,wait=True)
        self.epics_pvs['TXMEnergySet'].put(1,wait=True)        
        time.sleep(1)
        self.epics_pvs['EnergySet'].put(0)
        
    def end_scan(self):
        """Performs the operations needed at the very end of a scan.

        This does the following:

        - Calls ``save_configuration()``.

        - Put the camera back in "FreeRun" mode and acquiring so the user sees live images.

        - Sets the speed of the rotation stage back to the maximum value.

        - Calls ``move_sample_in()``.

        - Calls the base class method.

        - Closes shutter.  

        - Add theta to the raw data file. 

        - Copy raw data to data analysis computer.      
        """

        if self.return_rotation == 'Yes':
            # Reset rotation position by mod 360 , the actual return 
            # to start position is handled by super().end_scan()
            log.info('wait until the stage is stopped')
            time.sleep(self.epics_pvs['RotationAccelTime'].get()*1.2)                        
            ang = self.epics_pvs['RotationRBV'].get()
            current_angle = np.sign(ang)*(np.abs(ang)%360)
            self.epics_pvs['RotationSet'].put('Set', wait=True)
            self.epics_pvs['Rotation'].put(current_angle, wait=True)
            self.epics_pvs['RotationSet'].put('Use', wait=True)
        
        # Stop the file plugin
        self.epics_pvs['FPCapture'].put('Done')
        self.wait_pv(self.epics_pvs['FPCaptureRBV'], 0)
        # Add theta in the hdf file
        self.add_theta()
        # Add coded aperture positions to the same HDF file (before scp transfer)
        self.add_coded_aperture_positions()


        if self.epics_pvs['CollectMicroCTdata'].get(as_string=True)=='Yes':
            try:
                log.warning('take microCT projection')
                self.epics_pvs['TXMMoveAllOut'].put(1,wait=True)
                self.epics_pvs['CamAcquire'].put(1)
                log.info(f"write to {self.epics_pvs['FPFullFileName'].get(as_string=True)}")
                time.sleep(0.5)
                with h5py.File(self.epics_pvs['FPFullFileName'].get(as_string=True),'r+') as fid:
                    pva_image_data = self.epics_pvs['PvaPImage'].get('') 
                    width = pva_image_data['dimension'][0]['size']
                    height = pva_image_data['dimension'][1]['size']
                    datatype_list = self.epics_pvs['PvaPDataType_RBV'].get()['value']   
                    type_dict = {
                        'uint8': 'ubyteValue',
                        'float32': 'floatValue',
                        'uint16' : 'ushortValue'
                    }
                    datatype = type_dict[datatype_list['choices'][datatype_list['index']].lower()]                        
                    data = pva_image_data['value'][0][datatype]            
                    fid.create_dataset("exchange/data2", data = data.reshape([height,width]))                        
                self.epics_pvs['CamAcquire'].put(0)
            except:
                log.warning('microCT projection was not taken')
            #self.epics_pvs['TXMMoveAllIn'].put(1,wait=True)
            
        # Close shutter
        self.close_shutter()    
        
        # Copy raw data to data analysis computer    
        log.info('Automatic data trasfer to data analysis computer is enabled.')
        full_file_name = self.epics_pvs['FPFullFileName'].get(as_string=True)
        remote_analysis_dir = self.epics_pvs['RemoteAnalysisDir'].get(as_string=True)
        copy_to_analysis_dir = self.epics_pvs['CopyToAnalysisDir'].get()
        if copy_to_analysis_dir == 1:
            log.info('Using FDT')
            dm.fdt_scp(full_file_name, remote_analysis_dir, Path(self.epics_pvs['DetectorTopDir'].get()))
            self.epics_pvs['ScanStatus'].put('fdt file transfer complete')
        elif copy_to_analysis_dir == 2:
            log.info('Using scp')
            dm.scp(full_file_name, remote_analysis_dir,
                   Path(self.epics_pvs['DetectorTopDir'].get()))
            self.epics_pvs['ScanStatus'].put('scp file transfer complete')
        else:
            log.warning('Automatic data trasfer to data analysis computer is disabled.')
        
        # Call the base class method. The piezos are released even if it
        # raises: each NV200D accepts only one Telnet connection, so a leftover
        # one would block the next scan's arm and the JenaNV200D IOC.
        try:
            super().end_scan()
        finally:
            self._piezo_disarm()

    def add_theta(self):
        """Add theta at the end of a scan.
        """
        log.info('add theta')

        full_file_name = self.epics_pvs['FPFullFileName'].get(as_string=True)
        if os.path.exists(full_file_name):
            try:                
                with h5py.File(full_file_name, "a") as f:
                    if self.theta is not None:                        
                        unique_ids = f['/defaults/NDArrayUniqueId']
                        hdf_location = f['/defaults/HDF5FrameLocation']
                        total_dark_fields = self.num_dark_fields * ((self.dark_field_mode in ('Start', 'Both')) + (self.dark_field_mode in ('End', 'Both')))
                        total_flat_fields = self.num_flat_fields * ((self.flat_field_mode in ('Start', 'Both')) + (self.flat_field_mode in ('End', 'Both')))                        
                        
                        proj_ids = unique_ids[hdf_location[:] == b'/exchange/data']
                        flat_ids = unique_ids[hdf_location[:] == b'/exchange/data_white']
                        dark_ids = unique_ids[hdf_location[:] == b'/exchange/data_dark']

                        # create theta dataset in hdf5 file
                        if len(proj_ids) > 0:
                            theta_ds = f.create_dataset('/exchange/theta', (len(proj_ids),), dtype='f4')
                            theta_ds[:] = self.theta[proj_ids - proj_ids[0]]

                        # warnings that data is missing
                        if len(proj_ids) != len(self.theta):
                            log.warning(f'There are {len(self.theta) - len(proj_ids)} missing data frames')
                            missed_ids = [ele for ele in range(len(self.theta)) if ele not in proj_ids-proj_ids[0]]
                            missed_theta = self.theta[missed_ids]
                            # log.warning(f'Missed ids: {list(missed_ids)}')
                            log.warning(f'Missed theta: {list(missed_theta)}')
                        if len(flat_ids) != total_flat_fields:
                            log.warning(f'There are {total_flat_fields - len(flat_ids)} missing flat field frames')
                        if (len(dark_ids) != total_dark_fields):
                            log.warning(f'There are {total_dark_fields - len(dark_ids)} missing dark field frames')
            except:
                log.error('Add theta: Failed accessing: %s', full_file_name)
                traceback.print_exc(file=sys.stdout)

        else:
            log.error('Failed adding theta. %s file does not exist', full_file_name)

    def add_coded_aperture_positions(self):
        """Write coded aperture x/y positions used per projection into the HDF file.

        Mirrors add_theta(): filters to actually-captured projections via
        NDArrayUniqueId / HDF5FrameLocation, and indexes the 1024-position
        buffer with (proj_ids - proj_ids[0]) % N_POSITIONS so dropped frames
        and >1024-projection scans (which wrap the NV200 waveform loop) are
        both handled the same way.
        """
        if self.coded_positions_x is None or self.coded_positions_y is None:
            log.warning('Coded aperture positions unavailable (piezo arm may have failed); skipping HDF write')
            return

        log.info('add coded aperture positions')
        full_file_name = self.epics_pvs['FPFullFileName'].get(as_string=True)
        if not os.path.exists(full_file_name):
            log.error('Failed adding coded aperture positions. %s file does not exist', full_file_name)
            return
        try:
            with h5py.File(full_file_name, 'a') as f:
                unique_ids = f['/defaults/NDArrayUniqueId']
                hdf_location = f['/defaults/HDF5FrameLocation']
                proj_ids = unique_ids[hdf_location[:] == b'/exchange/data']
                if len(proj_ids) > 0:
                    # Projection k was exposed at the slot reached after k
                    # steps from arming (see LOOP_START / slot_after_steps).
                    k = proj_ids - proj_ids[0]
                    idx = slot_after_steps(k)
                    x_ds = f.create_dataset('/instrument/coded_aperture/x', (len(proj_ids),), dtype='f4')
                    x_ds[:] = self.coded_positions_x[idx]
                    y_ds = f.create_dataset('/instrument/coded_aperture/y', (len(proj_ids),), dtype='f4')
                    y_ds[:] = self.coded_positions_y[idx]
                # Full programmed buffers, for provenance and re-checks.
                f.create_dataset('/instrument/coded_aperture/buffer_x',
                                 data=np.asarray(self.coded_positions_x, dtype='f4'))
                f.create_dataset('/instrument/coded_aperture/buffer_y',
                                 data=np.asarray(self.coded_positions_y, dtype='f4'))
                # Window widths actually used (after clipping), in um.
                grp = f['/instrument/coded_aperture']
                for axis, width in zip(('x', 'y'), getattr(self, 'coded_ranges', (None, None))):
                    if width is not None:
                        grp.attrs['range_' + axis + '_um'] = width
        except Exception:
            log.error('Add coded aperture positions: Failed accessing: %s', full_file_name)
            traceback.print_exc(file=sys.stdout)

    def _piezo_arm(self):
        """Sync entry point: program random positions into both piezos and arm them.

        The positions are recorded (and later written to the HDF file) only
        once both axes are armed. If arming fails the scan still runs, without
        a moving aperture, and no positions are written for it.
        """
        # Release any connection left by a previous scan that did not finish
        # cleanly; the NV200D accepts only one Telnet connection at a time.
        self._piezo_disarm()
        self.coded_positions_x = None
        self.coded_positions_y = None
        self._counts_at_arm = None
        try:
            ranges = (self._read_range('CodedRangeX'), self._read_range('CodedRangeY'))
            self.coded_ranges = (None, None)
            positions, widths = self._async_loop.run_until_complete(self._async_piezo_arm(ranges))
            self.coded_positions_x, self.coded_positions_y = positions
            self.coded_ranges = tuple(widths)
            self._counts_at_arm = self._read_trigger_counts()
        except Exception:
            log.error('Failed to arm coded-aperture piezos; this scan runs without them')
            traceback.print_exc(file=sys.stdout)
            self._piezo_disarm()

    def _read_range(self, key):
        """Random-window width (um) from the CodedRangeX/Y PV, or None for the full stroke."""
        pv = self.epics_pvs.get(key)
        value = pv.get(timeout=2) if pv is not None else None
        if value is None or not np.isfinite(value):
            log.warning('CODED aperture: %s unavailable; using the full piezo stroke', key)
            return None
        return float(value)

    async def _async_piezo_arm(self, ranges=(None, None)):
        positions = []
        widths = []
        for (ip, dev_attr, wg_attr, label), width in zip([
            (IP_X, '_dev_x', '_wg_x', 'X'),
            (IP_Y, '_dev_y', '_wg_y', 'Y'),
        ], ranges):
            log.info('CODED aperture piezo %s: connecting to %s', label, ip)
            dev = NV200Device(transport=TelnetProtocol(host=ip))
            await dev.connect(auto_adjust_comm_params=True)
            setattr(self, dev_attr, dev)

            await dev.pid.set_mode(PidLoopMode.CLOSED_LOOP)
            # Slot 0 (= LOOP_START, where the armed piezo settles) holds the
            # middle of the actuator's closed-loop stroke (50 um of 0-100 um),
            # so the aperture is centred for the dark and flat fields taken
            # before the projections and for the first projection. Slots
            # 1..N-1 are uniform random in a window of the requested width
            # (CodedRangeX/Y PV) centred on that middle, clipped to the stroke.
            pos_min, pos_max = await dev.get_position_range()
            pos_mid = (pos_min + pos_max) / 2.0
            stroke = pos_max - pos_min
            width = stroke if width is None else min(max(width, 0.0), stroke)
            win_lo, win_hi = pos_mid - width / 2.0, pos_mid + width / 2.0
            axis_positions = np.empty(N_POSITIONS)
            axis_positions[0] = pos_mid
            axis_positions[1:] = np.random.uniform(win_lo, win_hi, N_POSITIONS - 1)
            wg = WaveformGenerator(dev)
            await wg.set_waveform_buffer(
                buffer=list(axis_positions),
                unit=WaveformUnit.POSITION,
            )
            await wg.configure_waveform_loop(
                start_index=0,
                loop_start_index=LOOP_START,
                loop_end_index=N_POSITIONS - 1,
            )
            await dev.set_trigger_function(TriggerInFunction.WAVEFORM_STEP)
            await wg.start(cycles=0, start_index=0)
            setattr(self, wg_attr, wg)
            positions.append(axis_positions)
            widths.append(width)
            try:
                current = await dev.get_current_position()
                await asyncio.sleep(0.5)
                settled = await dev.get_current_position()
            except Exception:
                current = settled = float('nan')
            log.info('CODED aperture piezo %s: start %.3f um, then %d random positions '
                     'in [%.3f, %.3f] um (range %.3f um) armed; now at %.3f um, '
                     'after 0.5 s %.3f um',
                     label, pos_mid, N_POSITIONS - 1, win_lo, win_hi, width,
                     current, settled)
        return positions, widths

    @staticmethod
    def _nearest_buffer_index(positions, value):
        """Index of the buffer entry closest to value, and its distance (um)."""
        i = int(np.argmin(np.abs(positions - value)))
        return i, abs(positions[i] - value)

    def _read_trigger_counts(self):
        """(X, Y) softGlue counts of pulses sent to the piezos, or None."""
        try:
            fpga_prefix = self.epics_pvs['FPGAPVPrefix'].get(as_string=True)
            counts = (PV(fpga_prefix + COUNTER_X).get(timeout=2),
                      PV(fpga_prefix + COUNTER_Y).get(timeout=2))
            return None if None in counts else tuple(int(c) for c in counts)
        except Exception:
            return None

    def _piezo_disarm(self):
        """Sync entry point: stop, restore serial control, and disconnect both piezos."""
        # Pulses each piezo received since arming, for the end-of-scan check.
        self._steps_since_arm = (None, None)
        counts_at_arm = getattr(self, '_counts_at_arm', None)
        if counts_at_arm is not None and self._dev_x is not None:
            now = self._read_trigger_counts()
            if now is not None:
                self._steps_since_arm = (now[0] - counts_at_arm[0], now[1] - counts_at_arm[1])
        try:
            self._async_loop.run_until_complete(self._async_piezo_disarm())
        except Exception:
            log.error('Failed to disarm coded-aperture piezos')
            traceback.print_exc(file=sys.stdout)

    async def _async_piezo_disarm(self):
        steps_since_arm = getattr(self, '_steps_since_arm', (None, None))
        for (dev_attr, wg_attr, label, axis_positions), steps in zip([
            ('_dev_x', '_wg_x', 'X', self.coded_positions_x),
            ('_dev_y', '_wg_y', 'Y', self.coded_positions_y),
        ], steps_since_arm):
            dev = getattr(self, dev_attr)
            wg = getattr(self, wg_attr)
            # Check of the frame -> slot mapping written to the HDF file: the
            # slot the piezo stopped at must be slot_after_steps(pulses
            # counted by softGlue since arming). A mismatch means the
            # positions in the HDF file are shifted.
            if dev is not None and wg is not None and axis_positions is not None:
                try:
                    end_pos = await dev.get_current_position()
                    i, dist = self._nearest_buffer_index(axis_positions, end_pos)
                    if steps is None:
                        log.warning('CODED aperture piezo %s: stopped at %.3f um = slot %d; '
                                    'trigger counter unavailable, mapping NOT checked',
                                    label, end_pos, i)
                    else:
                        expected = int(slot_after_steps(steps))
                        off = abs(axis_positions[expected] - end_pos)
                        if off <= END_CHECK_TOLERANCE_UM:
                            log.info('CODED aperture piezo %s: stopped at %.3f um = slot %d '
                                     '(%.3f um) after %d triggers, as expected; HDF positions OK',
                                     label, end_pos, expected, axis_positions[expected], steps)
                        else:
                            log.error('CODED aperture piezo %s: stopped at %.3f um but %d '
                                      'triggers predict slot %d (%.3f um, off by %.3f um; '
                                      'nearest slot %d); the HDF coded aperture positions '
                                      'are WRONG for this scan',
                                      label, end_pos, steps, expected,
                                      axis_positions[expected], off, i)
                except Exception as e:
                    log.warning('CODED piezo %s: end position read failed: %s', label, e)
            if wg is not None:
                try:
                    await wg.stop()
                except Exception as e:
                    log.warning('CODED piezo %s: wg.stop() failed: %s', label, e)
            if dev is not None:
                try:
                    await dev.set_trigger_function(TriggerInFunction.DISABLED)
                except Exception as e:
                    log.warning('CODED piezo %s: set_trigger DISABLED failed: %s', label, e)
                # Restore serial-driven closed-loop control. Without the serial
                # move the setpoint source stays tied to the waveform buffer and
                # the JenaNV200D IOC's set commands are silently ignored.
                try:
                    await dev.pid.set_mode(PidLoopMode.CLOSED_LOOP)
                except Exception as e:
                    log.warning('CODED piezo %s: set CLOSED_LOOP failed: %s', label, e)
                try:
                    await dev.move_to_position(0.0)
                except Exception as e:
                    log.warning('CODED piezo %s: move_to_position(0) failed: %s', label, e)
                try:
                    await dev.close()
                except Exception as e:
                    log.warning('CODED piezo %s: close failed: %s', label, e)
            setattr(self, dev_attr, None)
            setattr(self, wg_attr, None)

    def wait_pv(self, epics_pv, wait_val, timeout=-1):
        """Wait on a pv to be a value until max_timeout (default forever)
           delay for pv to change
        """

        time.sleep(.01)
        start_time = time.time()
        while True:
            pv_val = epics_pv.get()
            if isinstance(pv_val, float):
                if abs(pv_val - wait_val) < EPSILON:
                    return True
            if pv_val != wait_val:
                if timeout > -1:
                    current_time = time.time()
                    diff_time = current_time - start_time
                    if diff_time >= timeout:
                        log.error('  *** ERROR: DROPPED IMAGES ***')
                        log.error('  *** wait_pv(%s, %d, %5.2f reached max timeout. Return False',
                                      epics_pv.pvname, wait_val, timeout)
                        return False
                time.sleep(.01)
            else:
                return True

    def wait_frontend_shutter_open(self, timeout=-1):
        """Waits for the front end shutter to open, or for ``abort_scan()`` to be called.

        While waiting this method periodically tries to open the shutter..

        Parameters
        ----------
        timeout : float
            The maximum number of seconds to wait before raising a ShutterTimeoutError exception.

        Raises
        ------
        ScanAbortError
            If ``abort_scan()`` is called
        ShutterTimeoutError
            If the open shutter has not completed within timeout value.
        """

        start_time = time.time()
        pv = self.epics_pvs['OpenShutter']
        value = self.epics_pvs['OpenShutterValue'].get(as_string = True)
        log.info('open shutter: %s, value: %s', pv, value)
        elapsed_time = 0
        while True:
            if self.epics_pvs['ShutterStatus'].get() == int(value):
                log.warning("Shutter is open in %f s", elapsed_time)
                return
            if not self.scan_is_running:
                exit()
            value = self.epics_pvs['OpenShutterValue'].get()
            time.sleep(1.0)
            current_time = time.time()
            elapsed_time = current_time - start_time
            log.warning("Waiting on shutter to open: %f s", elapsed_time)
            self.epics_pvs['OpenShutter'].put(value, wait=True)
            if timeout > 0:
                if elapsed_time >= timeout:
                   exit()   
