"""Software for tomography scanning with EPICS at APS beamline 19-BM

   Classes
   -------
   TomoScan19BM
     Derived class for tomography scanning with EPICS at APS beamline 19-BM
"""
import os
import sys
import time
import threading
import traceback
import uuid

import h5py
import numpy as np
import xml.etree.ElementTree as ET

from epics import PV
from pathlib import Path

from tomoscan.tomoscan import ScanAbortError, CameraTimeoutError
from tomoscan.tomoscan_pso import TomoScanPSO
from tomoscan import log

EPSILON = .001

# Seconds allowed for each stage move that changes camera.  The longest is
# Optics X at about 107 mm of travel at VELO = 2.5 mm/s, under a minute for
# the full length; this is a stuck-stage timeout, not a motion estimate.
MOTOR_TIMEOUT = 300

# Seconds the front-end shutter is given to close before the scan is aborted.
# A normal close takes 5-6 s, measured over every scan on 2026-12-08/09, so
# this is twelve times the working value -- a stuck-shutter timeout, not a
# motion estimate.  See wait_frontend_shutter_close() for why it is finite.
SHUTTER_TIMEOUT = 60

# How often the shutter status is polled, and how often the open or close
# command is re-issued if it has not taken.  Separate on purpose, and the
# retry is deliberately slower than the shutter itself.
#
# Measured on 19-BM over 2026-12-11/12: a real open takes 3 to 5 s, a real
# close 5.6 s on average with 310 of 319 between 5 and 7 s.  Anything retried
# faster than that fires on healthy actuations -- a 5 s retry still hit 315 of
# 319 closes, and the 1 s retry the open path inherited produced 667 warnings
# for 446 opens.  At 10 s a normal actuation re-drives nothing and logs
# nothing, and a dropped command is still recovered well inside
# SHUTTER_TIMEOUT.
# Seconds each camera is given to answer during the startup preflight.  Long
# enough for a CA search across the subnet, short enough not to stall a server
# start when a camera really is down.
CAMERA_PREFLIGHT_TIMEOUT = 3.0

SHUTTER_POLL = 0.2
SHUTTER_RETRY = 10.0

# The stages a camera change moves, in the order they are moved.  X selects
# the camera; Y re-centres the new one on the same spot so the field of view
# does not shift.  Each needs a CameraMotor<axis>PVName and a
# Camera<n>Pos<axis> per camera; blank the motor name to opt an axis out.
CAMERA_AXES = ('X', 'Y')

# The optics metadata that describes the optical system rather than the
# station, and so follows the camera.  At 19-BM each camera sits behind a
# complete Optique Peter of its own -- its own scintillator, objective and
# tube -- so all six move together.  True marks a string-valued record.
#
# These are the records written into every data file through
# TomoScanDetectorAttributes.xml, so a stale one is not a display problem:
# it lands in /measurement and from there in the reconstruction.
OPTICS_METADATA = (('ScintillatorType',      True),
                   ('ScintillatorThickness', False),
                   ('ImagePixelSize',        False),
                   ('DetectorPixelSize',     False),
                   ('CameraObjective',       True),
                   ('CameraTubeLength',      False))

# Sensor readout time in seconds for the Vieworks VP-61MX.
#
# TomoScan.compute_frame_time() keys its readout table off the camera model and
# knows nothing about this one, so a readout time has to be supplied here.  The
# ADEuresys driver publishes no readout-time record to prefer over it -- unlike
# ADKinetix at 32-ID-C, the only GenICam timing features on this camera are
# GC_AcqFrameRate and GC_AcqLineRate -- so this constant is the only source.
#
# Set from the camera's own figures, 2026-10-26, replacing an unmeasured 0.060
# placeholder.  The cross-check the previous note suggested agrees: 6380 rows /
# GC_AcqLineRate_RBV (115385) = 55.3 ms, and 1 / GC_AcqFrameRate_RBV (16.6667)
# = 60.0 ms, so the true readout sits between the two.
#
# Note compute_frame_time() below adds 1 ms, giving a 59.9 ms frame time, or
# 16.69 fps -- marginally above the 16.6667 fps the camera reports as its
# maximum at full frame.  If frames start dropping, this is the first place to
# look: raise it rather than chase the trigger.
#
# Readout is NOT overlapped with exposure on this sensor, unlike the Oryx, so
# this time is paid on every frame rather than hidden under the next exposure.
# TriggerOverlap reads N.A. -- the VP-61MX does not implement the feature.
VIEWORKS_READOUT_TIME = 0.0589
VIEWORKS_READOUT_MARGIN = 1.05

# Sensor line time in seconds per row, by pixel format.  Readout is
# rows x line_time, so it scales with the vertical ROI and with the bit
# depth.  The manual states this model itself: Table 8.3 derives its 521 us
# maximum exposure as 1 / 17.93 fps - (6380 x 8.66 us), which is exactly
# period = exposure + rows x line_time.  Reproducing it gives 522 us.
#
# The 8/10/12 bit entries share a line time because the datasheet quotes one
# frame rate, 17.93 fps, for all three.  Multiplying each line time by the
# 6380-row full frame reproduces the other datasheet rates as well: 14 bit
# gives 10.1 fps against a quoted 9.99, and 16 bit 4.0 against 3.98.
VIEWORKS_LINE_TIME = {
    'Mono8':   8.666e-6,
    'Mono10':  8.666e-6,
    'Mono12':  8.666e-6,
    'Mono14': 15.555e-6,
    'Mono16': 39.027e-6,
}

# Model string reported by 19bmVieworks:cam1:Model_RBV.
VIEWORKS_MODEL = 'VP-61MX-M18H0'

# ORCA sensor readout and camera-model strings.
#
# The base-class compute_frame_time() computes frame_time as
# max(exposure * margin, readout) for the C16240, which is only correct if the
# sensor overlaps exposure of frame N+1 with readout of frame N.  Driven by PSO
# with TriggerMode On the overlap does not happen: the camera completes exposure
# and readout before accepting the next trigger, so the true minimum retrigger
# interval is exposure + readout.
#
# Treating it as a max() tells the PSO to pulse every ~exposure seconds; the
# camera then accepts every other trigger, and the scan captures ~half the
# frames it asked for.  Observed 2026-11-16 at 15-20 ms exposure, 129/256 saved.
# At <=13 ms exposure the exposure sits below the readout floor so the max()
# happens to use the readout and the issue hides -- that is why the <=12 ms
# scans worked and the 15-25 ms ones did not.
#
# ORCA_FIRE_READOUT is the datasheet full-frame readout for standard scan mode
# (~1 / 120.9 fps).  If the 19-BM Orca is ever moved to ultra-quiet mode, that
# falls to ~1 / 9.66 fps = 103 ms, in which case this constant is wrong by an
# order of magnitude -- raise MinFrameTime from the GUI or add a readout table
# keyed off GC_SensorMode.  Unlike the Vieworks the Orca publishes no line-time
# record we can use to derive this per-ROI, so it stays a constant and the
# margin covers ROI variation.
#
# ORCA_FIRE_READOUT_MARGIN is slightly higher than the Vieworks' 1.05: the
# Orca readout varies more with ROI and pixel format than this single constant
# can track, so the margin has to cover that spread rather than just CA jitter.
ORCA_FIRE_READOUT = 0.009
ORCA_FIRE_READOUT_MARGIN = 1.01   # was 1.10 when readout was added to the exposure
ORCA_FIRE_MODELS = ('C16240-20UP', 'ORCA Fire')

# ---------------------------------------------------------------------------
# The areaDetector XMLs, read by _metadata_plan().
#
# Both cameras now write /measurement natively: the HDF5 plugin parses
# TomoScanDetectorAttributes.xml and routes frames with TomoScanLayout.xml.
# Both IOCs reach the same two masters through symlinks in their iocBoot
# directories, so the cameras produce identical structure and stay in step
# whenever the XML changes.
#
# These paths remain because add_measurement_metadata() parses the same files
# to build its plan.  It is no longer called -- see its docstring -- but is
# kept as the fallback if the symlinks ever go missing.
#
# History: the caproto ORCA IOC declared NDAttributesFile and NDAttributesMacros
# but nothing in that package parsed them, so its files carried no metadata at
# all.  That is what add_measurement_metadata() was written for, and it is the
# behaviour tagged orca-caproto.
METADATA_ATTRIBUTES_XML = ('/home/beams/FACTUSER/conda/dxfile-decarlof/doc/demo/'
                           'areadetector/19-BM/TomoScanDetectorAttributes.xml')
METADATA_LAYOUT_XML = ('/home/beams/FACTUSER/conda/dxfile-decarlof/doc/demo/'
                       'areadetector/19-BM/TomoScanLayout.xml')

# $(DET) sources name areaDetector records that the ORCA -- a caproto IOC, not
# areaDetector -- does not serve.  These five are the same quantity under
# another name.  Ten others (SerialNumber, FirmwareVersion, SDKVersion,
# DriverVersion, ADCoreVersion, HDFPluginVersion, Gain, GainAuto, ExposureAuto,
# ConvertPixelFormat) have no counterpart at all and are skipped rather than
# written as NaN: an absent dataset says "this camera has no such thing", a NaN
# says "we tried to measure it and failed".  Writing NaN is what prompted the
# "missing values in the metadata" report from the 2026-11 users.
ORCA_PV_ALIASES = {
    'cam1:MinX_RBV':            'cam1:OffsetX_RBV',
    'cam1:MinY_RBV':            'cam1:OffsetY_RBV',
    'cam1:TemperatureActual':   'cam1:SensorTemperature_RBV',
    'cam1:FrameRate_RBV':       'cam1:AcquisitionFrameRate_RBV',
    'cam1:FrameRateEnable_RBV': 'cam1:FrameRateEnable',
}

# Sense of the ShutterStatus PV.
#
# 19-BM reads its front-end shutter through S19BM-PSS:FES:BeamBlockingM, which
# reports whether the beam is BLOCKED.  That is the inverse of the
# PA:...:STA_?_SBS_OPEN_PL records used at 32-ID, where 1 means open, and the
# same convention 2-BM-B uses with S02BM-PSS:SBS:BeamBlockingM.  Getting this
# backwards does not fail loudly: the scan simply waits out its timeout with
# the shutter already in the state it asked for.
class CameraNotAvailableError(RuntimeError):
    """Raised at startup when the configured camera does not answer.

    Replaces the AttributeError the base class produces at tomoscan.py:136,
    which named neither the camera nor the PV.  Not a ScanAbortError: this
    happens in __init__, before any scan exists, and nothing should catch it
    -- the server must stop so the operator reads the instructions.
    """


class ShutterError(ScanAbortError):
    """Raised when the shutter does not reach the commanded state in time.

    The caput was accepted but the hardware did not follow -- a PSS refusal or
    a stalled drive, not an operator abort.  19-BM previously raised plain
    ScanAbortError here, so a stuck shutter and someone pressing Abort were
    indistinguishable in the log.

    Subclasses ScanAbortError rather than Exception, which is where this
    differs from 2-BM.  fly_scan() already catches ScanAbortError, so every
    existing handler keeps working and the scan thread cannot die on an
    unhandled exception; the specific cause is already logged by
    verify_shutter() before this is raised.
    """


SHUTTER_BLOCKED = 1      # beam off, shutter closed
SHUTTER_NOT_BLOCKED = 0  # beam on, shutter open


class TomoScan19BM(TomoScanPSO):
    """Derived class used for tomography scanning with EPICS at APS beamline 19-BM

    19-BM collects with a Vieworks VP-61MX on a Euresys Coaxlink Quad CXP-12
    frame grabber, driven by the areaDetector ADEuresys driver, and triggers it
    from the PSO output of an Aerotech Ensemble rotation stage -- the same stage
    and controller previously used at 7-BM.

    Like 32-ID-C, 19-BM has no fast shutter: the front-end shutter is the only
    one, so open_shutter() and close_shutter() drive that alone and no fast
    shutter records exist in the database.

    It is derived from tomoscan_32idc, which is the closest working station, but
    differs from it in three ways:

    - There is no mctoptics server.  32-ID-C indexes pv_prefixes['MctOptics']
      unconditionally in __init__, which would be a KeyError here, and uses it
      to switch between two cameras.  All of that is removed, along with
      reinit_camera() and the CameraSelect callback.
    - The camera is a GenICam device.  ADKinetix is not, so 32-ID-C's
      set_trigger_mode() and its Kinetix readout constant do not apply.
    - There is no web camera and no PDU, so no ~/access.json is read.

    Three pieces are carried over from tomoscan_32idc deliberately, because each
    fixes a failure that cost real data there and none of them is specific to
    that station: check_rotation_ready(), queue_pv() and flush_file_plugin().
    Their docstrings explain what each one is for.

    Not carried over is 32-ID-C's wait_camera_done() override, which exists
    because the Kinetix ignores an occasional PSO trigger.  There is no evidence
    the Vieworks does; if long scans start ending in unexplained camera
    timeouts, that override is the first thing to bring across.  Until then
    triggers_exhausted stays False, which flush_file_plugin() handles by using
    its longer, more conservative settling time.

    Parameters
    ----------
    pv_files : list of str
        List of files containing EPICS pvNames to be used.
    macros : dict
        Dictionary of macro definitions to be substituted when
        reading the pv_files
    """

    def __init__(self, pv_files, macros):
        # Install the file handler FIRST, not last.
        #
        # Every beamline class calls this at the end of its own __init__, and
        # at 2-BM that costs nothing because almost nothing precedes it.  Here
        # setup_camera() runs first and does real work -- it connects the
        # camera, reads Model_RBV, publishes CameraSelected and loads the
        # NDAttributes and layout files -- so with the call at the end none of
        # that reached tomoscan.log.  Startup went to stdout and vanished with
        # the terminal.
        #
        # The cost of that showed on 2026-12-09: the server was killed at
        # 00:48:16 mid-fly-scan and restarted by hand at 06:11, and the log
        # recorded neither.  The outage was visible only as a five-hour gap
        # between two timestamps, and the restart not at all -- the
        # 'CameraSelected = ...' line that does sometimes appear after a
        # restart comes from the CameraSelect monitor connecting later, which
        # is asynchronous and not guaranteed, so its absence proves nothing.
        #
        # It goes before super().__init__() too.  The base class configures
        # no logging of its own -- log.py's module logger is the only one --
        # so nothing is overridden by being early, and read_pv_file() and the
        # base class's PV setup get recorded as well.  setup_custom_logger()
        # only adds handlers and opens the file in append mode, so calling it
        # here costs nothing and loses no history.
        log.setup_custom_logger("./tomoscan.log")

        # Before the base class touches the camera -- see the method.
        self.preflight_camera(macros)

        super().__init__(pv_files, macros)

        # Rotation motor fields the base class does not define.  Needed by
        # check_rotation_ready(); see the comments there.
        #
        # These go into control_pvs rather than epics_pvs because the
        # `self.epics_pvs = {**config_pvs, **control_pvs}` rebuild further down
        # replaces the dict, which would otherwise wipe these additions and
        # make check_rotation_ready() KeyError on 'RotationDHLM'.
        rotation_pv_name = self.control_pvs['Rotation'].pvname
        self.control_pvs['RotationDHLM'] = PV(rotation_pv_name + '.DHLM')
        self.control_pvs['RotationDLLM'] = PV(rotation_pv_name + '.DLLM')
        self.control_pvs['RotationHLM']  = PV(rotation_pv_name + '.HLM')
        self.control_pvs['RotationLLM']  = PV(rotation_pv_name + '.LLM')
        self.control_pvs['RotationLVIO'] = PV(rotation_pv_name + '.LVIO')

        # The "19bm:TomoScan:" prefix.  Nothing hands a derived class the
        # macros it was constructed with, and read_pv_file() keeps only the
        # expanded names, so it is recovered from a config PV that is always
        # there.  Needed for the records this class drives directly rather
        # than through epics_pvs -- CameraSelect and CameraSelected.
        self.tomoscan_prefix = self.config_pvs['ExposureTime'].pvname[:-len('ExposureTime')]

        # Read by flush_file_plugin().  Only 32-ID-C's wait_camera_done()
        # override ever sets it True, and that override is not carried over, so
        # here it stays False and the flush always uses its conservative settle.
        self.triggers_exhausted = False

        # Everything that depends on WHICH camera is selected is in
        # setup_camera(), because switch_camera() has to redo all of it when
        # the camera changes.  A second copy would drift: that is exactly what
        # tomoscan_2bm.py's 160-line reinit_camera() is, and it has already
        # drifted from its own __init__.
        self.setup_camera()

        # Camera switch.  CameraSelect is created here rather than listed in
        # tomoScan_19BM_settings.req, for the reason set out in that file: an
        # entry there is restored by autosave at every IOC boot, and the
        # restore write would fire this callback -- moving the optics because
        # the IOC rebooted.
        # CameraSetPreset is built here for the same reason: it is a command,
        # and a restore writing 1 at boot would fire it.
        #
        # Both callbacks are attached only after epics_pvs is rebuilt, so a
        # write arriving between the two cannot find a handler reaching into
        # a dictionary that has not been refreshed yet.
        self.control_pvs['CameraSelect'] = PV(self.tomoscan_prefix + 'CameraSelect')
        self.control_pvs['CameraSetPreset'] = PV(self.tomoscan_prefix + 'CameraSetPreset')
        self.epics_pvs = {**self.config_pvs, **self.control_pvs}
        self.control_pvs['CameraSelect'].add_callback(self.pv_callback_19bm)
        self.control_pvs['CameraSetPreset'].add_callback(self.pv_callback_19bm)

    def setup_camera(self):
        """Creates and initialises everything that depends on which camera is selected.

        Called from ``__init__()``, and again from ``switch_camera()`` after a
        switch has repointed the camera and file-plugin PVs at the other IOC.
        Keeping it in one place is the point: the alternative, a separate
        re-init routine holding a second copy of the same settings, is what
        2-BM does and the two copies there no longer agree.
        """
        # GenICam camera records the base class only creates for Point Grey,
        # FLIR, Adimec and Mikrotron cameras.  CamManufacturer reads "VIEWORKS",
        # which matches none of those tests, so set_trigger_mode_vieworks()
        # would raise KeyError on every one of these without this block.
        camera_prefix = self.pv_prefixes['Camera'] + 'cam1:'
        self.control_pvs['CamTriggerSource']    = PV(camera_prefix + 'TriggerSource')
        self.control_pvs['CamExposureMode']     = PV(camera_prefix + 'ExposureMode')
        self.control_pvs['CamArrayCallbacks']   = PV(camera_prefix + 'ArrayCallbacks')
        self.control_pvs['CamFrameRateEnable']  = PV(camera_prefix + 'FrameRateEnable')
        self.control_pvs['CamPixelFormat']      = PV(camera_prefix + 'PixelFormat')
        self.control_pvs['CamUniqueIdMode']     = PV(camera_prefix + 'UniqueIdMode')
        # SizeY, not ArraySizeY: SizeY is the ROI height in sensor rows, which
        # is what the sensor actually clocks out, while ArraySizeY is the
        # delivered array height after binning.  Under logic binning the
        # sensor still reads SizeY rows, so ArraySizeY would under-estimate
        # the readout by the bin factor.  (ArraySizeY_RBV is not created by
        # the base class in any case -- only ArraySizeX_RBV is.)
        self.control_pvs['CamSizeY']            = PV(camera_prefix + 'SizeY_RBV')
        # Cross-check only, never the source of the timing.  See
        # compute_frame_time().
        self.control_pvs['CamLineRate']         = PV(camera_prefix + 'GC_AcqLineRate_RBV')

        # ADHamamatsuDCAM puts the real trigger control on its own record.
        # HamaTriggerSource maps to DCAM_IDPROP_TRIGGERSOURCE in
        # hamamatsu.cpp:764.  The ADCore TriggerMode record exists on this
        # driver but ADTriggerMode is never read anywhere in it, so writing
        # TriggerMode is inert -- it does not reach the camera.
        self.control_pvs['CamHamaTriggerSource']    = PV(camera_prefix + 'HamaTriggerSource')
        self.control_pvs['CamHamaTriggerSourceRBV'] = PV(camera_prefix + 'HamaTriggerSource_RBV')
        # DCAM_IDPROP_TRIGGERACTIVE: Edge / Level / Syncreadout.  Set to
        # Syncreadout for PSO triggering, see set_trigger_mode_orca_fire().
        self.control_pvs['CamHamaTriggerActive']    = PV(camera_prefix + 'HamaTriggerActive')
        self.control_pvs['CamHamaTriggerActiveRBV'] = PV(camera_prefix + 'HamaTriggerActive_RBV')

        self.epics_pvs = {**self.config_pvs, **self.control_pvs}

        # Undo TomoScanPSO.__init__(), which sets UniqueIdMode to Camera.
        #
        # That is right for the other PSO beamlines, whose cameras emit a
        # frame number: a dropped frame then leaves a gap in
        # NDArray::uniqueId and add_theta() keeps the angles aligned with the
        # frames.  The VP-61MX emits nothing, so on Camera every frame
        # arrives with uniqueId = 0 and add_theta() degenerates to
        # theta[proj_ids - proj_ids[0]] = theta[0] repeated -- a file with
        # the right datasets and the right frame count, every angle
        # identical, and no error raised.  Observed: big_sandstone_full2_108
        # (2026-11-06) has 18001 projections and 18001 zeros in
        # /exchange/theta.
        #
        # It has to be reverted here rather than by caput.  The base class
        # runs on every server start, so a manual setting survives only until
        # someone restarts the python server -- which is what silently undid
        # it between 2026-11-02 and the sandstone scans, after autosave had
        # faithfully persisted the wrong value.
        #
        # On Driver the ids are numImagesCounter, 0,1,2 per acquisition.  The
        # counter resetting at each startCapture is harmless: darks, flats
        # and projections are separate acquisitions and add_theta() filters
        # by HDF5FrameLocation before subtracting proj_ids[0].
        #
        # Guarded because the record is Vieworks-only: ADHamamatsuDCAM does
        # not create UniqueIdMode (checked on the live IOC, 2026-12-06), so
        # on the ORCA this PV never connects.  Without the guard every
        # camera switch and every server start pays a blocking put against a
        # channel that is not there.
        if self.epics_pvs['CamUniqueIdMode'].wait_for_connection(timeout=2):
            self.epics_pvs['CamUniqueIdMode'].put('Driver', wait=True)
        else:
            log.warning('%s does not exist on this camera; UniqueIdMode not set',
                        self.epics_pvs['CamUniqueIdMode'].pvname)

        self.set_camera_selected()

        # Enable auto-increment on file writer
        self.epics_pvs['FPAutoIncrement'].put('Yes')

        # Disable over writing warning
        self.epics_pvs['OverwriteWarning'].put('Yes')

        # HDF5 metadata.  Both names are relative and resolve against the
        # camera IOC's working directory, where they are symlinks into
        # dxfile-decarlof/doc/demo/areadetector/19-BM/ so that the files
        # themselves stay under revision control with every other beamline's.
        #
        # The macro is what makes the files portable: areaDetector substitutes
        # DET and TC when it parses them.  TC (not TS) follows 7-BM, which is
        # what these files are modelled on -- it resolves to the tomoscan
        # prefix, and at 19-BM that is where the optics metadata lives, there
        # being no optics server to read it from.
        #
        # Without the attributes file there is no HDF5FrameLocation, and
        # without that the layout cannot route frames into data / data_dark /
        # data_white -- everything lands in one dataset.
        # Order matters: the camera driver parses NDAttributesFile at the
        # moment it is written, substituting whatever macros are set at that
        # moment.  Setting Macros AFTER the file leaves $(TC)/$(DET) unresolved
        # for the lifetime of the parsed attributes, so every HDF5FrameLocation
        # read returns no value and the file plugin aborts with
        # "could not retrieve destination from specified attribute".  Set the
        # macros first, then the file, so the first parse sees the right ones.
        macro = ('DET=' + self.pv_prefixes['Camera'] + ',' + 'TC='
                 + self.epics_pvs['Testing'].__dict__['pvname'].replace('Testing', '', 1))
        self.control_pvs['CamNDAttributesMacros'].put(macro, wait=True)
        self.epics_pvs['CamNDAttributesFile'].put('TomoScanDetectorAttributes.xml', wait=True)
        self.epics_pvs['FPXMLFileName'].put('TomoScanLayout.xml', wait=True)

        # Settings the base class applies once, in its own __init__.  Repeated
        # here because a switch repoints these names at the other IOC's
        # plugin, which has never been configured by this server.
        self.control_pvs['CamWaitForPlugins'].put('Yes')
        self.control_pvs['FPFilePath'].put(self.config_pvs['FilePath'].get(as_string=True))
        self.control_pvs['FPFileName'].put(self.config_pvs['FileName'].get(as_string=True))
        self.control_pvs['FPAutoSave'].put('No')
        self.control_pvs['FPFileWriteMode'].put('Stream')
        self.control_pvs['FPEnableCallbacks'].put('Enable')

    def set_camera_selected(self):
        """Publishes which camera this server is actually talking to.
        """
        # Tell the control screen which camera panel is live.
        #
        # mct_main.adl draws two camera panels side by side, ORCA on $(AD0)
        # and Vieworks on $(AD1), and outlines the selected one in green via
        # a dynamic attribute on this record -- calc="A==0" and "A==1".  MEDM
        # reads a visibility channel as a number, and CameraPVPrefix is a
        # 256-element char waveform that refuses a DBR_DOUBLE read, so the
        # screen cannot key off the prefix string directly.  Hence a small
        # numeric record.
        #
        # Driven from CamModel rather than CameraPVPrefix on purpose: the
        # model is what this server actually connected to, so a prefix naming
        # a dead IOC leaves the value at Unknown and neither box lights,
        # instead of claiming a camera that is not there.
        #
        # Deliberately NOT in tomoScan_19BM_settings.req.  That file is both
        # the autosave request list and the server's PV list, so adding it
        # there would have autosave restore a stale value at boot -- the same
        # trap that kept UniqueIdMode wrong for weeks.  This is derived state
        # and is rewritten on every server start, so the PV is made here.
        try:
            camera_model = self.epics_pvs['CamModel'].get(as_string=True)
            if camera_model in ORCA_FIRE_MODELS:
                selected = 0
            elif camera_model == VIEWORKS_MODEL:
                selected = 1
            else:
                selected = 2          # Unknown
            PV(self.tomoscan_prefix + 'CameraSelected').put(selected, wait=True, timeout=5)
            # Keep the request record in step with the readback, so the menu
            # shows the camera that is connected rather than whatever was last
            # asked for.  Safe once the callback is attached: switch_camera()
            # returns without moving anything when the prefixes already match.
            if selected in (0, 1):
                select_pv = PV(self.tomoscan_prefix + 'CameraSelect')
                current = select_pv.get()
                # Only when it differs.  A put that does not change an mbbo
                # posts no value monitor, so this would not loop anyway, but
                # the write is what switch_camera() watches and a guard here
                # is cheaper than reasoning about it.
                if current is None or int(current) != selected:
                    select_pv.put(selected, wait=True, timeout=5)
            log.info('CameraSelected = %d (%s)', selected, camera_model)
        except Exception:
            log.warning('could not set CameraSelected; the screen will show '
                        'neither camera as selected')


    def pv_callback_19bm(self, pvname=None, value=None, char_value=None, **kw):
        """Dispatches a camera switch when CameraSelect is written.

        pyEpics runs this on its callback thread, which must not block: the
        switch moves a motor and rebuilds some seventy PV objects, so it goes
        on a thread of its own.
        """
        log.debug('pv_callback_19bm pvName=%s, value=%s, char_value=%s',
                  pvname, value, char_value)
        if pvname.endswith('CameraSelect'):
            thread = threading.Thread(target=self.switch_camera, args=())
            thread.start()
        # Only on the press.  The handler clears the record when it is done,
        # and that write comes back through here as value 0.
        elif pvname.endswith('CameraSetPreset') and value == 1:
            thread = threading.Thread(target=self.set_camera_preset, args=())
            thread.start()

    def switch_camera(self):
        """Moves the optics to the selected camera and repoints tomoscan at it.

        19-BM has two cameras, each with its own Optique Peter, sitting side
        by side on Optics X.  Changing camera is Optics X to bring the new
        camera in, Optics Y to put its field of view back on the same spot,
        and a change of areaDetector prefix -- there is no multi-motor
        choreography to coordinate, so unlike 2-BM there is no mctOptics IOC
        and this is the whole of it.

        No server restart is needed, which is the reason this exists.
        ``read_pv_file()`` resolves CameraPVPrefix once, at startup, and binds
        every camera PV to it there and then, so editing the prefix by hand
        does nothing until the python server is restarted.  Here the PV objects
        are rebuilt in place instead.

        Nothing else moves.  The focus and camera-rotation adjustments belong
        to each optical system separately and stay where they were left.

        The stages move only when the camera really changes.  Re-selecting
        the camera that is already in use is a no-op, so a position set by
        hand for fine alignment survives a server restart, or a redundant
        write to CameraSelect, instead of being pulled back to the preset.
        To return to the preset, write the motors directly; to keep the
        hand-set position, press Set and it becomes the preset.
        """
        if self.scan_is_running:
            log.error('a scan is running; not switching camera')
            self.set_camera_selected()
            return

        try:
            select = self.epics_pvs['CameraSelect'].get()
            if select is None:
                log.error('CameraSelect is not connected; not switching camera')
                return
            select = int(select)
            if select not in (0, 1):
                log.error('CameraSelect = %s is not a camera; not switching', select)
                return

            new_camera = self.epics_pvs['Camera%dPVPrefix' % select].get(as_string=True)
            new_plugin = self.epics_pvs['FilePlugin%dPVPrefix' % select].get(as_string=True)
            if not new_camera or not new_plugin:
                log.error('camera %d is not configured: prefix=%r plugin=%r',
                          select, new_camera, new_plugin)
                return

            old_camera = self.pv_prefixes['Camera']
            old_plugin = self.pv_prefixes['FilePlugin']

            if new_camera == old_camera and new_plugin == old_plugin:
                log.info('camera %d (%s) is already selected; optics not moved',
                         select, new_camera)
                self.set_camera_selected()
                return

            # Check the destination answers BEFORE anything moves.
            #
            # Without this, selecting a camera whose IOC is down did real
            # damage on 2026-12-12: Optics X and Y drove to the dead
            # camera's preset, the optics metadata was swapped to its set,
            # the prefixes were repointed at it, and only then did the
            # switch fail -- in copy_file_path_exists(), putting a None read
            # from the dead file plugin into FilePathExists:
            #
            #   TypeError: int() argument must be ... not 'NoneType'
            #
            # That left the stages parked at a camera that cannot take
            # data, tomoscan pointed at it, and the live metadata
            # describing it.  Everything downstream of here assumes the
            # camera is there, so the check belongs here, before the first
            # move, rather than as a repair afterwards.
            if not self.camera_answers(new_camera):
                log.error('camera %d (%s) does not answer: '
                          '%scam1:Manufacturer_RBV did not connect.  Its IOC '
                          'is down, or the camera itself is not responding.  '
                          'NOT switching -- the optics have not moved and '
                          '%s is still in use.',
                          select, new_camera, new_camera, old_camera)
                self.set_camera_selected()
                return

            log.info('switching to camera %d: %s, file plugin %s',
                     select, new_camera, new_plugin)

            # 3 is "Moving" on CameraSelected.  mct_main.adl outlines the
            # selected camera's panel on A==0 and A==1, so while this is set
            # neither panel is outlined and the screen shows the switch in
            # progress rather than claiming a camera that is still moving.
            PV(self.tomoscan_prefix + 'CameraSelected').put(3, wait=True, timeout=5)

            # X selects the camera, Y re-centres it on the same spot.  Moved
            # one after the other rather than together: the second move is
            # short, and sequencing keeps each arrival attributable to its
            # own axis in the log.
            #
            # If either fails the prefixes are left alone, which leaves the
            # stages part-moved -- but pointing tomoscan at a camera that is
            # not in the beam is the worse of the two, and the disagreement
            # between CameraSelect and CameraSelected shows it on the screen.
            for axis in CAMERA_AXES:
                if not self.move_camera_axis(axis, select):
                    self.set_camera_selected()
                    return

            # Move the optics metadata with the camera.  Save before loading:
            # the live records are the one place these are edited, so a value
            # calibrated since the last switch belongs to the camera on its
            # way out and would otherwise be lost under the incoming set.
            outgoing = self.camera_index(old_camera)
            if outgoing is None:
                log.warning('%s matches neither Camera0PVPrefix nor '
                            'Camera1PVPrefix, so the optics metadata in the '
                            'live records cannot be filed and will be '
                            'overwritten', old_camera)
            else:
                saved = self.copy_optics_metadata('', str(outgoing))
                log.info('optics metadata: saved %d records to camera %d',
                         saved, outgoing)
            loaded = self.copy_optics_metadata(str(select), '')
            log.info('optics metadata: loaded %d records from camera %d',
                     loaded, select)

            # Rebuild every camera and file-plugin PV against the new prefix.
            count = self.repoint_pvs({old_plugin: new_plugin,
                                      old_camera: new_camera})

            self.pv_prefixes['Camera']     = new_camera
            self.pv_prefixes['FilePlugin'] = new_plugin
            self.config_pvs['CameraPVPrefix'].put(new_camera, wait=True)
            self.config_pvs['FilePluginPVPrefix'].put(new_plugin, wait=True)

            self.epics_pvs = {**self.config_pvs, **self.control_pvs}
            time.sleep(1)

            # The base class puts a callback on two file-plugin PVs (see
            # "Configure callbacks on a few PVs" in tomoscan.py).  Those two
            # objects have just been replaced, and a new PV carries no
            # callbacks, so without this a bad file path or a write error on
            # the new camera would never be reported.
            for key in ('FPFilePathExists', 'FPWriteStatus'):
                self.epics_pvs[key].add_callback(self.pv_callback)

            self.setup_camera()
            self.copy_file_path_exists()
            self.check_pvs_connected()
            log.info('camera switch complete: %d PVs repointed to %s',
                     count, new_camera)
        except Exception:
            log.error('camera switch failed')
            log.error(traceback.format_exc())
            self.set_camera_selected()

    def move_camera_axis(self, axis, select):
        """Move one camera-positioning stage to the selected camera's preset.

        Returns True if the stage arrived, or if the axis is not configured
        -- blanking ``CameraMotor<axis>PVName`` is how an axis is opted out
        of, so an unconfigured one is a success, not a failure.  Returns
        False if the stage is missing, unreadable, or did not arrive.

        Parameters
        ----------
        axis : str
            ``'X'`` or ``'Y'``, matching the record names.
        select : int
            The camera being switched to, 0 or 1.
        """
        name_pv = self.epics_pvs.get('CameraMotor%sPVName' % axis)
        configured = (name_pv.get(as_string=True) or '').strip() if name_pv else ''
        if not configured:
            log.info('no camera motor configured for %s, not moved', axis)
            return True

        motor = self.control_pvs.get('CameraMotor%s' % axis)
        if motor is None or not motor.connected:
            log.error('the camera %s motor (%s) is not connected; '
                      'not switching camera', axis, configured)
            return False

        target_pv = self.epics_pvs.get('Camera%dPos%s' % (select, axis))
        target = target_pv.get() if target_pv is not None else None
        if target is None:
            log.error('Camera%dPos%s is missing or unreadable; '
                      'not switching camera', select, axis)
            return False

        log.info('moving %s (%s) to %.4f', axis, motor.pvname, target)

        # Put-completion on a motor .VAL returns when the move finishes; the
        # DMOV poll after it is belt and braces for the case where the record
        # completes the put without having settled.
        dmov = PV(motor.pvname + '.DMOV')
        rbv  = PV(motor.pvname + '.RBV')
        motor.put(target, wait=True, timeout=MOTOR_TIMEOUT)
        self.wait_pv(dmov, 1, timeout=MOTOR_TIMEOUT)

        # Each axis is judged against its own retry deadband, which differ by
        # a factor of forty here: Optics X is 0.025 mm, Optics Y 0.000635.
        # The floor keeps a zero or missing RDBD from turning this into an
        # exact-equality test that no real stage would pass.
        arrived = rbv.get()
        deadband = PV(motor.pvname + '.RDBD').get() or 0.0
        if arrived is None or abs(arrived - target) > max(deadband, 0.001):
            log.error('%s did not reach %.4f (stopped at %s); '
                      'camera NOT switched', axis, target, arrived)
            return False
        log.info('%s at %.4f', axis, arrived)
        return True

    def set_camera_preset(self):
        """Records where the stages are now as the current camera's preset.

        The presets are stage coordinates and there is no way to compute
        them: the camera has to be put in the beam and centred by hand, and
        then that position written down.  This writes it down, so the
        alignment ends at a button rather than at a caput.

        The slot written is the one this server is pointed at -- taken from
        the camera prefix in use, not from CameraSelect.  What is being
        recorded is where the camera now in the beam sits, and the prefix is
        the only thing that still says which camera that is when the camera
        IOC is down.  CameraSelect is a request and may be mid-switch.
        """
        try:
            # 3 is "Moving".  Mid-switch the stages are somewhere between two
            # presets, and recording that would teach a position that is not
            # either camera's.
            if PV(self.tomoscan_prefix + 'CameraSelected').get() == 3:
                log.error('a camera switch is in progress; '
                          'not setting a preset')
                return

            select = self.camera_index(self.pv_prefixes['Camera'])
            if select is None:
                log.error('the camera prefix in use (%s) is neither '
                          'Camera0PVPrefix nor Camera1PVPrefix; '
                          'not setting a preset', self.pv_prefixes['Camera'])
                return

            # Read both axes before writing either.  A preset is a pair of
            # coordinates, and half of one -- X taught, Y left at the other
            # camera's value -- would send the next switch somewhere that
            # was never a real position.
            taught = {}
            for axis in CAMERA_AXES:
                name_pv = self.epics_pvs.get('CameraMotor%sPVName' % axis)
                configured = (name_pv.get(as_string=True) or '').strip() \
                    if name_pv else ''
                if not configured:
                    continue
                motor = self.control_pvs.get('CameraMotor%s' % axis)
                if motor is None or not motor.connected:
                    log.error('the camera %s motor (%s) is not connected; '
                              'not setting a preset', axis, configured)
                    return
                # .RBV, not .VAL: where the stage is, not where it was last
                # told to go.  They differ after a move that was stopped,
                # and it is the real position that is worth keeping.
                here = PV(motor.pvname + '.RBV').get()
                if here is None:
                    log.error('could not read %s (%s.RBV); '
                              'not setting a preset', axis, motor.pvname)
                    return
                taught[axis] = here

            if not taught:
                log.error('no camera motors are configured; '
                          'nothing to set a preset from')
                return

            for axis, here in taught.items():
                target_pv = self.epics_pvs.get('Camera%dPos%s' % (select, axis))
                if target_pv is None:
                    log.error('Camera%dPos%s does not exist', select, axis)
                    continue
                was = target_pv.get()
                target_pv.put(here, wait=True, timeout=5)
                # Both values logged: a preset overwritten by accident is
                # recoverable from the log, and nothing else records it.
                log.info('Camera%dPos%s: %s -> %.4f', select, axis, was, here)
        except Exception as exc:
            log.error('could not set the camera preset: %s', exc)
        finally:
            # Release the button whatever happened, so it is pressable again
            # rather than stuck reading "Set".
            try:
                self.control_pvs['CameraSetPreset'].put(0, wait=True, timeout=5)
            except Exception:
                pass

    def camera_index(self, prefix):
        """Which camera slot an areaDetector prefix belongs to, or None.

        Derived from Camera0PVPrefix / Camera1PVPrefix rather than from
        CameraSelected, because CameraSelected reads Unknown whenever the
        camera IOC is down and would then file the metadata under the wrong
        camera -- or under none.
        """
        for index in (0, 1):
            pv = self.epics_pvs.get('Camera%dPVPrefix' % index)
            if pv is not None and pv.get(as_string=True) == prefix:
                return index
        return None

    def copy_optics_metadata(self, source, destination):
        """Copy one set of optics metadata records onto another.

        ``source`` and ``destination`` are the suffix of the record set:
        ``''`` for the live records that get written into the data files,
        ``'0'`` or ``'1'`` for a camera's saved set.

        Returns the number of records copied.  Anything that cannot be read
        is logged and skipped rather than written as a default, because a
        plausible wrong number in /measurement is worse than an unchanged
        one -- it cannot be spotted later.
        """
        copied = 0
        for name, is_string in OPTICS_METADATA:
            src = self.epics_pvs.get(name + source)
            dst = self.epics_pvs.get(name + destination)
            if src is None or dst is None:
                missing = name + (source if src is None else destination)
                log.warning('optics metadata: %s does not exist, not copied',
                            missing)
                continue
            value = src.get(as_string=is_string)
            if value is None:
                log.warning('optics metadata: %s did not read, %s left alone',
                            src.pvname, dst.pvname)
                continue
            dst.put(value, wait=True, timeout=5)
            copied += 1
        return copied

    def repoint_pvs(self, mapping):
        """Rebuilds every control PV whose name starts with one of the old prefixes.

        Returns the number of PVs rebuilt.

        tomoscan_2bm.py does this by writing out a second full copy of every
        camera and file-plugin PV definition -- 160 lines that have to be kept
        in step with ``__init__`` by hand.  Deriving the new names from the old
        ``pvname`` strings instead cannot drift: whatever ``__init__`` created
        moves with it, including the records only 19-BM makes
        (HamaTriggerSource, SizeY_RBV, GC_AcqLineRate_RBV) and anything
        ``queue_pv()`` added later.

        PVs with no counterpart on the new camera simply stay disconnected,
        exactly as they already do -- HamaTriggerSource is dead while the
        Vieworks is in, and GC_AcqLineRate_RBV while the ORCA is.

        Parameters
        ----------
        mapping : dict
            {old prefix: new prefix}.
        """
        # Longest prefix first.  The file-plugin prefix begins with the camera
        # prefix (19bmVieworks:HDF1: against 19bmVieworks:), so testing the
        # camera prefix first would rewrite the plugin PVs using the camera
        # substitution.  That gives the right answer only for as long as both
        # cameras name their plugin the same way.
        pairs = sorted(((old, new) for old, new in mapping.items()
                        if old and new and old != new),
                       key=lambda item: -len(item[0]))
        count = 0
        for key, pv in list(self.control_pvs.items()):
            name = getattr(pv, 'pvname', None)
            if not isinstance(name, str):
                continue
            for old, new in pairs:
                if name.startswith(old):
                    self.control_pvs[key] = PV(new + name[len(old):])
                    count += 1
                    break
        return count

    def verify_shutter(self, wanted, drive_pv, drive_value, label,
                       timeout=SHUTTER_TIMEOUT, keep_trying_on_abort=False):
        """Poll ShutterStatus until the shutter really reached ``wanted``.

        A caput to Open/CloseEPICSC is only a *request*: PSS can refuse it and
        the drive can stall, so the commanded state has to be read back rather
        than assumed.  ``BeamBlockingM`` reads SHUTTER_BLOCKED (1) when the
        shutter is blocking, i.e. closed, and SHUTTER_NOT_BLOCKED (0) when it
        is open -- the inverse of the ..._OPEN_PL records used at 32-ID-C, so
        this cannot compare the status against the command value.

        One function for both directions, which is the point of it.  19-BM has
        a single shutter, the front-end FES, but until now its open and close
        waits were separate functions, and they drifted: the close was given a
        retry and a timeout on 2026-12-09 after a missed pulse left the beam on
        the sample for 23 minutes, while the open kept ``timeout=-1`` and would
        have hung forever in the same situation.  Two implementations of one
        shutter's logic is the defect; the missing timeout was the symptom.

        Measured on 19-BM over 2026-12-11/12: a real open takes 3 to 5 s and a
        real close 5.6 s on average, 310 of 319 falling between 5 and 7 s.
        SHUTTER_RETRY is set past both so a healthy actuation re-drives nothing
        and logs nothing.  An earlier 5 s retry still fired on 315 of 319
        closes, and the 1 s retry the open path inherited produced 667 warnings
        for 446 opens.  This follows 2-BM's ``verify_shutter`` (25d79ac), but
        not its 1 s retry and 10 s timeout, which suit a shutter confirming in
        well under a second.

        Parameters
        ----------
        wanted : int
            ``SHUTTER_BLOCKED`` to wait for closed, ``SHUTTER_NOT_BLOCKED``
            for open.
        drive_pv : epics.PV
            The Open/Close command PV, re-driven every ``SHUTTER_RETRY``.
        drive_value
            Value written on each re-drive.
        label : str
            Used in the log lines, e.g. "shutter is closed in 5.6 s".
        timeout : float
            Seconds before giving up.  Negative waits forever, which nothing
            here does any more.
        keep_trying_on_abort : bool
            If True, an aborted scan does not stop the wait.  Set for closing
            and not for opening: giving up on opening is harmless, but a
            shutter left open is the unsafe state, so an abort is a reason to
            keep closing rather than to stop.

        Raises
        ------
        ShutterError
            If the shutter has not reached ``wanted`` within ``timeout``.
        ScanAbortError
            If the scan is aborted while waiting, unless
            ``keep_trying_on_abort``.
        """
        # Only treat a dropped scan_is_running as an abort if a scan was
        # actually running on entry: these are also called interactively from
        # the server's python prompt and during end_scan() teardown, where
        # scan_is_running is already False and aborting at once would mean
        # never actuating the shutter at all.  Taken from 2-BM.
        scan_was_running = self.scan_is_running
        start_time = time.time()
        next_retry = SHUTTER_RETRY
        while True:
            elapsed_time = time.time() - start_time
            if self.epics_pvs['ShutterStatus'].get() == wanted:
                log.info('%s in %f s', label, elapsed_time)
                return

            if (not keep_trying_on_abort and scan_was_running
                    and not self.scan_is_running):
                # ScanAbortError rather than exit(): in the scan thread exit()
                # raises SystemExit, which kills the thread silently and leaves
                # the server unable to start another scan.
                raise ScanAbortError

            if 0 < timeout <= elapsed_time:
                log.error('%s did not happen within %s s (%s = %s). '
                          'Actuate it by hand from the control screen.',
                          label, timeout, self.epics_pvs['ShutterStatus'].pvname,
                          self.epics_pvs['ShutterStatus'].get(as_string=True))
                raise ShutterError(label)

            # Re-drive on its own, slower clock.  The caller has already sent
            # one command and the shutter needs seconds of real travel, so
            # driving faster than that only adds PSS traffic and log noise to
            # an actuation that was never in trouble.
            #
            # WARNING, not DEBUG, and only here: reaching this point means the
            # first command did not take, which is the failure that went
            # unnoticed for 23 minutes.  A healthy actuation returns above
            # without logging anything.
            if elapsed_time >= next_retry:
                log.warning('%s has not happened after %f s, re-sending',
                            label, elapsed_time)
                drive_pv.put(drive_value, wait=True)
                next_retry += SHUTTER_RETRY

            time.sleep(SHUTTER_POLL)

    def open_shutter(self):
        """Opens the front-end shutter to collect flat fields or projections.

        19-BM has no fast shutter, so this is the only shutter there is.
        Skipped in testing mode.
        """
        if self.epics_pvs['Testing'].get():
            log.warning('In testing mode, so not opening shutters.')
            return

        if not self.epics_pvs['OpenShutter'] is None:
            pv = self.epics_pvs['OpenShutter']
            value = self.epics_pvs['OpenShutterValue'].get(as_string=True)
            status = self.epics_pvs['ShutterStatus'].get(as_string=True)
            log.info('shutter status: %s', status)
            log.info('open shutter: %s, value: %s', pv, value)
            self.epics_pvs['OpenShutter'].put(value, wait=True)
            self.wait_frontend_shutter_open()
            status = self.epics_pvs['ShutterStatus'].get(as_string=True)
            log.info('shutter status: %s', status)

    def close_shutter(self):
        """Closes the front-end shutter for dark fields and at end of scan.

        Waits for the status to read SHUTTER_BLOCKED rather than comparing it
        against the command value; see the note in verify_shutter().
        """
        if self.epics_pvs['Testing'].get():
            log.warning('In testing mode, so not closing shutters.')
            return

        if not self.epics_pvs['CloseShutter'] is None:
            pv = self.epics_pvs['CloseShutter']
            value = self.epics_pvs['CloseShutterValue'].get(as_string=True)
            status = self.epics_pvs['ShutterStatus'].get(as_string=True)
            log.info('shutter status: %s', status)
            log.info('close shutter: %s, value: %s', pv, value)
            self.epics_pvs['CloseShutter'].put(value, wait=True)
            self.wait_frontend_shutter_close()
            status = self.epics_pvs['ShutterStatus'].get(as_string=True)
            log.info('shutter status: %s', status)

    def wait_frontend_shutter_close(self, timeout=SHUTTER_TIMEOUT):
        """Waits for the front-end shutter to close.  See verify_shutter()."""
        self.verify_shutter(SHUTTER_BLOCKED,
                            self.epics_pvs['CloseShutter'],
                            self.epics_pvs['CloseShutterValue'].get(),
                            'shutter is closed',
                            timeout=timeout,
                            keep_trying_on_abort=True)

    def wait_frontend_shutter_open(self, timeout=SHUTTER_TIMEOUT):
        """Waits for the front-end shutter to open.  See verify_shutter().

        Every beamline class defines its own copy of this -- it is not in the
        base class -- so ``open_shutter()`` above would raise AttributeError
        without it.

        The default was ``timeout=-1``, wait forever, and ``open_shutter()``
        calls it with no argument, so a shutter that never opened hung the
        scan thread indefinitely.  It is now bounded like the close.
        """
        self.verify_shutter(SHUTTER_NOT_BLOCKED,
                            self.epics_pvs['OpenShutter'],
                            self.epics_pvs['OpenShutterValue'].get(),
                            'shutter is open',
                            timeout=timeout)


    def wait_pv(self, epics_pv, wait_val, timeout=float('inf'), delta_t=0.01):
        """Poll ``epics_pv`` until it equals ``wait_val`` or ``timeout`` elapses.

        Modeled on the 7-BM implementation.  Lives here rather than in the base
        class because other beamline subclasses carry their own copies
        (tomoscan_7bm.wait_pv, tomoscan_32idc.wait_pv) and the base class never
        grew one -- so the first call from set_trigger_mode_vieworks() or
        close_shutter() would AttributeError without this method.

        Floating-point comparisons use ``EPSILON`` to tolerate CA-side rounding;
        everything else uses ``==``.  Returns True on match, False on timeout.
        """
        log.info('wait_pv')
        time.sleep(delta_t)
        start_time = time.time()
        while time.time() - start_time < timeout:
            pv_val = epics_pv.get()
            if isinstance(pv_val, float):
                if abs(pv_val - wait_val) < EPSILON:
                    return True
            if pv_val == wait_val:
                return True
            time.sleep(delta_t)
        log.error('  *** ERROR: PV TIMEOUT ***')
        log.error('  *** wait_pv(%s, %s, %5.2f reached max timeout. Return False',
                  epics_pv.pvname, wait_val, timeout)
        return False

    def set_trigger_mode(self, trigger_mode, num_images):
        """Sets the trigger mode of the camera.

        Parameters
        ----------
        trigger_mode : str
            Choices are: "FreeRun", "Internal", or "PSOExternal"

        num_images : int
            Number of images to collect.  Ignored if trigger_mode="FreeRun".
        """
        camera_model = self.epics_pvs['CamModel'].get(as_string=True)
        if camera_model == VIEWORKS_MODEL:
            self.set_trigger_mode_vieworks(trigger_mode, num_images)
        elif camera_model in ORCA_FIRE_MODELS:
            self.set_trigger_mode_orca_fire(trigger_mode, num_images)
        else:
            log.error('Camera %s is not supported', camera_model)
            exit(1)

    def set_trigger_mode_vieworks(self, trigger_mode, num_images):
        """Sets the trigger mode for the Vieworks VP-61MX (ADEuresys/ADGenICam).

        Modelled on tomoscan_2bm's Oryx path, since both are GenICam cameras,
        with two differences that come from the features this camera actually
        publishes:

        - ``TriggerOverlap`` is **not** set.  Its only choice is "N.A." on this
          camera, so writing "ReadOut" as the Oryx path does would fail.
        - ``TriggerSource`` comes from the ``ExternalTriggerSource`` PV rather
          than a literal.  The choices here are Software, UserOutput0,
          LinkTrigger0, Timer0Active and Line0, and the PSO pulse arrives on
          Line0; keeping it in a PV means rewiring does not need a code change.

        ``GC_TriggerSelector`` is left alone: its only choice is ExposureStart.
        ``GC_TriggerActivation`` is likewise left at RisingEdge, which is what
        the PSO output produces.
        """
        self.epics_pvs['CamAcquire'].put('Done')
        self.wait_pv(self.epics_pvs['CamAcquire'], 0)
        log.info('set trigger mode: %s', trigger_mode)
        if trigger_mode == 'FreeRun':
            self.epics_pvs['CamImageMode'].put('Continuous', wait=True)
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 0)
        elif trigger_mode == 'Internal':
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 0)
            self.epics_pvs['CamImageMode'].put('Multiple')
            self.epics_pvs['CamNumImages'].put(num_images, wait=True)
        else:  # PSOExternal
            # Turn triggering off first: several of the settings below cannot be
            # changed while the camera is armed, and the scan may have aborted
            # with the camera in any state.
            self.epics_pvs['CamTriggerMode'].put('Off', wait=True)
            trigger_source = self.epics_pvs['ExternalTriggerSource'].get(as_string=True)
            self.epics_pvs['CamTriggerSource'].put(trigger_source, wait=True)
            self.epics_pvs['CamExposureMode'].put('Timed', wait=True)
            self.epics_pvs['CamImageMode'].put('Multiple')
            self.epics_pvs['CamArrayCallbacks'].put('Enable')
            self.epics_pvs['CamFrameRateEnable'].put(0)
            self.epics_pvs['CamNumImages'].put(self.num_angles, wait=True)
            self.epics_pvs['CamTriggerMode'].put('On', wait=True)
            self.wait_pv(self.epics_pvs['CamTriggerMode'], 1)

    def set_trigger_mode_orca_fire(self, trigger_mode, num_images):
        """Sets the trigger mode for the Hamamatsu ORCA Fire (ADHamamatsuDCAM).

        The hardware control is ``HamaTriggerSource`` -- Internal, External or
        Software -- which the driver maps to ``DCAM_IDPROP_TRIGGERSOURCE``.

        It is **not** ``TriggerMode``.  That ADCore record exists on this
        driver, but ``ADTriggerMode`` is never read in ``hamamatsu.cpp``, so
        writing it does nothing to the camera.  It also carries only
        Internal/External, with no Off/On, so the GenICam wording this method
        used against the caproto IOC failed outright with
        ``ValueError: invalid literal for int() with base 0: b'Off'`` --
        pyepics could not match 'Off' to an enum choice and fell back to int().

        Trigger shaping stays where the IOC holds it and is not written here:
        ``HamaTriggerMode`` = Normal (one frame per pulse),
        ``HamaTriggerActive`` = Syncreadout (set here for PSOExternal), and
        ``HamaTriggerPolarity``, which is
        settable on the detector screen if the PSO edge sense ever changes.
        """
        self.epics_pvs['CamAcquire'].put('Done')
        self.wait_pv(self.epics_pvs['CamAcquire'], 0)

        log.info('set trigger mode: %s', trigger_mode)
        if trigger_mode == 'FreeRun':
            self.epics_pvs['CamImageMode'].put('Continuous', wait=True)
            self.epics_pvs['CamHamaTriggerSource'].put('Internal', wait=True)
            self.wait_pv(self.epics_pvs['CamHamaTriggerSourceRBV'], 0)
        elif trigger_mode == 'Internal':
            self.epics_pvs['CamHamaTriggerSource'].put('Internal', wait=True)
            self.wait_pv(self.epics_pvs['CamHamaTriggerSourceRBV'], 0)
            self.epics_pvs['CamImageMode'].put('Multiple')
            self.epics_pvs['CamNumImages'].put(num_images, wait=True)
        else:  # PSOExternal
            # Drop to Internal first: the scan may have aborted with the camera
            # armed, and the frame count and image mode are safer to set while
            # it is not waiting on a trigger.
            self.epics_pvs['CamHamaTriggerSource'].put('Internal', wait=True)
            self.epics_pvs['CamImageMode'].put('Multiple')
            self.epics_pvs['CamNumImages'].put(self.num_angles, wait=True)
            # The input trigger for the PSO pulses is Sync Readout: each
            # pulse starts the readout of the previous frame and the exposure
            # of the next one.  Set before the source goes External.
            self.epics_pvs['CamHamaTriggerActive'].put('Syncreadout', wait=True)
            self.wait_pv(self.epics_pvs['CamHamaTriggerActiveRBV'], 2)
            self.epics_pvs['CamHamaTriggerSource'].put('External', wait=True)
            self.wait_pv(self.epics_pvs['CamHamaTriggerSourceRBV'], 1)

    def compute_frame_time(self):
        """Computes the time to collect and read out an image from the camera.

        Handles the Vieworks VP-61MX and the Orca Fire (C16240) in this class;
        any other camera is handed back to the base class.  TomoScan.compute_
        frame_time() keys a hardcoded table off the camera model and has no
        entry for the VP-61MX.  Worse than merely returning nothing, it would
        raise: ``pixel_format`` is only bound inside the per-model branches, so
        with no branch taken the ``log.error`` that reports the unsupported
        camera raises UnboundLocalError while formatting its own message.  The
        base class docstring directs single-beamline cameras to override here,
        which is what this does.

        **The period is exposure + readout, not max() of the two.**  The base
        class and most derived classes take the larger of the two, which is
        right for a camera that overlaps the exposure of frame N+1 with the
        readout of frame N.  Neither of these cameras does so under external
        triggering: with ``TriggerMode On`` each one completes exposure and
        readout before the next frame starts, so the exposure is added to the
        period rather than hidden inside the readout.  Taking the maximum
        under-estimates as soon as the exposure is comparable with the readout
        -- at 100 ms on the Vieworks it asks for 105 ms where the camera needs
        about 130 ms; on the Orca at 15-20 ms exposure it asks for ~exposure
        while the camera needs ~exposure + 10 ms and accepts every other PSO
        pulse, which is why Orca scans here were saving half their frames.

        For the Vieworks, **readout is rows x line time**, so it follows the
        vertical ROI and the pixel format rather than being a constant; see
        ``VIEWORKS_LINE_TIME``.  For the Orca it is a flat ``ORCA_FIRE_READOUT``
        with a larger margin covering ROI/pixel-format variation; see the
        comment on that constant.
        """
        camera_model = self.epics_pvs['CamModel'].get(as_string=True)
        if camera_model == VIEWORKS_MODEL:
            exposure = self.epics_pvs['CamAcquireTimeRBV'].value
            readout = self.compute_readout_time()
            margin = VIEWORKS_READOUT_MARGIN
        elif camera_model in ORCA_FIRE_MODELS:
            # The base class's Orca branch computes max(exposure, readout),
            # which is wrong whenever exposure exceeds the readout: the camera
            # does not overlap exposure N+1 with readout N under external
            # triggering, so it accepts every second PSO pulse and the scan
            # saves ~half the frames.  Use exposure + readout here instead; see
            # the comment on ORCA_FIRE_READOUT for why readout is a constant.
            exposure = self.epics_pvs['CamAcquireTimeRBV'].value
            # No readout term: with HamaTriggerActive = Syncreadout the
            # readout of frame N overlaps the exposure of N+1, so the trigger
            # period is just the exposure plus a small margin.  Changed
            # 2026-12-08; confirm with a short PSO scan that saved frames ==
            # requested.  Previous: (exposure + ORCA_FIRE_READOUT) * 1.10.
            readout = 0.0
            margin = ORCA_FIRE_READOUT_MARGIN
        else:
            return super().compute_frame_time()

        frame_time = (exposure + readout) * margin

        # MinFrameTime is a floor on the frame time, which is what its name
        # says.  An earlier version had it override the computed readout
        # instead; that was a trap.  Setting it to 41.5 ms at a 15 ms exposure
        # gave a 59.3 ms period rather than the 41.5 the operator expected, so
        # a measurement meant to bracket the requirement bracketed nothing.
        min_frame_time = self.epics_pvs.get('MinFrameTime')
        min_frame_time = min_frame_time.get() if min_frame_time is not None else 0
        if min_frame_time and frame_time < min_frame_time:
            log.info('frame time: %.2f ms computed, raised to the '
                     'MinFrameTime floor of %.2f ms',
                     frame_time * 1000, min_frame_time * 1000)
            frame_time = min_frame_time
        else:
            log.info('frame time: %.2f ms (%.1f ms exposure + %.1f ms readout, '
                     'x %.2f)', frame_time * 1000, exposure * 1000,
                     readout * 1000, margin)

        self.readout_margin = margin
        return frame_time

    def compute_readout_time(self):
        """Returns the sensor readout time in seconds.

        The manual escape hatch is ``MinFrameTime``, applied by the caller as
        a floor on the whole frame time rather than here -- see
        compute_frame_time().

        Binning is deliberately not special-cased.  The manual gives a faster
        line time for sensor binning (8.055 us, 2x2 and 3x3, 12 bit and
        below), but nothing distinguishes sensor from logic binning at
        runtime -- GC_BinningHorizontalMode and friends do not exist on this
        IOC -- and guessing wrong in the fast direction drops frames.  Using
        SizeY with the unbinned line time is exact at BinY=1 and conservative
        under sensor binning.  ``MinFrameTime`` covers the rest.
        """
        pixel_format = self.epics_pvs['CamPixelFormat'].get(as_string=True)
        line_time = VIEWORKS_LINE_TIME.get(pixel_format)
        if line_time is None:
            log.error('No line time known for pixel format %s; falling back '
                      'to the full-frame 12-bit value %.1f ms.  Set '
                      'MinFrameTime to override.',
                      pixel_format, VIEWORKS_READOUT_TIME * 1000)
            return VIEWORKS_READOUT_TIME

        rows = self.epics_pvs['CamSizeY'].get()
        if not rows:
            log.error('SizeY reads %s; falling back to the full-frame 12-bit '
                      'readout %.1f ms', rows, VIEWORKS_READOUT_TIME * 1000)
            return VIEWORKS_READOUT_TIME
        readout = rows * line_time

        # Cross-check against the rate the camera reports, so a disagreement
        # is visible rather than silent.  The table stays authoritative: it is
        # per pixel format and comes from the manual.
        #
        # Only checked for the 8/10/12 bit group.  GC_AcqLineRate_RBV reads
        # 115385, i.e. 8.667 us, which matches that group and is where the
        # camera and the table are known to agree; there is no evidence it
        # tracks the bit depth, so at 14 or 16 bit it would disagree on every
        # scan and the warning would be pure noise.
        if line_time == VIEWORKS_LINE_TIME['Mono12']:
            line_rate = self.epics_pvs['CamLineRate'].get()
            if line_rate:
                reported = rows / line_rate
                if abs(reported - readout) > 0.05 * readout:
                    log.warning('readout %.1f ms from the %s line time, but '
                                'GC_AcqLineRate (%g) implies %.1f ms',
                                readout * 1000, pixel_format, line_rate,
                                reported * 1000)

        log.info('readout time: %.1f ms (%d rows x %.3f us, %s)',
                 readout * 1000, rows, line_time * 1e6, pixel_format)
        return readout

    def begin_scan(self):
        """Performs the operations needed at the very start of a scan.

        This does the following:

        - Sets the data directory.

        - Calls the base class method.

        - Verifies the rotation stage can perform the scan.
        """
        log.info('begin scan')

        self.triggers_exhausted = False

        # start_date must be read now: it and end_date share one clock PV.
        self.capture_open_metadata()

        # Set data directory
        file_path = Path(self.epics_pvs['DetectorTopDir'].get(as_string=True))
        file_path = file_path.joinpath(self.epics_pvs['ExperimentYearMonth'].get(as_string=True) + '-'
                                       + self.epics_pvs['UserLastName'].get(as_string=True) + '-'
                                       + self.epics_pvs['ProposalNumber'].get(as_string=True))
        self.epics_pvs['FilePath'].put(str(file_path), wait=True)

        # Call the base class method
        super().begin_scan()

        # Create a new UUID for this scan
        self.epics_pvs['ScanUUID'].put(str(uuid.uuid4()), wait=True)

        # Refuse to start a scan the rotation stage cannot actually perform
        self.check_rotation_ready()

    def check_rotation_ready(self):
        """Verifies that the rotation stage can perform the scan about to start.

        Called from ``begin_scan()`` once ``super().begin_scan()`` has returned,
        which is the first moment at which both things this checks are known:
        ``program_PSO()`` has moved the stage to ``rotation_start_new``, and
        ``compute_positions_PSO()`` has published the taxi positions the fly move
        will run between.

        Two independent failures are caught:

        1. **The pre-positioning move did not arrive.**  ``program_PSO()`` puts to
           ``Rotation`` with ``wait=True``, but a completion callback says only
           that the record finished processing, not that the stage got there.  A
           refused move, a disabled amplifier or a dead controller link all
           satisfy the wait and leave the stage where it was.  Comparing the
           readback against the demand is agnostic to which of those happened.

        2. **The fly move will be refused for violating a soft limit.**  At
           32-ID-C this cost 24 consecutive empty datasets and 9.5 h of
           unattended running.  ``end_scan()`` returns the stage to zero by
           redefining the current angle modulo 360 rather than unwinding it, so
           with finite *dial* limits the dial marches a full turn per scan until
           the fly move no longer fits.  The motor record then refuses it
           silently: nothing turns, the PSO never fires, and the only symptom is
           ``ERROR: Camera timeout`` twenty minutes later with dark and flat
           fields already written.  Checking the taxi endpoints before the scan
           turns that into an immediate, named abort.

        The two checks cover different things and both are cheap: check 1 alone
        would not have caught the 32-ID-C failure, because the short
        pre-positioning move fitted inside the remaining travel and completed
        normally; it was the 360 deg fly move that did not fit.

        Raises
        ------
        ScanAbortError
            If the stage is not where it was sent, or if either taxi endpoint
            lies outside an enforced soft limit.
        """
        # program_PSO() is skipped for these, so there is no move to verify and
        # no taxi position to check.
        if self.num_angles <= 0 or not self.epics_pvs['ProgramPSO'].get():
            return

        # 1. Did the pre-positioning move actually arrive?
        #
        # The tolerance is deliberately loose: this is looking for a move that
        # did not happen, which misses by the whole move distance, not for a
        # settling error.
        rbv = self.epics_pvs['RotationRBV'].get()
        tolerance = max(0.01, abs(self.rotation_step))
        if rbv is None or abs(rbv - self.rotation_start_new) > tolerance:
            lvio = self.epics_pvs['RotationLVIO'].get()
            log.error('Rotation stage did not reach the scan start position: '
                      'demanded %s, readback %s (.LVIO = %s)',
                      self.rotation_start_new, rbv, lvio)
            if lvio:
                log.error('.LVIO is set, so the motor record refused the move. '
                          'Check the soft limits on %s',
                          self.control_pvs['Rotation'].pvname)
            raise ScanAbortError

        # 2. Will the fly move be refused for violating a soft limit?
        #
        # Replicate the motor record's own rule (motorRecord.cc): an all-zero
        # *dial* limit pair means limit checking is off, and the .HLM / .LLM
        # fields then still report stale values that no longer constrain
        # anything.  A continuously rotating axis is normally configured that
        # way on purpose, so a naive "target within [.LLM, .HLM]" test would
        # reject every scan on a correctly configured stage.
        dhlm = self.epics_pvs['RotationDHLM'].get()
        dllm = self.epics_pvs['RotationDLLM'].get()
        if dhlm is None or dllm is None or (dhlm == 0 and dllm == 0):
            return

        hlm = self.epics_pvs['RotationHLM'].get()
        llm = self.epics_pvs['RotationLLM'].get()
        if hlm is None or llm is None:
            return

        start_taxi = self.epics_pvs['PSOStartTaxi'].get()
        end_taxi   = self.epics_pvs['PSOEndTaxi'].get()
        span = (abs(end_taxi - start_taxi)
                if start_taxi is not None and end_taxi is not None else None)
        for name, target in (('start', start_taxi), ('end', end_taxi)):
            if target is None:
                continue
            if target > hlm or target < llm:
                log.error('Rotation %s taxi position %.4f is outside the soft '
                          'limits [%.4f, %.4f]; the motor record would refuse '
                          'the move and the scan would fail as a camera '
                          'timeout.', name, target, llm, hlm)
                log.error('Travel remaining from the current position %.4f deg '
                          'is [%.4f, %+.4f] and this scan needs %s deg. Set '
                          '.DHLM = .DLLM = 0 on %s to disable soft-limit '
                          'checking on this continuously rotating axis.',
                          rbv, llm - rbv, hlm - rbv,
                          'an unknown number of' if span is None
                          else '%.4f' % span,
                          self.control_pvs['Rotation'].pvname)
                raise ScanAbortError

    def wait_camera_done(self, timeout):
        """Waits for camera acquisition to complete, guarding against the arm race.

        The base class returns as soon as ``CamAcquireBusy`` reads 0.  The
        Vieworks VP-61MX through ADEuresys does not raise AcquireBusy until a
        measurable moment after ``CamAcquire`` is written, and that moment can
        exceed the 500 ms sleep ``collect_static_frames()`` /
        ``collect_projections()`` allow before entering wait_camera_done.  The
        base loop then exits on its very first iteration -- ``ImagesCollected``
        never advances from the previous phase's value and ``end_scan()`` runs
        with the camera still arming, so the HDF file is closed before frames
        arrive and the rotation stage keeps moving on its own.

        Guard the base behaviour with a short wait for AcquireBusy to actually
        become 1.  Only then is a 0 reading evidence of completion; before that
        it is evidence the arm has not landed yet.

        A short Internal acquisition (10 darks at 100 ms exposure takes ~1 s,
        less than the sleep+entry overhead) can legitimately finish before
        wait_camera_done is called at all: AcquireBusy went 0->1->0 unseen.
        Waiting the full timeout and raising on that would abort a scan that
        was in fact successful.  Distinguish the two cases at timeout by
        checking ``NumImagesCounter``: if it equals ``NumImages`` the camera
        is done and we return normally; if it is short, the arm never landed
        and raising CameraTimeoutError is the correct abort.

        Projections get the longer 10 s window because the Vieworks has been
        seen to take noticeably longer to arm into external-trigger mode than
        internal.  Dark/flat get 3 s, which is still ~6x the sleep in
        collect_static_frames.

        The two cameras report "externally triggered" on different records,
        so the test has to be per camera.  The Vieworks is GenICam and uses
        cam1:TriggerMode = Off/On.  The ORCA has three trigger records and
        only one of them matters:

          cam1:TriggerMode        Internal/External -- INERT, the Hamamatsu
                                  driver never reads ADTriggerMode
          cam1:HamaTriggerMode    Normal/Start -- DCAM trigger mode
          cam1:HamaTriggerSource  Internal/External/Software -- the real one

        Testing cam1:TriggerMode == 'On' therefore can never be true on the
        ORCA, and projections silently got the 3 s window instead of 10 s.
        Never observed to bite -- 47 scans armed well inside 3 s -- but it
        defeated the intent, and the symptom would have been a puzzling
        'camera did not arm' abort.
        """
        if self.epics_pvs['CamModel'].get(as_string=True) in ORCA_FIRE_MODELS:
            externally_triggered = self.epics_pvs['CamHamaTriggerSourceRBV'].get(
                as_string=True) == 'External'
        else:
            externally_triggered = self.epics_pvs['CamTriggerMode'].get(
                as_string=True) == 'On'
        arm_timeout = 10.0 if externally_triggered else 3.0
        arm_start = time.time()
        while self.epics_pvs['CamAcquireBusy'].value == 0:
            if not self.scan_is_running:
                raise ScanAbortError
            if time.time() - arm_start > arm_timeout:
                num_images   = self.epics_pvs['CamNumImages'].value
                num_captured = self.epics_pvs['CamNumImagesCounter'].value
                if (num_images is not None and num_captured is not None
                        and num_captured >= num_images):
                    log.info('camera finished before wait_camera_done arm '
                             'window began (NumImagesCounter=%s/%s)',
                             num_captured, num_images)
                    return
                log.error('camera did not arm (AcquireBusy stayed 0) '
                          'within %.1f s of Acquire=1 '
                          '(NumImagesCounter=%s/%s)',
                          arm_timeout, num_captured, num_images)
                raise CameraTimeoutError()
            time.sleep(0.05)
        # Replace super().wait_camera_done(timeout) with an inlined
        # version that adds a stall watchdog. The base class waits for
        # CamAcquireBusy to drop to 0, giving up only at the full
        # ``collection_time + 90s`` budget; if the camera-to-server
        # frame flow wedges mid-scan (DMA ring overrun, writer back-
        # pressure, GPFS stall) the loop just sits polling for the
        # full budget with no actual acquisition happening. The
        # watchdog declares a timeout as soon as CamNumImagesCounter
        # has not advanced for stall_timeout seconds, catching wedged
        # scans in ~2 s instead of 10+ min.
        #
        # Threshold: 50 x frame_time. The detector server publishes
        # CamNumImagesCounter_RBV every frame currently (that may
        # change to every N frames if coalescing is re-introduced),
        # so at 29 Hz that is one update per ~35 ms. 50 x frame_time
        # (~1.9 s at 29 Hz) gives generous publish-jitter headroom
        # while still being >> 100x faster than the base class's
        # budget.
        try:
            frame_time = float(self.compute_frame_time())
        except Exception:
            frame_time = 0.1
        stall_timeout = 50.0 * frame_time
        start_time = time.time()
        last_counter = self.epics_pvs['CamNumImagesCounter'].value
        last_progress_time = time.time()
        while True:
            if self.epics_pvs['CamAcquireBusy'].value == 0:
                return
            if not self.scan_is_running:
                raise ScanAbortError
            time.sleep(0.2)
            elapsed_time = self.update_status(start_time)
            counter = self.epics_pvs['CamNumImagesCounter'].value
            if counter is not None and counter != last_counter:
                last_counter = counter
                last_progress_time = time.time()
            elif time.time() - last_progress_time > stall_timeout:
                num_images = self.epics_pvs['CamNumImages'].value
                log.error('camera stalled: NumImagesCounter stuck at '
                          '%s/%s for %.1f s (>%.0f x frame_time=%.3fs)',
                          counter, num_images,
                          time.time() - last_progress_time,
                          50.0, frame_time)
                raise CameraTimeoutError()
            if timeout > 0 and elapsed_time >= timeout:
                raise CameraTimeoutError()

    def camera_answers(self, cam_prefix, timeout=CAMERA_PREFLIGHT_TIMEOUT):
        """True if the areaDetector IOC behind *cam_prefix* is alive.

        Manufacturer_RBV is the cheapest proof that the IOC is up AND that
        its driver connected to a camera: the record exists only if the IOC
        loaded, and it is empty until the driver reads the device.

        Used both at startup, before the base class reads the same PV, and
        before a camera switch, so the two agree on what "available" means.
        """
        if not cam_prefix:
            return False
        pv = PV(cam_prefix + 'cam1:Manufacturer_RBV')
        if not pv.wait_for_connection(timeout=timeout):
            return False
        return pv.get(as_string=True) not in (None, '')

    def preflight_camera(self, macros, timeout=CAMERA_PREFLIGHT_TIMEOUT):
        """Check the configured camera answers, and say what to do if not.

        ``TomoScan.__init__()`` reads ``<camera>cam1:Manufacturer_RBV`` and
        branches on the string without checking it, so a camera IOC that is
        down produces::

            AttributeError: 'NoneType' object has no attribute 'find'

        at ``tomoscan.py:136``, naming neither the camera nor the PV.  On
        2026-12-12 that was the only symptom of a Vieworks IOC that had
        exited because its CoaXPress link was down, and finding the cause
        took a PV-by-PV search.

        Reading the PV here, before the base class touches it, turns that
        into a named error that also says how to recover.  Recovery is worth
        spelling out because it is not guessable: ``CameraPVPrefix`` is
        autosaved, so the server comes back pointed at whichever camera was
        last in use, and if that is the one that died the server cannot start
        at all.  The ``Camera`` menu is no help -- it runs inside this server,
        so it does not exist until the server starts.  The prefixes have to be
        changed first, from the screen or with caput, which works because the
        tomoscan IOC is a separate process and stays up.

        This deliberately does NOT switch camera by itself.  Starting on a
        camera nobody asked for is a surprise worth avoiding, and the manual
        route is two fields on a screen.

        Runs before ``super().__init__()``, so ``self.epics_pvs`` does not
        exist yet and everything here is resolved from *macros* and fresh PV
        objects.

        Parameters
        ----------
        macros : dict
            As passed to ``__init__``, e.g. ``{"$(P)": "19bm:",
            "$(R)": "TomoScan:"}``.
        timeout : float
            Seconds allowed for the camera to answer.

        Raises
        ------
        CameraNotAvailableError
            If the configured camera does not answer.
        """
        prefix = (macros.get('$(P)', '') or '') + (macros.get('$(R)', '') or '')
        if not prefix:
            log.warning('no $(P)/$(R) macros, skipping the camera preflight')
            return

        current_pv = PV(prefix + 'CameraPVPrefix')
        if not current_pv.wait_for_connection(timeout=timeout):
            log.error('%sCameraPVPrefix does not answer -- is the tomoscan '
                      'IOC running?  Skipping the camera preflight.', prefix)
            return
        current = current_pv.get(as_string=True)

        if self.camera_answers(current, timeout):
            log.info('camera %s answers (%s)', current,
                     PV(current + 'cam1:Manufacturer_RBV').get(as_string=True))
            return

        # Find the other configured camera, so the instructions can name the
        # exact strings to paste rather than leaving them to be looked up.
        other_cam = other_plugin = None
        for index in (0, 1):
            cam = PV(prefix + 'Camera%dPVPrefix' % index).get(as_string=True)
            if cam and cam != current:
                other_cam = cam
                other_plugin = PV(prefix
                                  + 'FilePlugin%dPVPrefix' % index).get(as_string=True)
                break

        lines = [
            '',
            'The camera tomoscan is configured for does not answer:',
            '    %scam1:Manufacturer_RBV did not connect in %s s' % (current, timeout),
            '',
            '1. Check the %s camera is working.' % current,
            '   Its areaDetector IOC is probably not running, or it started',
            '   and exited because the camera itself is not responding.',
            '   Start it on factdetector and watch for errors before iocInit.',
            '',
        ]
        if other_cam:
            lines += [
                '2. Or switch tomoscan to the other camera.  Do this with THIS',
                '   server stopped -- the Camera menu cannot help, it runs',
                '   inside this server.  The tomoscan IOC is separate and stays',
                '   up, so its records can be set either way:',
                '',
                '     mct_main.adl -> TomoScan -> Epics PV Names, and set',
                '         CameraPVPrefix       %s' % other_cam,
                '         FilePluginPVPrefix   %s' % (other_plugin or '<the matching HDF1: prefix>'),
                '',
                '     or from a terminal:',
                '         caput %sCameraPVPrefix     %s' % (prefix, other_cam),
                '         caput %sFilePluginPVPrefix %s' % (prefix, other_plugin or '<...>'),
                '',
                '   Set BOTH -- a mismatched pair starts the server and then',
                '   fails at the first scan.  Then start this server again.',
                '',
                '3. Then MOVE THE OPTICS.  Changing the prefixes repoints',
                '   tomoscan but does not move anything, so the stages are',
                '   still parked at the camera you switched away from and the',
                '   new one is not in the beam.  Scans would run and produce',
                '   nothing useful.',
                '',
                '   Check Optics X and Y against that camera\'s preset on the',
                '   Camera panel.  If they do not match, the Camera menu will',
                '   NOT fix it by itself -- re-selecting the camera already in',
                '   use logs "already selected; optics not moved" and does',
                '   nothing.  Select the OTHER camera and come back, or drive',
                '   Optics X and Y by hand.',
                '',
                '4. Then FIX THE OPTICS METADATA, for the same reason.',
                '   Changing the prefixes does not load the new camera saved',
                '   optics records either, so ScintillatorType, the pixel',
                '   sizes, the objective and the tube length still describe',
                '   the camera you switched away from -- and they are written',
                '   into every data file.',
                '',
                '   Worse, the next real camera switch SAVES those live',
                '   records into the outgoing camera slot, so a wrong set',
                '   gets filed under the wrong camera and is hard to notice.',
                '   This is how slot 0 was corrupted on 2026-12-12.',
                '',
                '   The saved sets for both cameras are on',
                '   mct_main.adl -> beamline specific -> Other PVs.  Ground',
                '   truth is the camera table in the internal docs,',
                '   19bm/Controls/manual/controls_001.rst.  Restore from',
                '   there, not by copying the live records.',
            ]
        else:
            lines += [
                '2. No other camera is configured in Camera0PVPrefix /',
                '   Camera1PVPrefix, so there is nothing to switch to.',
            ]
        for line in lines:
            log.error(line)

        raise CameraNotAvailableError(
            '%s does not answer; see the instructions above' % current)


    def program_PSO(self):
        """Guarantee the pre-positioning move runs at max speed, and log it.

        ``tomoscan_pso.begin_scan()`` sets the stage to the slow fly-scan
        speed two lines before calling this::

            self.epics_pvs['RotationSpeed'].put(self.motor_speed)   # async
            ...
            self.program_PSO()
                RotationSpeed.put(self.max_rotation_speed)          # async
                Rotation.put(rotation_start_new, wait=True, timeout=600)

        Both speed writes are asynchronous and the move is commanded
        immediately after the second one.  If that second put has not been
        processed when the move starts, the move runs at the fly-scan speed
        set two lines earlier -- tens of times slower than max -- and a long
        rewind cannot finish inside the 600 s timeout.  The scan then aborts
        with "Rotation stage did not reach the scan start position" having
        written nothing.

        This is not the same race ``_restore_rotation_max_speed()`` closes.
        That one is about the *previous* scan's speed restore still being in
        flight; this one re-applies the slow speed inside the current scan,
        so restoring it at the end of the previous scan cannot help.

        Observed 2026-12-10 01:33 on mouse_brain2_hr_L08_r2_s1: the move
        covered about 295 deg in the 600 s before timing out, roughly
        0.49 deg/s, and the retry took 109 s for the remaining 64.76 deg,
        roughly 0.59 deg/s.  ``.VMAX`` is 20 deg/s, so both are some
        thirty-five times slow and sit in fly-scan territory -- ``.VELO``
        read 0.74 deg/s during a scan the following day.  ``.MSTA`` showed
        no PROBLEM, SLIP_STALL or COMM_ERR bit, and ``.LVIO`` was 0: the
        stage was healthy and was simply told to move slowly.  The same
        failure hit L5_r2 and L5_r3 on 2026-11-19.

        Setting the speed synchronously here closes it.  The base class's
        own async put a moment later writes the same value and is a no-op.
        Done as an override rather than a fix in ``tomoscan_pso.py``,
        because that file is shared with 2-BM and 32-ID.

        The three log lines exist because none of this was recoverable from
        the log afterwards -- the speed was never recorded, so the diagnosis
        had to be reconstructed from arrival times.  Next occurrence should
        name itself.
        """
        speed_pv = self.epics_pvs['RotationSpeed']
        before = speed_pv.get()
        self._restore_rotation_max_speed()
        armed = speed_pv.get()
        log.info('pre-positioning rotation speed: %s -> %s deg/s (max %s)',
                 before, armed, getattr(self, 'max_rotation_speed', None))

        start = time.time()
        super().program_PSO()
        log.info('program_PSO finished in %.1f s, rotation speed now %s deg/s',
                 time.time() - start, speed_pv.get())

    def _restore_rotation_max_speed(self):
        """Synchronously put the rotation stage speed back to max.

        Why this exists: ``tomoscan_pso.end_scan`` puts RotationSpeed to
        ``max_rotation_speed`` async (no ``wait=True``) and then
        immediately does more work (save_configuration, move_sample_in,
        super().end_scan()). When a stacked-scan driver fires the next
        ``StartScan`` right after that returns, the next scan's
        ``program_PSO`` moves the rotation from near 360deg back to
        near 0deg via ``put(Rotation, rotation_start_new, wait=True,
        timeout=600)`` at ``tomoscan_pso.py:218``. If the async
        RotationSpeed put from the previous scan had not landed yet,
        that move runs at the fly-scan speed (``motor_speed =
        rotation_step / frame_time`` ~= 0.16 deg/s for 25 ms
        exposure, 0.006 deg step) instead of max_rotation_speed
        (30 deg/s). A 360deg rewind at 0.16 deg/s takes 2250 s --
        far longer than tomoscan's 600 s timeout -- so the next
        scan aborts with "Rotation stage did not reach the scan
        start position". This bit L5_r2 and L5_r3 seg 1 on
        2026-11-19, discarding each one's 0-178deg sweep. Making the
        speed restore synchronous closes that race.

        max_rotation_speed is cached on ``self`` at ``begin_scan()`` time
        from ``RotationMaxSpeed.VMAX``; if it has not been populated yet
        (scan never started this session) there is nothing to restore,
        so this is a no-op.
        """
        mrs = getattr(self, 'max_rotation_speed', None)
        if mrs is None:
            return
        try:
            self.epics_pvs['RotationSpeed'].put(mrs, wait=True, timeout=5.0)
        except Exception as exc:
            log.warning('Could not restore RotationSpeed to max (%s): %s',
                        mrs, exc)

    def _end_scan_after_failure(self):
        """19BM last-resort teardown: restore rotation max speed too.

        The base-class ``_end_scan_after_failure`` touches ScanStatus,
        StartScan, and scan_is_running, but NOT RotationSpeed. A scan
        that aborted or timed out, and whose end_scan() itself then
        raised (e.g. HDF5 close failure during a GPFS stall), leaves
        the stage parked at the slow fly-scan speed. The next scan's
        rewind is then slow for the same reason the race above is.
        """
        self._restore_rotation_max_speed()
        super()._end_scan_after_failure()

    def queue_pv(self, name):
        """Returns the file plugin queue PV ``name``, creating it if necessary.

        ``FPQueueFree`` and ``FPQueueSize`` are not among the PVs the base class
        registers.  Indexing ``epics_pvs`` for them directly raised ``KeyError``
        inside ``end_scan()`` at 32-ID-C, killing the ``fly_scan`` thread before
        ``add_theta()`` ran and leaving a complete 60000-projection dataset with
        no ``exchange/theta``.  Worse, the dead thread left the server unable to
        start another scan at all.

        So resolve them here instead of trusting registration.  The prefix comes
        off an FP PV the base class always provides, which keeps this correct if
        the file plugin has been repointed at another camera.  A failure to
        resolve returns ``None`` and the caller treats that exactly like an
        unreadable readback -- the flush falls back to the progress/stall path,
        which is slower but always safe.
        """
        pv = self.epics_pvs.get(name)
        if pv is not None:
            return pv
        # Remember a failure as well as a success.  This is called once per PV on
        # every poll of a loop that can run for a minute, so an un-cached failure
        # would repeat its warning several hundred times per scan.
        if getattr(self, 'queue_pv_unresolved', False):
            return None
        suffix = 'NumCaptured_RBV'
        try:
            anchor = self.epics_pvs['FPNumCaptured'].pvname
        except (KeyError, AttributeError):
            self.queue_pv_unresolved = True
            return None
        # Only trust the anchor if it really is the PV we think it is.  Slicing a
        # fixed length off a name that does not end that way yields a plausible
        # looking prefix pointing at nothing, and a PV that never connects reads
        # as None forever -- a silent permanent fallback rather than a clean one.
        if not isinstance(anchor, str) or not anchor.endswith(suffix):
            log.warning('cannot derive the file plugin prefix from %r, '
                        'flushing without the queue readbacks', anchor)
            self.queue_pv_unresolved = True
            return None
        pv = PV(anchor[:-len(suffix)] + name[len('FP'):])
        self.epics_pvs[name] = pv
        self.control_pvs[name] = pv
        return pv

    def flush_file_plugin(self, stall_timeout=10.0, idle_stall_timeout=3.0,
                          poll_interval=0.5, report_interval=5.0,
                          settle_time=1.0):
        """Waits for the HDF5 file plugin to write out everything it has queued.

        The camera can deliver frames faster than the disk absorbs them.  ADCore
        takes up the difference in the file plugin's input queue, so when a scan
        ends the plugin can still be thousands of frames behind.  Writing
        ``Capture = Done`` at that moment reaches ``NDPluginFile::doCapture(0)``,
        which closes the file straight away; the queued frames are then popped with
        capture off, dropped, and never written.  They are not counted in
        ``DroppedArrays`` either, so the loss leaves no trace beyond a short file.

        This matters more at 19-BM than at the station this came from: a
        VP-61MX frame is 122 MB, roughly six times a Kinetix frame, so the
        plugin falls behind faster and has more to write out at the end.

        This method waits for the backlog to drain first.  The condition it waits
        for is that the queue is *empty* and the written count has stopped moving
        (``QueueFree == QueueSize``, ``NumCaptured_RBV`` unchanged): nothing is
        pending and nothing more is arriving, so the flush is genuinely finished.
        That is the only signal that is true regardless of how many frames the
        scan actually produced.

        Note that ``CamAcquireBusy == 0`` cannot be part of that test.  This runs
        before anything stops the camera, so requiring it would make the queue
        test unsatisfiable whenever the camera finishes a scan still armed.  It
        is used only to choose how long the queue must stay empty.

        Progress is still tracked as the fallback, for the case where the queue
        readbacks are unavailable or the plugin wedges with frames still in hand:
        as long as ``NumCaptured_RBV`` keeps advancing it keeps waiting, and it
        gives up once the count has not moved for ``stall_timeout`` seconds.

        The plugin closes the file itself once it has written ``NumCapture``
        frames, so in the normal case this returns as soon as that happens and the
        ``Capture = Done`` that follows is a no-op.

        On an aborted scan ``abort_scan()`` has already stopped the plugin, so this
        returns immediately and an abort still discards the backlog as before.

        Parameters
        ----------
        stall_timeout : float
            Seconds without progress before giving up and closing the file anyway,
            used while the camera is still acquiring.
        idle_stall_timeout : float
            Shorter no-progress timeout used once the camera has stopped, when no
            further frames can arrive.  Also how long the queue must stay empty
            while the camera still reports busy.
        poll_interval : float
            Seconds between polls of ``NumCaptured_RBV``.
        report_interval : float
            Seconds between progress messages while draining.
        settle_time : float
            Seconds the queue must stay empty, with the written count unchanged,
            before the flush is called finished, once the camera has stopped.
        """
        num_capture = self.epics_pvs['FPNumCapture'].get()
        num_captured = self.epics_pvs['FPNumCaptured'].get()
        if num_captured is None:
            log.error('flush_file_plugin: NumCaptured_RBV is not readable, not waiting')
            return

        if self.epics_pvs['FPCaptureRBV'].get() == 0:
            log.info('file plugin already finished, %s frames written', num_captured)
            return

        self.epics_pvs['ScanStatus'].put('Flushing file plugin')
        start_time = time.time()
        last_count = num_captured
        last_progress_time = start_time
        last_report_time = start_time

        drained = False
        empty_since = None
        empty_count = None
        while True:
            # The plugin closes the file on its own once NumCapture is reached
            if self.epics_pvs['FPCaptureRBV'].get() == 0:
                break

            num_captured = self.epics_pvs['FPNumCaptured'].get()
            if num_captured is None:
                num_captured = last_count
            now = time.time()

            # An empty queue whose written count has stopped moving means
            # everything that was ever going to arrive has been written.  This is
            # the normal exit.
            #
            # The queue reads empty the moment the plugin pops the last array,
            # which is before that frame is written, so the condition must hold
            # with the count unchanged for a settling period -- otherwise the
            # Capture = Done that follows could close the file mid-write and lose
            # the last frame, the very failure this method exists to prevent.  A
            # stopped camera makes that certain, so settle_time is enough; a
            # camera still reporting busy earns the longer wait.
            free_pv = self.queue_pv('FPQueueFree')
            size_pv = self.queue_pv('FPQueueSize')
            queue_free = free_pv.get() if free_pv is not None else None
            queue_size = size_pv.get() if size_pv is not None else None
            quiet = (self.epics_pvs['CamAcquireBusy'].get() == 0
                     or self.triggers_exhausted)

            if (queue_free is not None and queue_size is not None
                    and queue_free >= queue_size):
                settle = settle_time if quiet else idle_stall_timeout
                if empty_since is None or num_captured != empty_count:
                    empty_since, empty_count = now, num_captured
                elif now - empty_since >= settle:
                    drained = True
                    break
            else:
                empty_since = None

            if num_captured > last_count:
                last_count = num_captured
                last_progress_time = now
            else:
                # Nothing more can arrive once the camera has stopped, so a short
                # quiet period is enough to call the queue drained.  If the
                # readback is unavailable, assume it is still running and keep the
                # conservative timeout.
                if quiet:
                    timeout, camera_state = idle_stall_timeout, 'no longer sending frames'
                else:
                    timeout, camera_state = stall_timeout, 'acquiring'
                if now - last_progress_time >= timeout:
                    log.error('file plugin stalled at %s/%s frames for %.0f s '
                              'with the camera %s, closing the file anyway',
                              num_captured, num_capture, timeout, camera_state)
                    break

            if now - last_report_time >= report_interval:
                log.info('flushing file plugin: %s/%s', num_captured, num_capture)
                self.epics_pvs['ImagesSaved'].put(str(num_captured) + '/' + str(num_capture))
                last_report_time = now

            time.sleep(poll_interval)

        elapsed = time.time() - start_time
        num_captured = self.epics_pvs['FPNumCaptured'].get()
        if num_captured is None:
            num_captured = last_count
        self.epics_pvs['ImagesSaved'].put(str(num_captured) + '/' + str(num_capture))
        log.info('file plugin flushed %s/%s frames in %.1f s',
                 num_captured, num_capture, elapsed)
        if num_capture is not None and num_captured < num_capture:
            short = num_capture - num_captured
            if drained:
                # The queue emptied with the camera stopped, so every frame that
                # existed was written.  A short count here means the camera never
                # produced those frames, not that the file plugin lost them.
                log.info('file plugin wrote %s of the %s frames requested; the '
                         'queue drained completely, so the missing %s were never '
                         'produced by the camera rather than lost on the way to '
                         'disk', num_captured, num_capture, short)
            else:
                log.warning('file plugin wrote %s of %s frames, %s frames were '
                            'not saved', num_captured, num_capture, short)

    def end_scan(self):
        """Drain the file plugin, write ``/exchange/theta`` and finish the scan.

        ``TomoScanPSO.end_scan()`` does not write theta -- it is the derived
        class's job -- and without it the HDF5 file produced here is missing
        ``/exchange/theta``, which downstream reconstruction needs.  Port the
        7-BM pattern: flush the file plugin so no frames are still in the
        queue, close the file, create the theta dataset, then let the base
        class run.
        """
        log.info('end scan')

        # Restore the rotation speed before the drain, not just after, so
        # the stage is never left at fly-scan speed (~0.16 deg/s) while
        # the file is being closed.
        #
        # The drain itself is short: FileWriteMode is Stream, so frames go
        # to disk as they arrive and only the plugin queue can still be
        # outstanding -- QueueSize 20, i.e. 400 MB at worst, and usually
        # already empty ('file plugin already finished').  Measured ~1 s
        # for flush + close + add_theta on a 3.5 GB file; it scales with
        # queue depth and the HDF5 close, not with file size.
        self._restore_rotation_max_speed()

        # Make sure the plugin has written every frame it was handed before the
        # file is closed, then close it.  flush_file_plugin() is defined on this
        # class and already handles the drain -- Capture=Done here is a no-op in
        # the normal case where the plugin closed the file itself, and a clean
        # shutdown otherwise.
        try:
            self.flush_file_plugin()
        except Exception:
            log.exception('flush_file_plugin failed -- closing the file anyway')
        self.epics_pvs['FPCapture'].put('Done')
        self.wait_pv(self.epics_pvs['FPCaptureRBV'], 0)

        # Write the theta dataset to the raw file
        self.add_theta()

        # /measurement is NOT written here any more.  Since the ORCA moved to
        # areaDetector (2026-11-24) the HDF5 plugin writes it natively from
        # TomoScanDetectorAttributes.xml, exactly as it always has for the
        # Vieworks.  Verified 2026-11-30: 90 datasets present in the file and
        # add_measurement_metadata() reported 'wrote 0, skipped 0' because
        # every path it would have created already existed.
        #
        # Calling it anyway cost ~6 s per scan -- it built ~106 Channel
        # Access channels and ran an unconditional 5 s settle before finding
        # nothing to do.  The method is kept below as a fallback; see its
        # docstring for when to call it again.

        # Let TomoScanPSO.end_scan() save the .config, restore FreeRun, reset
        # the rotation speed and move the sample back in.  The finally
        # guarantees the synchronous restore even if that raises.
        try:
            super().end_scan()
        finally:
            self._restore_rotation_max_speed()


    def save_configuration(self, file_name):
        """Do not write a .config file next to the data.

        ``TomoScanPSO.end_scan()`` writes ``<data file>.config``, a JSON dump
        of every config PV.  19-BM does not want it, and nothing reads it:
        ``load_configuration()`` exists in the base class but has no caller
        anywhere in tomoscan, so the files were write-only.

        Of the 92 keys it held, the ones that matter are already in the HDF5
        file through the NDAttributes -- including the experimenter name,
        institution, e-mail and badge.  The rest is IOC plumbing (PV names,
        the per-camera presets, directory roots) that is recoverable from the
        IOC itself and does not belong beside the data.

        Overridden here rather than removed from ``tomoscan_pso.py`` so the
        other stations that inherit TomoScanPSO keep their .config files.

        Parameters
        ----------
        file_name : str
            The path the base class would have written.  Logged, not created.
        """
        log.info('not writing %s (19-BM keeps its metadata in the HDF5 file)',
                 file_name)


    def _metadata_plan(self):
        """Parse the two XML files into a list of datasets to write.

        Returns ``[(hdf5_path, attribute_name, pv_name, dbrtype, when, extras)]``
        where ``extras`` is the dict of HDF5 attributes the layout hangs off the
        dataset, such as units.  Returns ``[]`` if either file is unreadable --
        a missing XML must not take a scan down.

        ``$(DET)`` resolves to whichever camera tomoscan is actually driving, so
        this follows ``CameraPVPrefix`` and works for either camera.  ``$(TC)``
        is the tomoscan prefix, recovered from a PV whose name we already know.
        """
        try:
            attrs = {}
            for a in ET.parse(METADATA_ATTRIBUTES_XML).getroot().iter('Attribute'):
                attrs[a.get('name')] = (a.get('source') or '', a.get('dbrtype') or '')

            det = self.pv_prefixes['Camera']
            # e.g. '19bm:TomoScan:ExposureTime' -> '19bm:TomoScan:'
            tc = self.epics_pvs['ExposureTime'].pvname[:-len('ExposureTime')]

            plan, root = [], ET.parse(METADATA_LAYOUT_XML).getroot()

            def walk(node, path):
                for child in node:
                    if child.tag == 'group':
                        walk(child, path + '/' + child.get('name'))
                    elif (child.tag == 'dataset'
                          and child.get('source') == 'ndattribute'):
                        name = child.get('ndattribute')
                        if name not in attrs:
                            continue
                        source, dbr = attrs[name]
                        source = source.replace('$(DET)', det).replace('$(TC)', tc)
                        # Re-point the few records the ORCA serves under another
                        # name.  Keyed on the part after the prefix so the table
                        # stays camera-agnostic.
                        if source.startswith(det):
                            tail = source[len(det):]
                            if tail in ORCA_PV_ALIASES:
                                source = det + ORCA_PV_ALIASES[tail]
                        extras = {}
                        for sub in child:
                            if sub.tag == 'attribute' and sub.get('name'):
                                extras[sub.get('name')] = sub.get('value') or ''
                        plan.append((path + '/' + child.get('name'), name,
                                     source, dbr, child.get('when') or 'OnFileClose',
                                     extras))
            walk(root, '')
            return plan
        except Exception:
            log.exception('Could not build the metadata plan from the XML files')
            return []

    def capture_open_metadata(self):
        """Read the attributes the layout marks ``OnFileOpen``, at scan start.

        Only ``start_date`` is in this class.  It and ``end_date`` both read the
        same clock PV (``S:IOC:timeOfDayISO8601``), so reading start_date at the
        end would silently make it a duplicate of end_date -- the layout file
        carries a comment about exactly that trap.
        """
        self.metadata_at_open = {}
        for _path, name, pv_name, dbr, when, _extras in self._metadata_plan():
            if when != 'OnFileOpen':
                continue
            try:
                pv = PV(pv_name)
                value = pv.get(as_string=(dbr == 'DBR_STRING'), timeout=3)
                if value is not None:
                    self.metadata_at_open[name] = value
                    log.info('captured %s at scan start: %s', name, value)
            except Exception:
                log.warning('could not read %s (%s) at scan start', name, pv_name)

    def add_measurement_metadata(self):
        """Write ``/measurement`` into the raw file from the areaDetector XMLs.

        **Not called any more.**  Written for the caproto ORCA IOC, which
        accepted ``NDAttributesFile`` and ignored it, leaving its files with
        no metadata at all.  ``ADHamamatsuDCAM`` honours the attributes XML,
        so ``end_scan()`` no longer calls this.

        Kept because it is the only thing that would cover for a missing
        attributes XML.  Those files reach the IOC through symlinks in
        ``iocBoot/ioc19bmOrca/`` that factuser cannot recreate.  If
        ``cam1:NDAttributesStatus`` ever reads *File not found*, restoring
        the call here writes ``/measurement`` from EPICS directly while the
        links are sorted out.

        Safe to call redundantly: every dataset is guarded by
        ``if path in f: continue``.  It costs ~6 s, mostly an unconditional
        5 s settle after opening ~106 Channel Access channels at once --
        creating them one at a time starves the CA search queue and silently
        loses about a third of the datasets (measured 2026-11-18: 76 of 106
        sequential vs 96 batched).

        PVs that do not resolve are skipped and listed once, not written as NaN.
        """
        plan = self._metadata_plan()
        if not plan:
            return

        full_file_name = self.epics_pvs['FPFullFileName'].get(as_string=True)
        if not full_file_name or not os.path.exists(full_file_name):
            log.error('Metadata: %s does not exist', full_file_name)
            return

        # Create every channel first, then wait once.  Connecting them one at
        # a time starves the CA search queue: ten of these PVs do not exist on
        # the ORCA, their unanswered searches soak up the retry budget, and
        # real PVs later in the list then time out.  Measured 2026-11-18 --
        # sequential gave 76 of 106 datasets and the failures were ALL $(DET)
        # ones; batching gives 96, the only misses being the ten the camera
        # genuinely does not serve.
        channels = {}
        for _path, _name, pv_name, _dbr, _when, _extras in plan:
            if pv_name not in channels:
                channels[pv_name] = PV(pv_name)
        for pv in channels.values():
            pv.wait_for_connection(timeout=0.01)
        time.sleep(5.0)

        written, skipped = 0, []
        try:
            with h5py.File(full_file_name, 'a') as f:
                for path, name, pv_name, dbr, when, extras in plan:
                    if path in f:
                        continue
                    try:
                        if when == 'OnFileOpen' and name in getattr(
                                self, 'metadata_at_open', {}):
                            value = self.metadata_at_open[name]
                        elif not channels[pv_name].connected:
                            skipped.append(name)
                            continue
                        else:
                            value = channels[pv_name].get(
                                as_string=(dbr == 'DBR_STRING'), timeout=3)
                        if value is None:
                            skipped.append(name)
                            continue
                        if dbr == 'DBR_STRING' or isinstance(value, str):
                            dset = f.create_dataset(
                                path, data=np.bytes_(str(value)))
                        else:
                            dset = f.create_dataset(path, data=value)
                        for key, val in extras.items():
                            dset.attrs[key] = val
                        written += 1
                    except Exception:
                        skipped.append(name)
            log.info('metadata: wrote %d datasets, skipped %d', written,
                     len(skipped))
            if skipped:
                log.info('metadata: no PV for %s', ', '.join(sorted(set(skipped))))
        except Exception:
            log.error('Metadata: failed writing to %s', full_file_name)
            traceback.print_exc(file=sys.stdout)

    def add_theta(self):
        """Create ``/exchange/theta`` in the raw HDF5 file.

        Reads the per-frame ``/defaults/NDArrayUniqueId`` and
        ``/defaults/HDF5FrameLocation`` tables written by the NDFileHDF5
        plugin, picks out the frames that landed under ``/exchange/data``, and
        writes their angles.  Indexing ``self.theta`` by ``proj_ids -
        proj_ids[0]`` keeps the correspondence correct when the plugin drops a
        projection, which is why this is preferred over writing ``self.theta``
        verbatim.
        """
        log.info('add theta')
        time.sleep(1.0)

        if self.theta is None:
            log.warning('no theta to add')
            return

        full_file_name = self.epics_pvs['FPFullFileName'].get(as_string=True)
        if not os.path.exists(full_file_name):
            log.error('Failed adding theta. %s file does not exist', full_file_name)
            return

        try:
            with h5py.File(full_file_name, 'a') as f:
                unique_ids = f['/defaults/NDArrayUniqueId']
                hdf_location = f['/defaults/HDF5FrameLocation']
                total_dark_fields = self.num_dark_fields * (
                    (self.dark_field_mode in ('Start', 'Both'))
                    + (self.dark_field_mode in ('End', 'Both')))
                total_flat_fields = self.num_flat_fields * (
                    (self.flat_field_mode in ('Start', 'Both'))
                    + (self.flat_field_mode in ('End', 'Both')))

                proj_ids = unique_ids[hdf_location[:] == b'/exchange/data']
                flat_ids = unique_ids[hdf_location[:] == b'/exchange/data_white']
                dark_ids = unique_ids[hdf_location[:] == b'/exchange/data_dark']

                if len(proj_ids) == 0 or len(self.theta) == 0:
                    log.error('No valid theta values; aborting add_theta')
                    return

                theta_ds = f.create_dataset('/exchange/theta', (len(proj_ids),))
                theta_ds[:] = self.theta[proj_ids - proj_ids[0]]
                theta_ds.attrs['units'] = 'degrees'

                if len(proj_ids) != len(self.theta):
                    log.warning('There are %s missing data frames',
                                len(self.theta) - len(proj_ids))
                    missed_ids = [i for i in range(len(self.theta))
                                  if i not in proj_ids - proj_ids[0]]
                    log.warning('Missed theta: %s',
                                list(self.theta[missed_ids]))
                if len(flat_ids) != total_flat_fields:
                    log.warning('There are %s missing flat field frames',
                                total_flat_fields - len(flat_ids))
                if len(dark_ids) != total_dark_fields:
                    log.warning('There are %s missing dark field frames',
                                total_dark_fields - len(dark_ids))
        except Exception:
            log.error('Add theta: Failed accessing: %s', full_file_name)
            traceback.print_exc(file=sys.stdout)
