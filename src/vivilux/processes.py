# type checking
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .layers import Layer

from abc import ABC, abstractmethod

import numpy as np

class Process(ABC):
    @abstractmethod
    def AttachLayer(self, layer: Layer):
        pass

class NeuralProcess(Process):
    '''A base class for various high-level processes which generate a current 
        stimulus to a neuron.
    '''
    @abstractmethod
    def StepTime(self):
        pass

class PhasicProcess(Process):
    '''A base class for various high-level processes which affect the neuron in
        some structural aspect such as learning, pruning, etc.
    '''
    @abstractmethod
    def StepPhase(self):
        pass

class FFFB(NeuralProcess):
    '''A process which runs the FFFB inhibitory mechanism developed by Prof.
        O'Reilly. This mechanism acts as lateral inhibitory neurons within a
        pool and produces sparse activity without requiring the additional 
        neural units and inhibitory synapses.

        There is both a feedforward component which inhibits large jumps in
        activity across a pool, and a feeback component which more dynamically
        smooths the activity over time.
    '''
    def __init__(self, layer: Layer):
        self.isFloating = True

        self.AttachLayer(layer)

    def AttachLayer(self, layer: Layer):
        self.pool = layer
        self.poolAct = np.zeros(len(layer))
        self.FFFBparams = layer.FFFBparams

        self.fbi = 0

        self.isFloating = False

    def StepTime(self):
        FFFBparams = self.FFFBparams
        poolGe = self.pool.Ge
        avgGe = np.mean(poolGe)
        maxGe = np.max(poolGe)
        avgAct = np.mean(self.poolAct)

        # Scalar feedforward inhibition proportional to max and avg Ge
        ffNetin = avgGe + FFFBparams["MaxVsAvg"] * (maxGe - avgGe)
        ffi = FFFBparams["FF"] * np.maximum(ffNetin - FFFBparams["FF0"], 0)

        # Scalar feedback inhibition based on average activity in the pool
        self.fbi += FFFBparams["FBDt"] * FFFBparams["FB"] * (avgAct - self.fbi)

        # Add inhibition to the inhibition
        self.pool.Gi_FFFB = FFFBparams["Gi"] * (ffi + self.fbi)

    def UpdateAct(self):
        self.poolAct = self.pool.getActivity()

    def Reset(self):
        self.fbi = 0
        self.poolAct[:] = 0

class ActAvg(PhasicProcess):
    '''A process for calculating average neuron activities for learning.
        Coordinates with the XCAL process to perform learning.
    '''
    def __init__(self,
                 layer: Layer,
                 Init = 0.15,
                 Fixed = False,
                 SSTau = 2,
                 STau = 2,
                 MTau = 10,
                #  ActAvgTau = 10,
                 Tau = 10,
                 AvgL_Init = 0.4,
                 Gain = 2.5,
                 Min = 0.2,
                 LrnM = 0.1,
                 ModMin = 0.01,
                 LrnMax = 0.5,
                 LrnMin = 0.0001,
                 #ActPAvg plus phase averaging params
                 UseFirst = True,
                #  ActPAvg_Init = 0.15,
                 ActPAvg_Tau = 100,
                 ActPAvg_Adjust = 1,
                 ):
        self.Init = Init
        self.Fixed = Fixed
        self.SSTau = SSTau
        self.STau = STau
        self.MTau = MTau
        self.Tau = Tau
        # self.ActAvgTau = ActAvgTau
        self.AvgL_Init = AvgL_Init
        self.Gain = Gain
        self.Min = Min
        self.LrnM = LrnM
        self.ModMin = ModMin
        self.LrnMax = LrnMax
        self.LrnMin = LrnMin
        self.UseFirst = UseFirst
        # self.ActPAvg_Init = ActPAvg_Init
        self.ActPAvg_Tau = ActPAvg_Tau
        self.ActPAvg_Adjust = ActPAvg_Adjust

        self.SSdt = 1/SSTau
        self.Sdt = 1/STau
        self.Mdt = 1/MTau
        self.Dt = 1/Tau
        self.ActPAvg_Dt = 1/self.ActPAvg_Tau
        self.LrnFact = (LrnMax - LrnMin) / (Gain - Min)

        self.layCosDiffAvg = 0
        self.ActPAvg = self.Init #TODO: compare with Leabra
        self.ActPAvgEff = self.Init

        self.AttachLayer(layer)

        self.phases = ["plus"]

    def AttachLayer(self, layer: Layer):
        self.pool = layer

        # layer.neuralProcesses.append(self) # Layer calls this process directly
        # layer.phaseProcesses.append(self) # Layer calls this directly at trial start

        # Pre-allocate Numpy
        self.AvgSS = np.zeros(len(self.pool), dtype=layer.dtype)
        self.AvgS = np.zeros(len(self.pool), dtype=layer.dtype)
        self.AvgM = np.zeros(len(self.pool), dtype=layer.dtype)
        self.AvgL = np.zeros(len(self.pool), dtype=layer.dtype)

        self.AvgSLrn = np.zeros(len(self.pool), dtype=layer.dtype)
        self.ModAvgLLrn = np.zeros(len(self.pool), dtype=layer.dtype)
        self.AvgLLrn = np.zeros(len(self.pool), dtype=layer.dtype)

        self.InitAct()

    def InitAct(self):
        self.AvgSS[:] = self.Init
        self.AvgS[:] = self.Init
        self.AvgM[:] = self.Init
        self.AvgL[:] = self.AvgL_Init

    def StepTime(self):
        '''Updates running averages at every timestep to smooth the activity
            to serve as input for learning rules and other processes.
        '''
        Act = self.pool.getActivity()
        self.AvgSS += self.SSdt * (Act - self.AvgSS)
        self.AvgS += self.Sdt * (self.AvgSS - self.AvgS)
        self.AvgM += self.Mdt * (self.AvgS - self.AvgM)
        self.AvgSLrn = (1-self.LrnM) * self.AvgS + self.LrnM * self.AvgM

    def StepPhase(self):
        '''Updates longer term running averages for the sake of the learning rule
        '''
        ####----CosDiffFmActs (end of Plus phase)----####
        if self.pool.isTarget:
            self.ModAvgLLrn = 0
            return

        plus = self.pool.phaseHist["plus"]
        plus -= np.mean(plus)
        magPlus = np.sum(np.square(plus))

        minus = self.pool.phaseHist["minus"]
        minus -= np.mean(minus)
        magMinus = np.sum(np.square(minus))

        cosv = np.dot(plus, minus)
        dist = np.sqrt(magPlus*magMinus)
        cosv = cosv/dist if dist != 0 else cosv

        if self.layCosDiffAvg == 0:
            self.layCosDiffAvg = cosv
        else:
            self.layCosDiffAvg += self.ActPAvg_Dt * (cosv - self.layCosDiffAvg)
        
        self.ModAvgLLrn = np.maximum(1 - self.layCosDiffAvg, self.ModMin)


    def InitTrial(self):
        ## AvgLFmAvgM
        self.UpdateAvgL()
        self.AvgLLrn[:] *= self.ModAvgLLrn # modifies avgLLrn in ActAvg process

        ## ActAvgFmAct
        self.UpdateActPAvg()

    def UpdateAvgL(self):
        '''Updates AvgL, and initializes AvgLLrn'''
        self.AvgL += self.Dt * (self.Gain * self.AvgM - self.AvgL)
        self.AvgL = np.maximum(self.AvgL, self.Min)
        self.AvgLLrn = self.LrnFact * (self.AvgL - self.Min)

    def UpdateActPAvg(self):
        '''Update plus phase ActPAvg and ActPAvgEff'''
        Act = np.mean(self.pool.getActivity())
        if Act >= 0.0001:
            self.ActPAvg += 0.5 * (Act-self.ActPAvg) if self.UseFirst else self.ActPAvg_Dt * (Act-self.ActPAvg)
        self.ActPAvgEff = self.ActPAvg_Adjust * self.ActPAvg if not self.Fixed else self.Init

    def Reset(self):
        self.InitAct()
        self.ActPAvg = self.Init
        self.ActPAvgEff = self.Init
        self.AvgLLrn[:] = 0
        self.layCosDiffAvg = 0


class XCAL(PhasicProcess):
    def __init__(self,
                 DRev = 0.1,
                 DThr = 0.0001,
                 hasNorm = True,
                 Norm_LrComp = 0.15,
                 normMin = 0.001,
                 DecayTau = 1000,
                 hasMomentum = True, #TODO allow this to be set by layer or mesh config
                 MTau = 10, #TODO allow this to be set by layer or mesh config
                 Momentum_LrComp = 0.1, #TODO allow this to be set by layer or mesh config
                 LrnThr = 0.01,
                 Lrate = 0.04,
                 ):
        self.DRev = DRev
        self.DThr = DThr
        self.DRevRatio = -((1-self.DRev)/self.DRev)
        self.hasNorm = hasNorm
        self.Norm = 1 # TODO: Check for correct initilization
        self.Norm_LrComp = Norm_LrComp
        self.normMin = normMin
        self.DecayTau = DecayTau
        self.hasMomentum = hasMomentum
        self.MTau = MTau
        self.Momentum_LrComp = Momentum_LrComp
        self.LrnThr = LrnThr
        self.Lrate = Lrate

        self.MDt = 1/MTau
        self.MDtC = 1 - self.MDt
        self.DecayDt = 1/DecayTau
        self.DecayDtC = 1 - self.DecayDt

        self.phases = ["plus"]
        
    def StepPhase(self):
        pass
        
    def AttachLayer(self, sndLayer: Layer, rcvLayer: Layer):
        self.send = sndLayer
        self.recv = rcvLayer

        # Initialize variables
        self.Init()

    def Init(self):
        sndLayerLen = len(self.send)
        rcvLayerLen = len(self.recv)

        self.Norm = np.zeros((rcvLayerLen, sndLayerLen))
        self.moment = np.zeros((rcvLayerLen, sndLayerLen))

    def Reset(self):
        self.Init()

    def GetDeltas(self,
                  dwtLog = None,
                  ) -> np.ndarray:
        if self.recv.isTarget:
            dwt = self.ErrorDriven()
        else:
            dwt = self.MixedLearn()

        dwt = np.copy(dwt)
        sendAvg = self.send.ActAvg
        activeSenders = np.logical_or(
            sendAvg.AvgS >= self.LrnThr,
            sendAvg.AvgM >= self.LrnThr,
        )
        dwt[:, ~activeSenders] = 0

        # Implement Dwt Norm (similar to gradient norms in DNN)
        norm  = 1
        if self.hasNorm:
            # it seems like norm must be calculated first, but applied after 
            ## momentum (if applicable).
            nextNorm = np.maximum(self.DecayDtC * self.Norm, np.abs(dwt))
            norm = self.Norm_LrComp / np.maximum(nextNorm, self.normMin)
            norm[nextNorm==0] = 1
            norm[:, ~activeSenders] = 1
            self.Norm[:, activeSenders] = nextNorm[:, activeSenders]

        # Implement momentum optimiziation
        if self.hasMomentum:
            nextMoment = self.MDtC * self.moment + dwt
            self.moment[:, activeSenders] = nextMoment[:, activeSenders]
            dwt = np.zeros_like(nextMoment)
            scale = norm[:, activeSenders] if self.hasNorm else 1
            dwt[:, activeSenders] = (
                scale
                * self.Momentum_LrComp
                * nextMoment[:, activeSenders]
            )
            # TODO allow other optimizers (momentum, adam, etc.) from optimizers.py
        else:
            if self.hasNorm:
                dwt[:, activeSenders] *= norm[:, activeSenders]

        Dwt = self.Lrate * dwt # TODO implment Leabra and generalized learning rate schedules

        if self.hasNorm and np.any(activeSenders):
            self.Norm[:, activeSenders] = np.max(
                self.Norm[:, activeSenders],
                axis=0,
                keepdims=True,
            )

        # Implment contrast enhancement mechanism
        # TODO figure out a way to use contrast enhancement without requiring the current weight...
        ## Is there a way to use taylor's expansion to calculate an adjusted delta??
        ### THIS CODE MOVED TO THE MESH UPDATE

        if dwtLog is not None:
            self.Debug(norm = norm,
                    dwt = dwt,
                    Dwt = Dwt,
                    dwtLog = dwtLog)

        return Dwt

    def Debug(self,
              **kwargs):
        '''Creates a member variable storing the local XCAL internal variables
            if the simulator has debug logs available. This data is accessed in
            the Mesh.Debug function.
        '''
        if "dwtLog" in kwargs:
            # Generate a debugFrame member variable
            if not hasattr(self, "vlDwtLog"):
                self.vlDwtLog = {}
            # populate
            for key in kwargs:
                if key == "dwtLog":
                    continue
                self.vlDwtLog[key] = kwargs[key]

    def xcal(self, x: np.ndarray, th) -> np.ndarray:
        '''"Check mark" linearized BCM-style learning rule which calculates
            describes the calcium concentration versus change in synaptic
            efficacy curve. This is proportional to change in weight strength
            versus the activity of sending and receiving neuron for a single
            synapse.
        '''
        out = np.zeros(x.shape)
        
        cond1 = x < self.DThr
        not1 = np.logical_not(cond1)
        mask1 = cond1

        cond2 = (x > th * self.DRev)
        mask2 = np.logical_and(cond2, not1)
        not2 = np.logical_not(cond2)

        mask3 = np.logical_and(not1, not2)

        # (x < DThr) ? 0 : (x > th * DRev) ? (x - th) : (-x * ((1-DRev)/DRev))
        out[mask1] = 0
        out[mask2] = x[mask2] - th[mask2]
        out[mask3] = x[mask3] * self.DRevRatio

        return out

    def ErrorDriven(self) -> np.ndarray:
        '''Calculates an error-driven learning weight update based on the
            contrastive hebbian learning (CHL) rule.
        '''
        send = self.send.ActAvg
        recv = self.recv.ActAvg
        srs = recv.AvgSLrn[:,np.newaxis] @ send.AvgSLrn[np.newaxis,:]
        srm = recv.AvgM[:,np.newaxis] @ send.AvgM[np.newaxis,:]
        dwt = self.xcal(srs, srm)

        return dwt

    def BCM(self) -> np.ndarray:
        send = self.send.ActAvg
        recv = self.recv.ActAvg
        srs = recv.AvgSLrn[:,np.newaxis] @ send.AvgSLrn[np.newaxis,:]
        AvgL = np.repeat(recv.AvgL[:,np.newaxis], len(self.send), axis=1)
        dwt = self.xcal(srs, AvgL)

        return dwt

    def MixedLearn(self) -> np.ndarray:
        send = self.send.ActAvg
        recv = self.recv.ActAvg
        AvgLLrn = recv.AvgLLrn
        srs = recv.AvgSLrn[:,np.newaxis] @ send.AvgSLrn[np.newaxis,:]
        srm = recv.AvgM[:,np.newaxis] @ send.AvgM[np.newaxis,:]
        AvgL = np.repeat(recv.AvgL[:,np.newaxis], len(self.send), axis=1)

        errorDriven = self.xcal(srs, srm)
        hebbLike = self.xcal(srs, AvgL)
        hebbLike = hebbLike * AvgLLrn[:,np.newaxis] # mult each recv by AvgLLrn
        dwt = errorDriven + hebbLike

        return dwt  